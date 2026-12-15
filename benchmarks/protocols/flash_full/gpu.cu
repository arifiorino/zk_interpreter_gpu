// Thin adapter around the native GPU engine and its product-sumcheck interface.
#include "engine/engine_gpu.cuh"
#include "engine/member_heavy.cuh"
#include "engine/stream_coins.cuh"
#include "coins/run_coins.h"
#ifdef FLASH_COMPACT
#define BLK_REPEATABLE_COINS_HIDE_NOTHING 1
#include "coins/tests/repeatable_coins.h"
#endif
#include <cstring>

namespace {
using namespace blk;

// The source table stays available for every oracle opening. Sumcheck works
// on a separate extension-field copy, using the same row order as Table.
__global__ void lift_maps(const F *abc, E *maps, size_t count) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
    maps[i] = E::from(abc[i]);
}

// Sum out the low variable of an equality vector by adding adjacent pairs.
// This leaves the equality weights of the variables to the right.
__global__ void marginalize(const E *src, E *dst, size_t count) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
    dst[i] = src[2*i] + src[2*i+1];
}

// Match SumcheckCpu::round in blocks/engine/sumcheck_cpu.h for the
// degree-two summand Y1*Y2-U1 in blocks/toy/product.h. The native PSC
// layer supplies the masks, challenges and equality weight on this variable.
__global__ void product_round(const E *abc, const E *weights, size_t n, E *sums) {
  const E *a = abc, *b = a+n, *c = b+n;
  E h0=E::zero(), h1=E::zero(), h2=E::zero();
  for (size_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n/2; i+=blockDim.x*gridDim.x) {
    size_t j=2*i;
    E x=a[j], y=b[j], z=c[j];
    E dx=a[j+1]-x, dy=b[j+1]-y, dz=c[j+1]-z;
    E w=weights[i];
    h0 += w*(x*y-z);
    h1 += w*(dx*y+x*dy-dz);
    h2 += w*(dx*dy);
  }
  __shared__ E parts[MEMBER_THREADS][3];
  unsigned tid=threadIdx.x;
  parts[tid][0]=h0; parts[tid][1]=h1; parts[tid][2]=h2;
  __syncthreads();
  for (unsigned step=blockDim.x/2; step; step/=2) {
    if (tid<step) {
      for (unsigned j=0; j<3; j++) parts[tid][j]+=parts[tid+step][j];
    }
    __syncthreads();
  }
  if (tid<3) sums[3*blockIdx.x+tid]=parts[0][tid];
}

class ProductGpu final : public SumcheckProver<E> {
 public:
  ProductGpu(const F *abc, size_t n, const std::vector<E> &zeta)
      : n_(n), sums_(3*MEMBER_BLOCKS_MOST) {
    BLK_REQUIRE(zeta.size() >= 1 && (size_t(1)<<zeta.size()) == n, "invalid product size");
    maps_[0].resize(3*n); maps_[1].resize(3*n/2);
    weights_[0].resize(n/2); weights_[1].resize(n/4);
    lift_maps<<<member_blocks(3*n),MEMBER_THREADS>>>(abc,maps_[0].get(),3*n);
    const E one = E::one();
    Card<E> chi, psi;
    chi.from_host(&one,1); psi.from_host(zeta.data()+1,zeta.size()-1);
    member_k_weights<<<member_blocks(n/2),MEMBER_THREADS>>>(chi.get(),psi.get(),zeta.size()-1,n/2,weights_[0].get());
    ENGINE_CK(cudaGetLastError());
  }
  std::vector<E> round() override {
    BLK_REQUIRE(n_>1,"extra round");
    unsigned blocks=member_blocks(n_/2);
    product_round<<<blocks,MEMBER_THREADS>>>(maps_[side_].get(),weights_[side_].get(),n_,sums_.get());
    ENGINE_CK(cudaGetLastError());
    std::vector<E> parts(3*blocks), coeffs(3,E::zero());
    ENGINE_CK(cudaMemcpy(parts.data(),sums_.get(),parts.size()*sizeof(E),cudaMemcpyDeviceToHost));
    for (size_t j=0;j<parts.size();j++) coeffs[j%3]+=parts[j];
    return coeffs;
  }
  void bind(const E &challenge) override {
    const unsigned next=1-side_;
    member_k_bind<<<member_blocks(3*n_/2),MEMBER_THREADS>>>(maps_[side_].get(),n_,n_/2,3,challenge,maps_[next].get());
    if (n_>2) {
      marginalize<<<member_blocks(n_/4),MEMBER_THREADS>>>(weights_[side_].get(),weights_[next].get(),n_/4);
    }
    ENGINE_CK(cudaGetLastError());
    n_/=2;
    side_=next;
  }
  std::vector<E> end_values() override {
    BLK_REQUIRE(n_==1,"unfinished product");
    std::vector<E> values(3);
    ENGINE_CK(cudaMemcpy(values.data(),maps_[side_].get(),3*sizeof(E),cudaMemcpyDeviceToHost));
    return values;
  }
 private:
  size_t n_;
  unsigned side_=0;
  Card<E> sums_, maps_[2], weights_[2];
};
} // namespace

namespace flash_bench {
using namespace blk;
void initialize() {
  cudaDeviceProp p{};
  ENGINE_CK(cudaGetDeviceProperties(&p,0));
  BLK_REQUIRE(std::strstr(p.name,"H100"), "expected H100");
  std::fprintf(stderr,"GPU %s\n",p.name);
  coins_own_test_card();
}
void sync() { ENGINE_CK(cudaDeviceSynchronize()); }
#ifdef FLASH_COMPACT
void check_capacity(unsigned k, bool compact) {
#else
void check_capacity(unsigned k) {
  constexpr bool compact=false;
#endif
  // First commitment alone needs the witness, a 4N-point transform
  // table, 4N salts, the lean tree, and a slab of 3 (or 16) codewords.
  // This is a lower bound. Later folds, masks and pool overhead vary.
  const size_t n=size_t(1)<<k;
  const size_t leaves=4*n;
  const size_t min_bytes=3*n*sizeof(F)+leaves*
      (sizeof(F)+sizeof(Digest)+(k>22 ? 3 : SLAB_ROWS)*sizeof(F))
      +leaves*40/(compact ? 16 : 1);
  size_t free_bytes, total_bytes;
  ENGINE_CK(cudaMemGetInfo(&free_bytes,&total_bytes));
  const size_t spare=card_pool_holds()-card_pool_number(cudaMemPoolAttrUsedMemCurrent);
  if (free_bytes+spare<min_bytes) {
    std::fprintf(stderr,"FlashProve 2^%u needs at least %zu MiB for its first commitment, %zu MiB available including idle pool\n",
                 k,min_bytes>>20,(free_bytes+spare)>>20);
    std::exit(3);
  }
}
void report_capacity(unsigned k) {
  std::fprintf(stderr,"FlashProve 2^%u process CUDA pool high water %zu MiB used, %zu MiB reserved\n",
               k,card_pool_number(cudaMemPoolAttrUsedMemHigh)>>20,
               card_pool_number(cudaMemPoolAttrReservedMemHigh)>>20);
}
std::unique_ptr<Coins> new_coins(const Digest &inputs) {
  return run_coins_without_a_seed<CardStreamCoins>(inputs);
}
std::unique_ptr<Engine> new_engine() {
  auto engine=std::make_unique<EngineGpu>();
  // Keep only the leaves and upper levels. Regenerate salts for openings.
  engine->keep(TreeKeep{false,false,true});
  return engine;
}
#ifdef FLASH_COMPACT
std::unique_ptr<Engine> compact_engine(unsigned k) {
  auto engine=std::make_unique<EngineGpu>();
  engine->keep(TreeKeep{false,false,false});
  engine->stream_salts_for(k+2);
  return engine;
}
std::unique_ptr<Coins> test_coins(const Digest &inputs) {
  return run_coins_that_hide_nothing<CardStreamCoins>(42,inputs);
}
void check_draws(Engine &engine, Coins &coins, size_t expected_words) {
  const auto &card=dynamic_cast<CardStreamCoins &>(coins);
  const auto bound=card.bound();
  BLK_REQUIRE(bound.good() && !bound.left, "FlashProve salt or tail check failed");
  BLK_REQUIRE(dynamic_cast<EngineGpu &>(engine).streamed_words()==expected_words,
              "unexpected number of streamed salt words");
}
#endif
std::unique_ptr<SumcheckProver<E>> inner(const F *abc, size_t n, const std::vector<E> &zeta) {
  return std::make_unique<ProductGpu>(abc,n,zeta);
}
std::shared_ptr<F> copy_input(const Table &abc) {
  auto data=std::make_shared<Card<F>>();
  data->from_host(abc.a.data(),abc.a.size());
  return std::shared_ptr<F>(data, data->get());
}
TableId adopt(Engine &e, const F *abc, size_t n) {
  return dynamic_cast<EngineGpu &>(e).adopt(abc, Cell::WORD, 1, 3, n);
}
}
