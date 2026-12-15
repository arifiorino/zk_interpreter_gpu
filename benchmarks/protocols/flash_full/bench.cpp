#include <chrono>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include "toy/product.h"
#define BLK_REPEATABLE_COINS_HIDE_NOTHING 1
#include "coins/tests/repeatable_coins.h"

// The GPU translation unit exports only the accelerator operations.
// Native FlashProve CPU protocol code orchestrates the prover and verifier.
namespace flash_bench {
using namespace blk;
void initialize();
void sync();
#ifdef FLASH_COMPACT
void check_capacity(unsigned k, bool compact);
std::unique_ptr<Engine> compact_engine(unsigned k);
std::unique_ptr<Coins> test_coins(const Digest &inputs);
void check_draws(Engine &engine, Coins &coins, size_t expected_words);
#else
void check_capacity(unsigned k);
#endif
void report_capacity(unsigned k);
std::unique_ptr<Coins> new_coins(const Digest &inputs);
std::unique_ptr<Engine> new_engine();
std::shared_ptr<F> copy_input(const Table &abc);
TableId adopt(Engine &engine, const F *abc, size_t n);
std::unique_ptr<SumcheckProver<E>> inner(const F *abc, size_t n, const std::vector<E> &zeta);
}
#include "adapted_product.h"

namespace {
using namespace blk;
namespace gpu=flash_bench;
using Clock=std::chrono::steady_clock;

// Further proximity stages cut the long row into up to 32 rows at a time.
// The native planner computes tail lengths, masks and query counts.
std::vector<StageChoice> stages(unsigned k) {
  std::vector<StageChoice> result;
  unsigned len=k;
  do {
    unsigned fold = len>12 ? std::min(len-11,5u) : 1;
    len -= fold;
    result.push_back({fold,std::min(fold,2u),len+3,12});
  } while (len>12);
  unsigned last=std::max(14u,len+3);
  result.push_back({0,0,last,last});
  return result;
}

void compare(const BenchRun &run, const Table &abc, const Digest &inputs) {
  // Repeatable coins for this bytewise test only. Actual trials use fresh seeds.
  Writer gpu_proof, cpu_proof;
  for (bool reference : {true,false}) {
    auto coins = run_coins_that_hide_nothing(42,inputs);
    auto engine = gpu::new_engine();
    auto &proof = reference ? cpu_proof : gpu_proof;
    bench_prove(run,abc,*engine,*coins,proof,reference);
    gpu::sync();
    BLK_REQUIRE(bench_verify(run,proof.data(),proof.size()), "cross-check proof rejected");
  }
  BLK_REQUIRE(gpu_proof.bytes()==cpu_proof.bytes(), "GPU and CPU sumcheck proofs disagree");
  std::fprintf(stderr,"FlashProve verified bit-identical CPU and GPU sumcheck proofs for %zu products\n",abc.len);
}

#ifdef FLASH_COMPACT
void check_compact(const BenchRun &run, const Table &abc, const Digest &inputs, unsigned k) {
  Writer standard, compact;
  for (bool tiled : {false, true}) {
    auto coins=gpu::test_coins(inputs);
    auto engine=tiled ? gpu::compact_engine(k) : gpu::new_engine();
    auto &proof=tiled ? compact : standard;
    bench_prove(run,abc,*engine,*coins,proof);
    gpu::sync();
    gpu::check_draws(*engine,*coins,tiled ? 20*abc.len : 0);
    BLK_REQUIRE(bench_verify(run,proof.data(),proof.size()), "compact cross-check proof rejected");
  }
  BLK_REQUIRE(standard.bytes()==compact.bytes(), "streaming changed the proof bytes");
  std::fprintf(stderr,"FlashProve 2^%u verified identical standard and compact proofs (%zu bytes) and all GPU draws\n",k,compact.size());
}
#endif

void run_size(const std::string &mode, unsigned k, unsigned trials) {
  const bool native=mode=="native";
  Setting settings=setting_goldilocks();
  settings.hash_block_bytes=HASH_BLOCK_BYTES;
  auto run=bench_size(settings,k,k+2,11,stages(k),"multiplication with first product");
  auto original=toy_size(settings,k,k+2,11,stages(k));
  const auto &plan = native ? original.plan : run.plan;
  if (plan->refused() || !plan->holds()) {
    std::fprintf(stderr,"FlashProve 2^%u planning failed %s\n",k,plan->why_not().c_str());
    std::exit(2);
  }
  const size_t n=size_t(1)<<k;
  Table abc(1,3,n);
  for (size_t i=0;i<n;i++) {
    abc.a[i]=F{1+(17*i+3)%65521};
    abc.a[n+i]=F{1+(31*i+7)%65521};
    abc.a[2*n+i]=abc.a[i]*abc.a[n+i];
  }
  CoinInputs ci;
  ci.add("the public file",native ? original.shape.text : run.shape.text);
  if (!native) ci.number("first product",32);
  Digest digest=ci.add("the witness",abc.a.data(),abc.a.size()).finish();
  if (mode=="compare") return compare(run,abc,digest);
#ifdef FLASH_COMPACT
  if (mode=="--check-compact") return check_compact(run,abc,digest,k);
#endif

  for (unsigned rep=0; rep<=trials; ++rep) {
    auto coins=gpu::new_coins(digest);
#ifdef FLASH_COMPACT
    auto engine=gpu::compact_engine(k);
#else
    auto engine=gpu::new_engine();
#endif
    Writer proof;
    gpu::sync();
    auto start=Clock::now();
    if (native) toy_prove(original,abc,*engine,*coins,proof);
    else bench_prove(run,abc,*engine,*coins,proof,mode=="hybrid");
    gpu::sync();
    double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
#ifdef FLASH_COMPACT
    gpu::check_draws(*engine,*coins,20*n);
#endif
    const char *why=nullptr;
    bool ok=native ? toy_verify(original,proof.data(),proof.size(),&why)
                   : bench_verify(run,proof.data(),proof.size(),&why);
    if (!ok || proof.size()>plan->size_of(0).bytes) {
      std::fprintf(stderr,"FlashProve 2^%u proof rejected %s\n",k,why ? why : "size");
      std::exit(1);
    }
    if (!rep) {
      if (!native) {
        auto wrong=bench_size(settings,k,k+2,11,stages(k),"multiplication with first product");
        wrong.shape.first=E::from(F{33});
        BLK_REQUIRE(!bench_verify(wrong,proof.data(),proof.size()),"wrong first product accepted");
        std::fprintf(stderr,"FlashProve 2^%u rejected wrong public output\n",k);
      }
      auto damaged=proof.bytes();
      damaged[damaged.size()/2]^=1;
      bool accepted=native ? toy_verify(original,damaged.data(),damaged.size())
                           : bench_verify(run,damaged.data(),damaged.size());
      BLK_REQUIRE(!accepted,"damaged proof accepted");
      std::fprintf(stderr,"FlashProve 2^%u rejected tampered proof\n",k);
    }
    std::fprintf(stderr,"FlashProve %s 2^%u rep %u verified %zu bytes, %.6f ms, encoding 2^%u\n",
                 mode.c_str(),k,rep,proof.size(),ms,k+2);
    if (rep) {
      std::printf("%s,proof,%u,%u,%u,%.6f\n",native ? "flash_native" : (mode=="hybrid" ? "flash_hybrid" : "flash"),k,k,rep,ms);
      std::fflush(stdout);
    }
  }
}
unsigned parse_unsigned(const std::string &arg, unsigned low, unsigned high) {
  unsigned result=0;
  auto last=arg.data()+arg.size();
  auto parsed=std::from_chars(arg.data(),last,result);
  if (parsed.ec!=std::errc() || parsed.ptr!=last || result<low || result>high) {
    std::fprintf(stderr,"FlashProve expected a number in [%u, %u], got '%s'\n",low,high,arg.c_str());
    std::exit(2);
  }
  return result;
}
}
int main(int argc, char **argv) {
  if (argc<4) return 2;
  const std::string mode=argv[1];
#ifdef FLASH_COMPACT
  if (mode!="--check-compact")
#endif
  if (mode!="proof" && mode!="native" && mode!="hybrid" && mode!="compare") return 2;
  const unsigned trials=parse_unsigned(argv[2],0,std::numeric_limits<unsigned>::max()-1);
  std::vector<unsigned> sizes;
  // Both the GPU tree and encoder cap the 4N-point code at 2^30.
  for (int i=3;i<argc;i++) {
    sizes.push_back(parse_unsigned(argv[i],10,28));
  }
  gpu::initialize();
  for (unsigned k:sizes) {
#ifdef FLASH_COMPACT
    gpu::check_capacity(k,mode!="--check-compact" && mode!="compare");
#else
    gpu::check_capacity(k);
#endif
    run_size(mode,k,trials);
    gpu::report_capacity(k);
  }
}
