#pragma once
// A single multiplication argument over TensorZKP's BabyBear8.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static void check_cuda(cudaError_t e, const char* op) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(e));
}
#define CUDA_CALL(expr) check_cuda((expr), #expr)
// The CUDA-core D3 path only uses CUDA_CALL from the glog helpers, and
// none of the tensor-core functions pulled in by the umbrella header.
#define SPC_BASIC_UTILS_H_
#define __SUMCHECK_H__
#include "spmm/wgspmm/sumcheck_d3_blake3.cuh"
#include "pcs.cuh"

using F = BabyBear8;
using Vec = std::vector<F>;
namespace d3 = sumcheck_d3_blake3;
namespace d1 = sumcheck_d1_blake3;
using Clock = std::chrono::steady_clock;

static void require(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}

struct Proof {
    std::array<pcs::Digest,3> roots;
    F c_r;
    Vec messages;
    std::array<F,2> ab_z;
    std::array<pcs::Opening,3> openings;

    size_t bytes() const {
        size_t n = 32 * (roots.size() + 1 + messages.size() + ab_z.size());
        for (const auto& opening : openings) n += opening.bytes();
        return n;
    }
};

// The released benchmark seeds the first fold directly, then hashes each
// round in isolation. Our transcript binds the statement, all three roots,
// each challenge and the preceding messages in order.
struct Transcript {
    uint8_t state[32];

    Transcript(int k, const F& first, const std::array<pcs::Digest,3>& roots) {
        constexpr char domain[] = "TensorZKP/mul/RS4/v1";
        uint8_t buf[32 + 32 + 3 * 32]{};
        std::memcpy(buf, domain, sizeof(domain)-1);
        blake3::store_le_u32(buf+24,k);
        blake3::store_le_u32(buf+28,pcs::QUERIES);
        d1::encode_babybear8_le(first,buf+32);
        for (int i=0;i<3;++i) std::memcpy(buf+64+i*32,roots[i].data(),32);
        blake3::hash_short(buf,sizeof(buf),state);
    }

    __host__ __device__ F append(uint32_t tag, uint32_t index,
                                 const F* values, unsigned count) {
        uint8_t buf[40+4*32];
        for (int i=0;i<32;++i) buf[i]=state[i];
        blake3::store_le_u32(buf+32,tag);
        blake3::store_le_u32(buf+36,index);
        for (unsigned i=0;i<count;++i)
            d1::encode_babybear8_le(values[i],buf+40+i*32);
        blake3::hash_short(buf,40+count*32,state);
        return d1::bytes32_to_babybear8(state);
    }

    Vec draw_point(int k) {
        Vec r(k);
        for (int j=0;j<k;++j) r[j]=append(1,j,nullptr,0);
        return r;
    }
    pcs::Digest opening_seed(unsigned table) const {
        pcs::Digest seed;
        std::memcpy(seed.data(),state,32);
        return pcs::derive(seed,5,table);
    }
};

// Compute C(r) by folding MSB first. Expand equality weights in the
// opposite order, inserting one new most significant bit at a time.
__global__ void fold_c(F* c, int half, F r) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<half) c[i]=c[i]+r*(c[i+half]-c[i]);
}
__global__ void expand_eq(F* m, int half, F r) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=half) return;
    F parent = half==1 ? Utils::from_poly_coeffs(1u) : m[i];
    F right=parent*r;
    m[i]=parent-right;
    m[i+half]=right;
}
__global__ void add_first_weight(F* m, F rho) { m[0]=m[0]+rho; }

// The native kernel folds on challenge j, then emits message j+1.
// Its first invocation therefore needs a message on the original tables.
// TensorZKP's evaluation points in memory are 0, 1, -1, 2.
__global__ void first_message(const F* a, const F* b, const F* m, int half, uint64_t* sums) {
    extern __shared__ F local_sum[];
    const int t=threadIdx.x;
    F h[4]{};
    for (int i=blockIdx.x*blockDim.x+t;i<half;i+=gridDim.x*blockDim.x) {
        F a0=a[i],a1=a[i+half],b0=b[i],b1=b[i+half],m0=m[i],m1=m[i+half];
        h[0]=h[0]+a0*b0*m0;
        h[1]=h[1]+a1*b1*m1;
        h[2]=h[2]+(a0+a0-a1)*(b0+b0-b1)*(m0+m0-m1);
        h[3]=h[3]+(a1+a1-a0)*(b1+b1-b0)*(m1+m1-m0);
    }
    for (int j=0;j<4;++j) local_sum[j*blockDim.x+t]=h[j];
    __syncthreads();
    for (int stride=blockDim.x/2;stride>0;stride/=2) {
        if (t<stride) {
            for (int j=0;j<4;++j) {
                int offset=j*blockDim.x+t;
                local_sum[offset]=local_sum[offset]+local_sum[offset+stride];
            }
        }
        __syncthreads();
    }
    if (t<8) {
        for (int j=0;j<4;++j) {
            auto lanes=reinterpret_cast<const uint32_t*>(local_sum+j*blockDim.x);
            atomicAdd(reinterpret_cast<unsigned long long*>(sums+8*j+t),
                      static_cast<unsigned long long>(lanes[t]));
        }
    }
}

__global__ void derive_round(Transcript* tr, int j, const F* msg, F* z) {
    z[j]=tr->append(3,j,msg+4*j,4);
}
__global__ void finish(F* a, F* b, const F* challenge, F* out) {
    out[0]=a[0]+*challenge*(a[1]-a[0]);
    out[1]=b[0]+*challenge*(b[1]-b[0]);
}

struct Workspace {
    int k, n;
    bool compact;
    pcs::DeviceArray<F> a,b,c,m,messages,z,claims;
    pcs::DeviceArray<uint64_t> sums;
    pcs::DeviceArray<Transcript> tr;
    pcs::Table ta,tb,tc;

    explicit Workspace(int log_n, bool compact=false):
        k(log_n),n(1<<k),compact(compact),
        a(compact?0:n),b(compact?0:n),c(compact?0:n),m(compact?0:n),
        messages(4*k),z(k),claims(2),sums(32*k),tr(1),
        ta(k,nullptr,compact),tb(k,&ta,compact),tc(k,&ta,compact) {}

    Proof prove(const Vec& x, const Vec& y, const Vec& products, const F& first) {
        Proof p;
        F *ga=a.p, *gb=b.p, *gc=c.p, *gm=m.p;
        if (compact) {
            // Preserve the three originals for later openings. Each commit
            // overwrites the shared code buffer but keeps its own upper tree.
            ta.original.upload(x.data(),n);
            tb.original.upload(y.data(),n);
            tc.original.upload(products.data(),n);
            p.roots={ta.commit_original(),tb.commit_original(),tc.commit_original()};
            // Until opening time, reuse the entire 4N-element code buffer.
            ga=ta.code->p;
            gb=ga+n;
            gc=gb+n;
            gm=gc+n;
            CUDA_CALL(cudaMemcpy(ga,ta.original.p,n*sizeof(F),cudaMemcpyDeviceToDevice));
            CUDA_CALL(cudaMemcpy(gb,tb.original.p,n*sizeof(F),cudaMemcpyDeviceToDevice));
            CUDA_CALL(cudaMemcpy(gc,tc.original.p,n*sizeof(F),cudaMemcpyDeviceToDevice));
        } else {
            a.upload(x.data(),n);
            b.upload(y.data(),n);
            c.upload(products.data(),n);
            p.roots={ta.commit(a.p),tb.commit(b.p),tc.commit(c.p)};
        }
        Transcript transcript(k,first,p.roots);
        const Vec r=transcript.draw_point(k);
        for (int j=0;j<k;++j) {
            int half=n>>(j+1);
            fold_c<<<(half+127)/128,128>>>(gc,half,r[j]);
            int count=1<<j;
            expand_eq<<<(count+127)/128,128>>>(gm,count,r[k-1-j]);
        }
        CUDA_CALL(cudaMemcpy(&p.c_r,gc,sizeof(F),cudaMemcpyDeviceToHost));
        const F rho=transcript.append(2,0,&p.c_r,1);
        add_first_weight<<<1,1>>>(gm,rho);

        // Claim: sum_x (eq(r,x) + rho*[x=0]) A(x) B(x) = C(r) + rho*C[0].
        tr.upload(&transcript,1);
        CUDA_CALL(cudaMemset(sums.p,0,32*k*sizeof(uint64_t)));
        first_message<<<std::min(1024,n/256),128,4*128*sizeof(F)>>>(ga,gb,gm,n/2,sums.p);
        for (int j=0;j<k;++j) {
            if (j>0) {
                int quarter=n>>(j+1);
                int threads=std::clamp(quarter,8,128);
                int blocks=std::min(1024,(quarter+threads-1)/threads);
                d3::sumcheck_d3_gpu_kernel_strided<<<blocks,threads,4*threads*sizeof(F)>>>(
                    ga,gb,gm,sums.p+32*j,z.p+j-1,quarter,n);
            }
            d3::reduce_h_to_bb8_kernel<<<1,128>>>(sums.p+32*j,messages.p+4*j,1);
            derive_round<<<1,1>>>(tr.p,j,messages.p,z.p);
        }
        finish<<<1,1>>>(ga,gb,z.p+k-1,claims.p);
        CUDA_CALL(cudaGetLastError());
        p.messages.resize(4*k);
        messages.download(p.messages.data(),4*k);
        claims.download(p.ab_z.data(),2);
        Vec point(k);
        z.download(point.data(),k);
        tr.download(&transcript,1);
        transcript.append(4,0,p.ab_z.data(),2);
        p.openings[0]=ta.open(point,transcript.opening_seed(0));
        p.openings[1]=tb.open(point,transcript.opening_seed(1));
        p.openings[2]=tc.open(r,transcript.opening_seed(2));
        return p;
    }
};
