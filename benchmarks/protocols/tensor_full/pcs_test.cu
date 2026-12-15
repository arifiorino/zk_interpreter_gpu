// Standalone PCS test, deliberately independent of the gate sumcheck.
#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>
#define SPC_BASIC_UTILS_H_
#define __SUMCHECK_H__
#define CUDA_CALL(expr) do {auto rc_=(expr); if(rc_!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc_));} while(0)
#include "spmm/wgspmm/sumcheck_d1_blake3.cuh"
#include "pcs.cuh"
using namespace pcs;

int main() {
    for (int k: {10,16,22}) {
        int n=1<<k;
        Vec x(n), point(k);
        // Test all extension coefficients with different data, including high bits.
        std::mt19937 rng(18801);
        for (auto *set:{&x,&point}) {
            for (auto& val: *set) {
                uint32_t coeff[8];
                for (auto& c:coeff) c=rng()%BabyBear::P;
                val=Utils::from_poly_coeffs(coeff);
            }
        }
        Table t(k), other(k,&t);
        DeviceArray<F> input(n);
        input.upload(x.data(),n);
        Digest root=t.commit(input.p);
        CUDA_CALL(cudaMemset(input.p,0,n*sizeof(F)));
        if (other.commit(input.p)==root) throw std::runtime_error("matched unrelated commitments");
        Digest seed=derive(root,777,k);
        auto pf=t.open(point,seed);
        for (int j=0;j<k;++j) {
            n/=2;
            for (int i=0;i<n;++i) x[i]=x[i]+point[j]*(x[i+n]-x[i]);
        }
        auto valid=[&]{return verify(k,root,point,seed,x[0],pf);};
        if (!valid()) throw std::runtime_error("valid opening rejected");
        auto flip=[&](F& v){
            const auto backup=v;
            v=v+Utils::from_poly_coeffs(1u);
            if (valid()) throw std::runtime_error("mutation accepted");
            v=backup;
        };
        flip(x[0]);
        flip(pf.polys[2]);
        flip(pf.polys[t.s.cols+1]);
        flip(pf.values[0]);
        pf.paths[0][12]^=1;
        if (valid()) throw std::runtime_error("invalid path accepted");
        printf("k=%d verified independently folded value and rejected five corruptions, opening bytes=%zu\n",k,pf.bytes());
    }
}
