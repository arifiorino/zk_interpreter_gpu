#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include "engine/encode.cuh"

// Run one full, unmasked Goldilocks polynomial through the native row
// encoder. This is a forward coset transform, in FlashProve's point order.
int main(int argc, char **argv) {
    using namespace blk;
    using Clock = std::chrono::steady_clock;
    unsigned first=10, last=22;
    if (argc!=1) {
        if (argc!=2) {
            std::fprintf(stderr,"Usage: %s [log2_length]\n",argv[0]);
            return 2;
        }
        const char *end=argv[1]+std::strlen(argv[1]);
        auto parsed=std::from_chars(argv[1],end,first);
        // SlabEncoder::store accepts at most 2^30 evaluations.
        if (parsed.ec!=std::errc() || parsed.ptr!=end || first<10 || first>30) {
            std::fprintf(stderr,"Expected one log2 length between 10 and 30\n");
            return 2;
        }
        last=first;
    }
    cudaDeviceProp prop{};
    ENGINE_CK(cudaGetDeviceProperties(&prop, 0));
    if (!std::strstr(prop.name,"H100")) return 1;
    CardTable tables;
    SlabEncoder encoder;
    for (unsigned k=first; k<=last; k+=2) {
        const size_t n = size_t(1) << k;
        if (argc==2) {
            // The GPU stores input, output, transform table and a full slab.
            const size_t bytes=(SLAB_ROWS+3)*n*sizeof(u64);
            size_t free_bytes,total_bytes;
            ENGINE_CK(cudaMemGetInfo(&free_bytes,&total_bytes));
            if (free_bytes<bytes) {
                std::fprintf(stderr,"FlashProve 2^%u requires at least %zu MiB, %zu MiB available\n",
                             k,bytes>>20,free_bytes>>20);
                return 3;
            }
        }
        std::vector<u64> x(n), actual(n);
        std::vector<F> expected(n);
        for (size_t i=0; i<n; ++i) {
            x[i]=1+(17*i+3)%65521;
            expected[i]=F{x[i]};
        }
        Encoder(Code{k,n,0}).evaluate(expected.data());
        Card<u64> in(n), out(n);
        in.from_host(x.data(),n);
        const std::vector<RowSource> rows{{in.get(),nullptr,1,1,Cell::WORD,n,0,0,0}};
        for (bool transfer : {false,true}) {
            const char *op = transfer ? "coset_ntt_host" : "coset_ntt";
            for (int rep=0; rep<=5; ++rep) {
                ENGINE_CK(cudaDeviceSynchronize());
                auto start=Clock::now();
                if (transfer) in.from_host(x.data(),n);
                encoder.store(rows,k,tables,out.get());
                if (transfer) out.to_host(actual.data());
                ENGINE_CK(cudaDeviceSynchronize());
                auto end=Clock::now();
                if (!transfer) out.to_host(actual.data());
                for (size_t i=0; i<n; ++i) {
                    if (!(F{actual[i]}==expected[i])) {
                        std::fprintf(stderr,"Mismatch at k=%u, i=%zu\n", k,i);
                        return 1;
                    }
                }
                if (rep) std::printf("flash,%s,%u,%u,%d,%.6f\n",op,k,k,rep,
                    std::chrono::duration<double,std::milli>(end-start).count());
            }
            std::fprintf(stderr,"FlashProve %s 2^%u verified against CPU\n",op,k);
        }
        if (argc==2)
            std::fprintf(stderr,"FlashProve 2^%u process CUDA pool high water %zu MiB used, %zu MiB reserved\n",k,
                         card_pool_number(cudaMemPoolAttrUsedMemHigh)>>20,
                         card_pool_number(cudaMemPoolAttrReservedMemHigh)>>20);
    }
}
