#pragma once
#include <cstdint>
#include "api/bn254.h"
#include "common/halo2_ffi.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
using Fr = bn254::scalar_t;
using Aff = bn254::affine_t;
using G1 = bn254::projective_t;

inline void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
inline void check(RustError e) {
    if (e.code) throw std::runtime_error(e.message ? e.message : "Halo2 CUDA error");
}
inline void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { if (n) check(cudaMalloc(&p, n*sizeof(T))); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { if (p) cudaFree(p); }
    void upload(const T* host, size_t n) { check(cudaMemcpy(p, host, n*sizeof(T), cudaMemcpyHostToDevice)); }
    void read(T* host, size_t n) const { check(cudaMemcpy(host, p, n*sizeof(T), cudaMemcpyDeviceToHost)); }
};
template<class Run, class Verify>
void measure(const char* name, const char* op, int k, Run run, Verify verify) {
    using Clock = std::chrono::steady_clock;
    std::fprintf(stderr, "%s %s 2^%d ... ", name, op, k);
    for (int rep=0; rep<=5; ++rep) {
        check(cudaDeviceSynchronize());
        auto start = Clock::now();
        run();
        check(cudaDeviceSynchronize());
        auto stop = Clock::now();
        check(cudaGetLastError());
        verify();
        double ms = std::chrono::duration<double, std::milli>(stop-start).count();
        if (rep) std::printf("%s,%s,%d,%d,%d,%.6f\n", name, op, k, k, rep, ms);
    }
    std::fflush(stdout);
    std::fprintf(stderr, "verified\n");
}
enum class Backend { all, icicle, halo_gpu, blitzar };

struct Sizes {
    int first=10, last=22;
    Backend backend=Backend::all;
};

inline Sizes parse_sizes(int argc, char** argv, int limit, bool msm) {
    Sizes sizes;
    if (argc==1) return sizes;
    const bool only=!std::strcmp(argv[1],"--only");
    require(only ? (argc==3 || (msm && argc==4)) : argc==2,
            msm ? "expected [max_k] or --only k [icicle|halo_gpu|blitzar]"
                : "expected [max_k] or --only k");
    const char* arg=argv[only ? 2 : 1];
    const char* end=arg+std::strlen(arg);
    auto parsed=std::from_chars(arg,end,sizes.last);
    require(parsed.ec==std::errc{} && parsed.ptr==end && sizes.last>=10 && sizes.last<=limit,
            "expected an integer exponent in [10,27]");
    if (only) sizes.first=sizes.last;
    if (argc==4) {
        if (!std::strcmp(argv[3],"icicle")) sizes.backend=Backend::icicle;
        else if (!std::strcmp(argv[3],"halo_gpu")) sizes.backend=Backend::halo_gpu;
        else if (!std::strcmp(argv[3],"blitzar")) sizes.backend=Backend::blitzar;
        else throw std::invalid_argument("expected icicle, halo_gpu or blitzar");
    }
    return sizes;
}

template<class Run> int sweep(int argc, char** argv, int limit, bool msm, Run run) {
    try {
        auto sizes=parse_sizes(argc,argv,limit,msm);
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, 0));
        require(std::strstr(prop.name,"H100"), "expected an H100");
        std::fprintf(stderr, "GPU %s\n", prop.name);
        run(sizes);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
