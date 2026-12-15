#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include "libstl-cuda/memory.cuh"
#include "libstl-cuda/vector.cuh"
#include "libstl-cuda/utility.cuh"
#include "libff-cuda/fields/bigint_host.cuh"
#include "libff-cuda/fields/fp_host.cuh"
#include "libmatrix-cuda/transpose/transpose_ell2csr.cuh"
#include "libmatrix-cuda/spmv/csr-balanced.cuh"
#include "libff-cuda/scalar_multiplication/multiexp.cuh"
#include "libff-cuda/fields/fp.cuh"
#include "libff-cuda/curves/alt_bn128/alt_bn128_init.cuh"
#include "libfqfft-cuda/libfqfft/evaluation_domain/domains/basic_radix2_domain.cuh"
#include "../primitives/scalars.h"
#undef cudaDeviceSynchronize

using F = libff::alt_bn128_Fr;
using G = libff::alt_bn128_G1;
using Domain = libfqfft::basic_radix2_domain<F>;
using Clock = std::chrono::steady_clock;
using FV = libstl::vector<F>;
constexpr int blocks = 512, threads = 32, count = blocks*threads;
#define CHECK(x) do { cudaError_t rc = (x); if(rc != cudaSuccess) { \
    fprintf(stderr,"cuZK line %d: %s: %s\n",__LINE__,#x,cudaGetErrorString(rc)); exit(1); } } while(0)

struct State {
    F field, coset;
    G group;
    Domain dom;
    FV a,b,c;
    libstl::vector<G> bases;
    int error;
};
__global__ void init(State* s) {
    gmp_init_allocator_();
    libff::init_alt_bn128_params();
    new (s) State();
    s->field = F(&libff::alt_bn128_fp_params_r);
    s->coset = F(s->field.params, *s->field.params->multiplicative_generator);
    s->group = G(&libff::g1_params);
}

__global__ void resize(State* s, int n, F* a, F* b, F* c, G* g) {
    s->dom = Domain(n, &s->field);
    s->a._data = a; s->b._data = b; s->c._data = c; s->bases._data = g;
    s->a._size = s->b._size = s->c._size = s->bases._size = n;
    s->error = 0;
}

__device__ F input_a(int i) { return F(&libff::alt_bn128_fp_params_r,1+(i*17+3)%65521); }
__device__ F input_b(int i) { return F(&libff::alt_bn128_fp_params_r,1+(i*31+7)%65521); }

__global__ void reduce(FV* v,int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if(i<n) (*v)[i] += (*v)[i+n];
}
__global__ void combine(State* s, bool product) {
    for (int i=blockDim.x*blockIdx.x+threadIdx.x; i<s->dom.m; i+=count) {
        if(product) s->a[i] *= s->b[i];
        else s->a[i] -= s->c[i];
    }
}

// Same sequence as cuZK's r1cs_to_qap.cu lines 362-405. The input vectors
// already contain A, B, C evaluations, one multiplication per domain row.
void quotient(State* s) {
    auto& d=s->dom;
    d.ppiFFT_host(s->a,count);
    d.ppiFFT_host(s->b,count);
    d.ppcosetFFT_host(s->a,s->coset,count);
    d.ppcosetFFT_host(s->b,s->coset,count);
    combine<<<blocks,threads>>>(s,true);
    CHECK(cudaStreamSynchronize(0));
    d.ppiFFT_host(s->c,count);
    d.ppcosetFFT_host(s->c,s->coset,count);
    combine<<<blocks,threads>>>(s,false);
    CHECK(cudaStreamSynchronize(0));
    d.p_divide_by_Z_on_coset_host(s->a,blocks,threads);
    d.ppicosetFFT_host(s->a,s->coset,count);
}

template<class T> T* allocate(size_t n) {
    T* result;
    CHECK(cudaMalloc(&result,sizeof(T)*n));
    return result;
}

// The maximum keeps both signed 32-bit input formulae (including 31*i+7)
// in range. The largest Groth16 MSM then has 3*2^26 entries.
constexpr int max_log_n = 26;
constexpr size_t arena_margin = 128ull << 20;

// Native multiexp.cu allocates all windows' buckets but releases each
// window's CSR workspace before the next. The ELL/CSR indices and offsets
// take 32 bytes/entry while transposing. SpMV drops the offsets (8 bytes)
// and uses <= 1/10 of a group element per entry for large rows, or
// <= 1/320 for medium rows. Round up and allow fixed space for metadata,
// padded small matrices, reductions, field parameters and scalar temporaries.
template<class T> size_t msm_arena_bytes(size_t n, bool compact=false) {
    static_assert(sizeof(T) <= 272 && sizeof(size_t) == 8);
    const size_t log_n = libff::log2(n);
    const size_t width = log_n - log_n/3 + 2;
    const size_t windows = (254 + width - 1)/width;
    const size_t buckets = (size_t(1) << width) * (windows*sizeof(T) + sizeof(size_t));
    // For G1, 8 + 16 + 128/10 = 36.8 bytes/entry in the worst SpMV
    // case. The compact proof retains 40 bytes, plus arena_margin.
    const size_t per_entry = sizeof(T) <= 128 ? (compact ? 40 : 48) : 64;
    return arena_margin + buckets + per_entry*n;
}

void check_workspace(size_t arena_bytes, size_t table_bytes) {
    int devices;
    CHECK(cudaGetDeviceCount(&devices));
    if (devices != 1) {
        fprintf(stderr, "cuZK needs one visible GPU, found %d\n", devices);
        exit(2);
    }
    size_t available, total;
    CHECK(cudaMemGetInfo(&available, &total));
    fprintf(stderr, "cuZK workspace %zu MiB, tables %zu MiB, free %zu MiB\n",
            arena_bytes >> 20, table_bytes >> 20, available >> 20);
    if (arena_bytes + table_bytes > available) {
        fprintf(stderr, "Insufficient GPU memory for cuZK\n");
        exit(1);
    }
}

