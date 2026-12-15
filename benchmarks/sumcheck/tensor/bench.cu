// Single-proof TensorZKP D2 benchmark. Use the native CUDA-core path for
// batch size 1, without the tensor-core path's CUTLASS or glog dependencies.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(cudaError_t status, const char* expr) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "tensor: %s failed: %s\n", expr, cudaGetErrorString(status));
        std::exit(1);
    }
}
#define CUDA_CALL(expr) check((expr), #expr)
// The D2 CUDA-core header only needs CUDA_CALL from basic_utils.h and no
// definitions from the unrelated tensor-core and curve kernels in sumcheck.h.
#define SPC_BASIC_UTILS_H_
#define __SUMCHECK_H__
#include "spmm/wgspmm/sumcheck_d2_blake3.cuh"

using F = BabyBear8;
namespace d2 = sumcheck_d2_blake3;
namespace d1 = sumcheck_d1_blake3;

// TensorZKP's fused kernel folds using challenge j and emits message j+1.
// The released driver seeds the first fold and emits only log2(n)-1 messages.
// Complete the protocol by generating message 0 on the original tables.
// The third point is -1 (2*f0-f1), following the actual kernel arithmetic.
__global__ void first_message(const F* f, const F* g, uint64_t* sums, int half) {
    extern __shared__ F local_sum[];
    F acc[3]{};
    int t = threadIdx.x;
    for (int i = blockIdx.x * blockDim.x + t; i < half; i += gridDim.x * blockDim.x) {
        F a = f[i], b = f[i + half], c = g[i], d = g[i + half];
        acc[0] = acc[0] + a * c;
        acc[1] = acc[1] + b * d;
        acc[2] = acc[2] + (a + a - b) * (c + c - d);
    }
    for (int k = 0; k < 3; ++k) local_sum[t + k * blockDim.x] = acc[k];
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (t < stride) {
            for (int k = 0; k < 3; ++k) {
                int pos = t + k * blockDim.x;
                local_sum[pos] = local_sum[pos] + local_sum[pos + stride];
            }
        }
        __syncthreads();
    }
    if (t < 8) {
        for (int k = 0; k < 3; ++k) {
            auto lanes = reinterpret_cast<const uint32_t*>(local_sum + k * blockDim.x);
            atomicAdd(reinterpret_cast<unsigned long long*>(sums + k * 8 + t),
                      static_cast<unsigned long long>(lanes[t]));
        }
    }
}

// Match FlashProve's boundary, including the final challenge and both MLE values.
__global__ void final_fold(F* f, F* g, const F* r) {
    f[0] = f[0] + *r * (f[1] - f[0]);
    g[0] = g[0] + *r * (g[1] - g[0]);
}

static void prove(int log_n, F* f, F* g, F* messages, F* challenges, uint64_t* sums) {
    int n = 1 << log_n;
    first_message<<<std::min(1024, n / 256), 128, 3 * 128 * sizeof(F)>>>(f, g, sums, n / 2);
    d2::reduce_h_to_bb8_kernel<<<1, 128>>>(sums, messages, 1);
    for (int j = 1; j < log_n; ++j) {
        d2::derive_r_kernel<<<1, 128>>>(messages + 3 * (j - 1), challenges + j - 1, 1);
        int quarter = n >> (j + 1);
        int threads = std::clamp(quarter, 8, 128);
        // Retain the native cap, avoiding blocks with no input for small rounds.
        int blocks = std::min(1024, (quarter + threads - 1) / threads);
        d2::sumcheck_d2_gpu_kernel_strided<<<blocks, threads, 3 * threads * sizeof(F)>>>(
            f, g, sums + 24 * j, challenges + j - 1, quarter, n);
        d2::reduce_h_to_bb8_kernel<<<1, 128>>>(sums + 24 * j, messages + 3 * j, 1);
    }
    d2::derive_r_kernel<<<1, 128>>>(messages + 3 * (log_n - 1), challenges + log_n - 1, 1);
    final_fold<<<1, 1>>>(f, g, challenges + log_n - 1);
}

// Replay the transcript on the CPU. Check the initial inner product, each
// sumcheck relation, each challenge, and the terminal product of the two MLEs.
static bool verify(std::vector<F>& f, std::vector<F>& g,
                   const std::vector<F>& messages, const std::vector<F>& challenges) {
    int n = f.size();
    F claim{};
    for (int i = 0; i < n; ++i) claim = claim + f[i] * g[i];
    const F inv2 = Utils::from_poly_coeffs((BabyBear::P + 1u) / 2u);
    for (int j = 0; n > 1; ++j) {
        const F* h = messages.data() + 3 * j;
        if (claim != h[0] + h[1]) return false;
        uint8_t bytes[96], digest[32];
        for (int k = 0; k < 3; ++k) d1::encode_babybear8_le(h[k], bytes + 32 * k);
        blake3::hash_short(bytes, sizeof(bytes), digest);
        F r = d1::bytes32_to_babybear8(digest);
        if (r != challenges[j]) return false;
        F linear = (h[1] - h[2]) * inv2;
        F quadratic = (h[1] + h[2]) * inv2 - h[0];
        claim = h[0] + r * (linear + r * quadratic);
        n /= 2;
        for (int i = 0; i < n; ++i) {
            f[i] = f[i] + r * (f[i + n] - f[i]);
            g[i] = g[i] + r * (g[i + n] - g[i]);
        }
    }
    return claim == f[0] * g[0];
}

static bool run(int log_n) {
    const int n = 1 << log_n;
    const size_t bytes = n * sizeof(F);
    std::vector<F> f(n), g(n), messages(3 * log_n), challenges(log_n), reference;
    for (int i = 0; i < n; ++i) {
        f[i] = Utils::from_poly_coeffs(1u + ((i * 17u + 3u) % 65521u));
        g[i] = Utils::from_poly_coeffs(1u + ((i * 31u + 7u) % 65521u));
    }

    F *df, *dg, *dm, *dr;
    uint64_t* sums;
    CUDA_CALL(cudaMalloc(&df, bytes));
    CUDA_CALL(cudaMalloc(&dg, bytes));
    CUDA_CALL(cudaMalloc(&dm, messages.size() * sizeof(F)));
    CUDA_CALL(cudaMalloc(&dr, challenges.size() * sizeof(F)));
    CUDA_CALL(cudaMalloc(&sums, log_n * 24 * sizeof(uint64_t)));

    using Clock = std::chrono::steady_clock;
    double times[9], host_times[9];
    for (int rep = -1; rep <= 9; ++rep) {
        CUDA_CALL(cudaMemset(sums, 0, log_n * 24 * sizeof(uint64_t)));
        CUDA_CALL(cudaDeviceSynchronize());
        auto host_start = Clock::now();
        CUDA_CALL(cudaMemcpy(df, f.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(dg, g.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CALL(cudaDeviceSynchronize());
        auto start = Clock::now();
        prove(log_n, df, dg, dm, dr, sums);
        CUDA_CALL(cudaDeviceSynchronize());
        auto stop = Clock::now();
        CUDA_CALL(cudaGetLastError());
        CUDA_CALL(cudaMemcpy(messages.data(), dm, messages.size() * sizeof(F),
                             cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(challenges.data(), dr, challenges.size() * sizeof(F),
                             cudaMemcpyDeviceToHost));
        auto host_stop = Clock::now();
        if (rep == -1) reference = messages;
        if (reference != messages) return false;
        if (rep > 0) {
            times[rep - 1] = std::chrono::duration<double, std::milli>(stop - start).count();
            host_times[rep - 1] = std::chrono::duration<double, std::milli>(host_stop - host_start).count();
        }
    }
    F folded_f, folded_g;
    CUDA_CALL(cudaMemcpy(&folded_f, df, sizeof(F), cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(&folded_g, dg, sizeof(F), cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaFree(df));
    CUDA_CALL(cudaFree(dg));
    CUDA_CALL(cudaFree(dm));
    CUDA_CALL(cudaFree(dr));
    CUDA_CALL(cudaFree(sums));
    if (!verify(f, g, messages, challenges) || folded_f != f[0] || folded_g != g[0]) return false;
    for (int i = 0; i < 9; ++i) {
        std::printf("tensor_resident,%d,%d,%.6f\n", log_n, i + 1, times[i]);
        std::printf("tensor_host,%d,%d,%.6f\n", log_n, i + 1, host_times[i]);
    }
    std::fflush(stdout);
    return true;
}

int main() {
    if (!d1::blake3_self_check()) {
        std::fprintf(stderr, "tensor: BLAKE3 self-check failed\n");
        return 1;
    }
    for (int log_n = 10; log_n <= 22; ++log_n) {
        if (!run(log_n)) {
            std::fprintf(stderr, "tensor: proof mismatch at log2_n=%d\n", log_n);
            return 1;
        }
        std::fprintf(stderr, "tensor: verified log2_n=%d\n", log_n);
    }
    return 0;
}
