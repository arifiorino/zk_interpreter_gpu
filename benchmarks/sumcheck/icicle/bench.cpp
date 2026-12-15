// Supplemental ICICLE v4.0.0 measurement. The pinned v2.8.0 has no sumcheck.
#define FIELD_ID GOLDILOCKS
#include "icicle/program/returning_value_program.h"
#include "icicle/hash/keccak.h"
#include "icicle/sumcheck/sumcheck.h"
#include "icicle/runtime.h"
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <stdexcept>

using namespace icicle;
using F = field_config::scalar_t;
using Clock = std::chrono::steady_clock;

static SumcheckTranscriptConfig<F> transcript(const Hash& hash) {
    return {hash, "inner_product", "round", "challenge", F::from(18)};
}

// The library verifies the initial sum and consecutive round relations.
// Also bind the last message to independent CPU folds of the input tables.
static void verify(Sumcheck<F>& sc, const Hash& hash, const SumcheckProof<F>& proof,
                   F sum, std::vector<F>& f, std::vector<F>& g, int k) {
    if (proof.get_nof_round_polynomials() != unsigned(k))
        throw std::runtime_error("unexpected round count");
    bool valid = false;
    ICICLE_CHECK(sc.verify(proof, sum, transcript(hash), valid));
    if (!valid) throw std::runtime_error("invalid round relations");
    SumcheckTranscript<F> tr(sum, k, 2, transcript(hash));
    size_t n = f.size();
    for (int j = 0; j < k - 1; ++j) {
        F r = tr.get_alpha(proof.get_const_round_polynomial(j));
        n /= 2;
        for (auto* table : {&f, &g}) {
            auto& a = *table;
            for (size_t i = 0; i < n; ++i)
                a[i] = a[2*i] + r * (a[2*i + 1] - a[2*i]);
        }
    }
    const auto& last = proof.get_const_round_polynomial(k - 1);
    if (last[0] != f[0] * g[0] || last[1] != f[1] * g[1] ||
        last[2] != (f[1] + f[1] - f[0]) * (g[1] + g[1] - g[0]))
        throw std::runtime_error("incorrect terminal polynomial");
}

int main() try {
    const auto dir = std::filesystem::canonical("/proc/self/exe").parent_path() / "icicle4/lib/backend";
    ICICLE_CHECK(icicle_load_backend((dir / "cuda/libicicle_backend_cuda_device.so").c_str(), false));
    ICICLE_CHECK(icicle_load_backend((dir / "goldilocks/cuda").c_str(), false));
    // The Fiat-Shamir transcript hashes one short host message at a time.
    ICICLE_CHECK(icicle_set_device("CPU"));
    auto hash = create_sha3_256_hash();
    ICICLE_CHECK(icicle_set_device("CUDA"));
    auto sc = create_sumcheck<F>();
    CombineFunction<F> product([](const std::vector<Symbol<F>>& x){ return x[0] * x[1]; }, 2);
    SumcheckConfig cfg;
    cfg.are_inputs_on_device = true;
    for (int k = 10; k <= 22; ++k) {
        const int n = 1 << k;
        const size_t bytes = n * sizeof(F);
        std::vector<F> f(n), g(n);
        F sum = F::zero();
        for (int i = 0; i < n; ++i) {
            f[i] = F::from(1u + (17u*i + 3u) % 65521u);
            g[i] = F::from(1u + (31u*i + 7u) % 65521u);
            sum = sum + f[i] * g[i];
        }
        std::vector<F*> inputs;
        for (int i = 0; i < 2; ++i) {
            void* p = nullptr;
            ICICLE_CHECK(icicle_malloc(&p, bytes));
            inputs.push_back(static_cast<F*>(p));
        }
        SumcheckProof<F> reference;
        double times[9];
        for (int rep = -1; rep <= 9; ++rep) {
            ICICLE_CHECK(icicle_copy_to_device(inputs[0], f.data(), bytes));
            ICICLE_CHECK(icicle_copy_to_device(inputs[1], g.data(), bytes));
            SumcheckProof<F> proof;
            auto config = transcript(hash);
            ICICLE_CHECK(icicle_device_synchronize());
            auto start = Clock::now();
            ICICLE_CHECK(sc.get_proof(inputs, n, sum, product, std::move(config), cfg, proof));
            ICICLE_CHECK(icicle_device_synchronize());
            auto stop = Clock::now();
            if (rep > 0) times[rep - 1] = std::chrono::duration<double, std::milli>(stop - start).count();
            if (proof.get_nof_round_polynomials() != unsigned(k))
                throw std::runtime_error("unexpected proof length");
            for (int j = 0; j < k; ++j) {
                const auto& h = proof.get_const_round_polynomial(j);
                if (h.size() != 3 || (rep >= 0 && h != reference.get_const_round_polynomial(j)))
                    throw std::runtime_error("unexpected or inconsistent proof");
            }
            if (rep == -1) reference = std::move(proof);
        }
        for (auto p : inputs) ICICLE_CHECK(icicle_free(p));
        verify(sc, hash, reference, sum, f, g, k);
        std::fprintf(stderr, "icicle4: verified log2_n=%d\n", k);
        for (int r = 1; r <= 9; ++r) std::printf("icicle4,%d,%d,%.6f\n", k, r, times[r-1]);
        std::fflush(stdout);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "icicle4: %s\n", e.what());
    return 1;
}
