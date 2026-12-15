// Standalone Blitzar C API benchmark. Proof of SQL itself uses a Rust CPU sumcheck.
#include <blitzar_api.h>
#include <boost/multiprecision/gmp.hpp>
#include <cuda_runtime_api.h>
#include <openssl/sha.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

using Scalar = std::array<unsigned char, 32>;  // canonical little-endian Scalar255
using Integer = boost::multiprecision::mpz_int;
using Clock = std::chrono::steady_clock;
const Integer modulus = (Integer(1) << 252) + Integer("27742317777372353535851937790883648493");

static Scalar encode(uint64_t x) {
    Scalar s{};
    for (unsigned j = 0; j < 8; ++j) s[j] = x >> (8 * j);
    return s;
}

static Integer decode(const Scalar& s) {
    Integer x;
    mpz_import(x.backend().data(), s.size(), -1, 1, 0, 0, s.data());
    return x;
}

// Blitzar invokes this callback after producing each round polynomial.
// Hash the previous digest and the three coefficients, then use 252 bits.
static void challenge(Scalar* result, void* context, const Scalar* coefficients,
                      unsigned length) noexcept {
    if (length != 3) std::abort();
    auto& digest = *static_cast<Scalar*>(context);
    unsigned char buf[4 * sizeof(Scalar)];
    std::memcpy(buf, digest.data(), sizeof(Scalar));
    std::memcpy(buf + sizeof(Scalar), coefficients, 3 * sizeof(Scalar));
    if (!SHA256(buf, sizeof(buf), digest.data())) std::abort();
    *result = digest;
    result->back() &= 0x0f;
}

// The GPU folds the low and high halves together, binding the MSB first.
// Evaluate the original tables independently with GMP, outside timing.
static Integer evaluate(const Scalar* table, unsigned n, const Integer* r) {
    if (n == 1) return decode(*table);
    Integer left = evaluate(table, n / 2, r + 1);
    Integer right = evaluate(table + n / 2, n / 2, r + 1);
    return (left + *r * (right - left)) % modulus;
}

static void verify(const std::vector<Scalar>& proof, const std::vector<Scalar>& point,
                   const std::vector<Scalar>& tables, uint64_t sum, Scalar digest) {
    Integer claim = sum;
    std::vector<Integer> challenges;
    for (unsigned j = 0; j < point.size(); ++j) {
        const Scalar* poly = proof.data() + 3 * j;
        const Integer a = decode(poly[0]), b = decode(poly[1]), c = decode(poly[2]);
        if ((2 * a + b + c) % modulus != claim)
            throw std::runtime_error("Blitzar round sum mismatch");
        Scalar hash;
        challenge(&hash, &digest, poly, 3);
        if (hash != point[j]) throw std::runtime_error("Blitzar transcript mismatch");
        const auto& r = challenges.emplace_back(decode(hash));
        claim = ((c * r + b) * r + a) % modulus;
    }
    const auto n = tables.size() / 2;
    Integer f = evaluate(tables.data(), n, challenges.data());
    Integer g = evaluate(tables.data() + n, n, challenges.data());
    if (((f * g) % modulus + modulus) % modulus != claim)
        throw std::runtime_error("Blitzar final product mismatch");
}

static void synchronize() {
    auto status = cudaDeviceSynchronize();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

static void benchmark(unsigned k) {
    const unsigned n = 1u << k;
    std::vector<Scalar> tables(2 * n);
    uint64_t sum = 0;
    for (unsigned i = 0; i < n; ++i) {
        const uint64_t f = 1 + (17 * i + 3) % 65521;
        const uint64_t g = 1 + (31 * i + 7) % 65521;
        tables[i] = encode(f);
        tables[n + i] = encode(g);
        sum += f * g;
    }
    const std::pair<Scalar, unsigned> product{encode(1), 2};
    const unsigned terms[] = {0, 1};
    const sumcheck_descriptor desc{tables.data(), &product, terms, n, 2, 1, 2, 2};
    std::vector<Scalar> proof(3 * k), point(k), verified_proof, verified_point;
    auto seed = encode(sum);
    seed[8] = k;
    for (int rep = -1; rep <= 9; ++rep) {
        auto digest = seed;
        std::fill(proof.begin(), proof.end(), Scalar{});
        std::fill(point.begin(), point.end(), Scalar{});
        synchronize();
        auto start = Clock::now();
        // This API allocates the workspace and uploads the input tables internally.
        sxt_prove_sumcheck(proof.data(), point.data(), SXT_FIELD_SCALAR255, &desc,
                           reinterpret_cast<void*>(&challenge), &digest);
        synchronize();
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (rep == -1) {
            verify(proof, point, tables, sum, seed);
            verified_proof = proof;
            verified_point = point;
        } else if (proof != verified_proof || point != verified_point) {
            throw std::runtime_error("Blitzar proof differs from verified warmup");
        }
        if (rep > 0) std::printf("blitzar_host,%u,%d,%.6f\n", k, rep, ms);
    }
    std::fflush(stdout);
    std::fprintf(stderr, "Blitzar Scalar255 GPU: verified 2^%u\n", k);
}

int main() try {
    // sxt_init otherwise honors an environment override even for SXT_GPU_BACKEND.
    if (unsetenv("BLITZAR_BACKEND") != 0) throw std::runtime_error("unsetenv failed");
    const sxt_config config{SXT_GPU_BACKEND, 0};
    if (sxt_init(&config) != 0) throw std::runtime_error("Blitzar GPU init failed");
    for (unsigned k = 10; k <= 22; ++k) benchmark(k);
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Blitzar error: %s\n", error.what());
    return 1;
}
