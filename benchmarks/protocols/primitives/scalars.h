#pragma once
#include <stdint.h>

// Deterministic full-width inputs for benchmarks. The high limb bound is
// strictly smaller than the high limb of the BN254 scalar modulus.
__host__ __device__ inline void dense_scalar(uint32_t* limbs, uint32_t i) {
    uint64_t state = 4ull * i;
    for (int j = 0; j < 4; ++j) {
        uint64_t z = (state + j + 1) * 0x9e3779b97f4a7c15ull;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= z >> 31;
        limbs[2*j] = uint32_t(z);
        limbs[2*j+1] = uint32_t(z >> 32);
    }
    limbs[7] %= 0x30644e72u;
}
