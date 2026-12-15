// Canonical Goldilocks elements and F[X]/(X^3-2) for the CUDA 12.x target.
// This translation unit is independent of the H100 engine and its toolkit.
#pragma once
#include <cstdint>
#ifdef __CUDACC__
#define PASCAL_HD __host__ __device__
#else
#define PASCAL_HD
#endif

namespace pascal_device {
using Word = std::uint64_t;
constexpr Word MODULUS = 0xffffffff00000001ULL;
constexpr Word EPSILON = 0xffffffffULL;  // 2^64 mod p

struct F { Word value; };
PASCAL_HD inline F operator+(F a, F b) {
  Word sum = a.value + b.value;
  if (sum < a.value) return {sum + EPSILON};
  return {sum < MODULUS ? sum : sum - MODULUS};
}
PASCAL_HD inline F operator-(F a, F b) {
  Word delta = a.value - b.value;
  return {a.value < b.value ? delta - EPSILON : delta};
}
PASCAL_HD inline F operator*(F a, F b) {
  Word lo = a.value * b.value;
#ifdef __CUDA_ARCH__
  Word hi = __umul64hi(a.value, b.value);
#else
  Word hi = static_cast<Word>((static_cast<unsigned __int128>(a.value) * b.value) >> 64);
#endif
  // hi*2^64 + lo = lo - (hi >> 32) + (hi mod 2^32)*(2^32-1) in F.
  F low{lo < MODULUS ? lo : lo - MODULUS};
  return (low - F{hi >> 32}) + F{(hi & EPSILON) * EPSILON};
}

struct E {
  F c[3];
  PASCAL_HD static E zero() { return {}; }
  PASCAL_HD static E from(F x) { return {{x, F{0}, F{0}}}; }
};
PASCAL_HD inline E operator+(const E &a, const E &b) {
  return {{a.c[0]+b.c[0], a.c[1]+b.c[1], a.c[2]+b.c[2]}};
}
PASCAL_HD inline E operator-(const E &a, const E &b) {
  return {{a.c[0]-b.c[0], a.c[1]-b.c[1], a.c[2]-b.c[2]}};
}
PASCAL_HD inline E &operator+=(E &a, const E &b) { return a = a+b; }
PASCAL_HD inline E operator*(const E &a, const E &b) {
  F degree3 = a.c[1]*b.c[2] + a.c[2]*b.c[1];
  F degree4 = a.c[2]*b.c[2];
  return {{a.c[0]*b.c[0] + degree3 + degree3,
           a.c[0]*b.c[1] + a.c[1]*b.c[0] + degree4 + degree4,
           a.c[0]*b.c[2] + a.c[1]*b.c[1] + a.c[2]*b.c[0]}};
}
} // namespace pascal_device
#undef PASCAL_HD
