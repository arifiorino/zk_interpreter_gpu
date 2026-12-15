// Compare the arithmetic used by the Pascal kernels with FlashProve's CPU field.
#include "pascal_field.h"
#include "field/field.h"
#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>

namespace pd = pascal_device;
using Word = std::uint64_t;
using Triple = std::array<Word, 3>;

void compare(pd::E actual, blk::E expected, const char *operation) {
  for (unsigned i = 0; i < 3; ++i) {
    if (actual.c[i].value != expected.c[i].v) throw std::runtime_error(operation);
  }
}

void test_pair(Triple a, Triple b) {
  const pd::E x{{{a[0]}, {a[1]}, {a[2]}}}, y{{{b[0]}, {b[1]}, {b[2]}}};
  const blk::E u = blk::E::from(blk::F{a[0]}, blk::F{a[1]}, blk::F{a[2]});
  const blk::E v = blk::E::from(blk::F{b[0]}, blk::F{b[1]}, blk::F{b[2]});
  compare(x + y, u + v, "extension addition");
  compare(x - y, u - v, "extension subtraction");
  compare(x * y, u * v, "extension multiplication");
  compare(pd::E::from(x.c[0] * y.c[0]), blk::E::from(u.c[0] * v.c[0]), "base multiplication");
}

int main() {
  static_assert(pd::MODULUS == blk::P);
  constexpr Word p = blk::P;
  constexpr Word edges[] = {0, 1, 2, (1ULL << 32) - 1, 1ULL << 32, (1ULL << 32) + 1,
                            (1ULL << 63) - 1, 1ULL << 63, p - (1ULL << 32), p - 2, p - 1};
  for (Word a : edges) {
    for (Word b : edges) {
      test_pair({a, 0, b}, {b, a, 0});
      test_pair({a, a, a}, {b, b, b});
    }
  }
  std::mt19937_64 rng(1234);
  auto draw = [&]() { return rng() % p; };
  for (unsigned i = 0; i < 100000; ++i) {
    Triple a{draw(), draw(), draw()}, b{draw(), draw(), draw()};
    test_pair(a, b);
  }
  std::cout << "Pascal field operations matched FlashProve's CPU arithmetic.\n";
}
