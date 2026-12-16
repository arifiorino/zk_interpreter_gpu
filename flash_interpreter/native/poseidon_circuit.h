#pragma once
#include <array>
#include <stdexcept>
#include <vector>

#include "engine/table.h"
#include "poseidon_constants.h"

namespace flash_poseidon {
using blk::E;
using blk::F;
inline constexpr unsigned GATE_BITS = 9;
inline constexpr unsigned GATES = 1u << GATE_BITS;
inline constexpr unsigned OUTPUT_GATE = 480;
inline constexpr unsigned ACTIVE_GATES = OUTPUT_GATE + 4;

inline std::array<F, WIDTH> permute(std::array<F, WIDTH> state) {
  for (unsigned round = 0; round < ROUNDS; ++round) {
    for (unsigned lane = 0; lane < WIDTH; ++lane) state[lane] = state[lane] + F{ROUND_CONSTANTS[round][lane]};
    for (unsigned lane = 0; lane < ((round < 4 || round >= 26) ? WIDTH : 1); ++lane) {
      const F x = state[lane], x2 = x * x, x4 = x2 * x2;
      state[lane] = x4 * x2 * x;
    }
    std::array<F, WIDTH> next{};
    for (unsigned row = 0; row < WIDTH; ++row) {
      for (unsigned i = 0; i < WIDTH; ++i) next[row] = next[row] + state[(i + row) % WIDTH] * F{MDS_CIRC[i]};
      next[row] = next[row] + state[row] * F{MDS_DIAG[row]};
    }
    state = next;
  }
  return state;
}

// Affine expressions in the committed C row. These public expressions define
// every gate's wiring; the verifier reconstructs them without any witness.
struct Affine {
  F constant{};
  std::array<F, GATES> terms{};
  static Affine variable(unsigned gate) { Affine x; x.terms[gate] = F::one(); return x; }
  static Affine one() { Affine x; x.constant = F::one(); return x; }
  void add_scaled(const Affine &x, F scale) {
    constant = constant + x.constant * scale;
    for (unsigned j = 0; j < GATES; ++j) terms[j] = terms[j] + x.terms[j] * scale;
  }
};
struct Circuit {
  std::array<Affine, ACTIVE_GATES> left, right;
  Circuit() {
    std::array<Affine, WIDTH> state;
    for (unsigned lane = 0; lane < 8; ++lane) {
      state[lane] = Affine::variable(lane);
      left[lane] = state[lane];
      right[lane] = Affine::one();
    }
    unsigned gate = 8;
    auto mul = [&](const Affine &a, const Affine &b) {
      left[gate] = a; right[gate] = b;
      return Affine::variable(gate++);
    };
    for (unsigned round = 0; round < ROUNDS; ++round) {
      for (unsigned lane = 0; lane < WIDTH; ++lane) state[lane].constant = state[lane].constant + F{ROUND_CONSTANTS[round][lane]};
      for (unsigned lane = 0; lane < ((round < 4 || round >= 26) ? WIDTH : 1); ++lane) {
        const Affine x = state[lane], x2 = mul(x, x), x4 = mul(x2, x2), x6 = mul(x4, x2);
        state[lane] = mul(x6, x);
      }
      std::array<Affine, WIDTH> next;
      for (unsigned row = 0; row < WIDTH; ++row) {
        for (unsigned i = 0; i < WIDTH; ++i) next[row].add_scaled(state[(i + row) % WIDTH], F{MDS_CIRC[i]});
        next[row].add_scaled(state[row], F{MDS_DIAG[row]});
      }
      state = std::move(next);
    }
    if (gate != OUTPUT_GATE) throw std::runtime_error("incorrect Poseidon circuit gate count");
    for (unsigned lane = 0; lane < 4; ++lane) (void)mul(state[lane], Affine::one());
  }
};
inline const Circuit &circuit() { static const Circuit value; return value; }

// Rows X0..X7, H0..H3 -> three gate-major rows A, B, C. H is supplied by
// the witness, so the multiplication and wiring arguments enforce its value.
inline blk::Table trace_cpu(const blk::Table &witness) {
  if (witness.deg != 1 || witness.rows != 12) throw std::runtime_error("Poseidon requires twelve base-field witness rows");
  const size_t n = witness.len, length = GATES * n;
  blk::Table trace(1, 3, length);
  for (size_t i = 0; i < n; ++i) {
    unsigned gate = 0;
    auto mul = [&](F a, F b) {
      trace.a[gate * n + i] = a;
      trace.a[length + gate * n + i] = b;
      trace.a[2 * length + gate * n + i] = a * b;
      ++gate;
      return a * b;
    };
    std::array<F, WIDTH> state{};
    for (unsigned lane = 0; lane < 8; ++lane) state[lane] = mul(witness.a[lane * n + i], F::one());
    for (unsigned round = 0; round < ROUNDS; ++round) {
      for (unsigned lane = 0; lane < WIDTH; ++lane) state[lane] = state[lane] + F{ROUND_CONSTANTS[round][lane]};
      for (unsigned lane = 0; lane < ((round < 4 || round >= 26) ? WIDTH : 1); ++lane) {
        const F x = state[lane], x2 = mul(x, x), x4 = mul(x2, x2), x6 = mul(x4, x2);
        state[lane] = mul(x6, x);
      }
      std::array<F, WIDTH> next{};
      for (unsigned row = 0; row < WIDTH; ++row) {
        for (unsigned j = 0; j < WIDTH; ++j) next[row] = next[row] + state[(j + row) % WIDTH] * F{MDS_CIRC[j]};
        next[row] = next[row] + state[row] * F{MDS_DIAG[row]};
      }
      state = next;
    }
    if (gate != OUTPUT_GATE) throw std::runtime_error("incorrect Poseidon trace gate count");
    for (unsigned lane = 0; lane < 4; ++lane) {
      (void)mul(state[lane], F::one());
      trace.a[2 * length + (OUTPUT_GATE + lane) * n + i] = witness.a[(8 + lane) * n + i];
    }
  }
  return trace;
}

inline void check_known_answers() {
  for (unsigned test = 0; test < KNOWN_ANSWER_COUNT; ++test) {
    std::array<F, WIDTH> input;
    for (unsigned lane = 0; lane < WIDTH; ++lane) input[lane] = F{KNOWN_INPUTS[test][lane]};
    auto output = permute(input);
    for (unsigned lane = 0; lane < WIDTH; ++lane)
      if (output[lane] != F{KNOWN_OUTPUTS[test][lane]}) throw std::runtime_error("Poseidon known-answer mismatch");
  }
}
} // namespace flash_poseidon
