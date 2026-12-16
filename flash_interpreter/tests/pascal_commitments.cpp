#include "../native/pascal_commit.h"

#include "code/code.h"
#include "engine/table.h"
#include "tree/opening.h"

#include <algorithm>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace flash_pascal {
namespace {
using namespace blk;

struct Counts {
  size_t encoded_cases = 0, encoded_words = 0;
  size_t leaf_cases = 0, leaves = 0, parent_levels = 0, parents = 0;
  size_t openings = 0, rejected_alterations = 0;
};

[[noreturn]] void fail(const std::string &what) {
  throw std::runtime_error("Pascal commitment self-test: " + what);
}

// This generator is confined to the differential tests. Production commitments
// continue to draw their own tails and salts from the prover's Coins.
F test_field(std::mt19937_64 &random, size_t i) {
  switch (i % 11) {
  case 0: return F::zero();
  case 1: return F::one();
  case 2: return F{P - 1};
  case 3: return F{P - 2};
  case 4: return F{0xffffffffull};
  case 5: return F{0x100000000ull};
  case 6: return F{0x8000000000000000ull};
  default: return from_u64(random());
  }
}

Digest test_digest(std::mt19937_64 &random) {
  Digest result{};
  for (u32 &word : result.w) word = static_cast<u32>(random());
  result.w[0] |= 1; // Starts must be nonzero.
  return result;
}

struct Words {
  size_t rows = 0, n = 0;
  std::vector<F> cpu, gpu;
  EncodedRows view() const { return EncodedRows{rows, n, gpu.data()}; }
};

Words check_encoding(const Code &code, unsigned deg, size_t rows,
                     std::mt19937_64 &random, Counts &count) {
  if (!code_ok(code)) fail("invalid test code");
  Table message(deg, rows, code.ell), tail(deg, rows, code.r);
  for (size_t i = 0; i < message.a.size(); ++i) message.a[i] = test_field(random, i);
  for (size_t i = 0; i < tail.a.size(); ++i) tail.a[i] = test_field(random, i + 2);
  Words result;
  result.rows = rows * deg;
  result.n = code.n();
  result.cpu.resize(result.rows * result.n);
  // The sentinel is canonical and different from the zero-initialized reference.
  result.gpu.assign(result.cpu.size(), F{P - 1});
  const Encoder reference(code);
  for (size_t row = 0; row < rows; ++row) {
    if (deg == 1) {
      reference.encode(message.a.data() + row * code.ell,
                       code.r ? tail.a.data() + row * code.r : nullptr,
                       result.cpu.data() + row * result.n);
    } else {
      // Use the reference's extension-field transform, not three copies of the
      // GPU's coordinate extraction, to catch a mistaken extension-row layout.
      std::vector<E> m(code.ell), t(code.r), word(result.n);
      for (size_t j = 0; j < m.size(); ++j) m[j] = message.at(row, j);
      for (size_t j = 0; j < t.size(); ++j) t[j] = tail.at(row, j);
      reference.encode(m.data(), t.data(), word.data());
      for (size_t x = 0; x < result.n; ++x)
        for (unsigned coordinate = 0; coordinate < deg; ++coordinate)
          result.cpu[(row * deg + coordinate) * result.n + x] = word[x].c[coordinate];
    }
  }
  encode_rows(code, message, tail, result.gpu.data());
  for (size_t i = 0; i < result.cpu.size(); ++i) {
    if (result.cpu[i] != result.gpu[i]) {
      std::ostringstream error;
      error << "encoding case " << count.encoded_cases << " (log_n=" << code.log_n
            << ", ell=" << code.ell << ", r=" << code.r << ", deg=" << deg
            << ") coordinate row " << i / result.n << ", position " << i % result.n
            << ": CPU=" << result.cpu[i].v << ", GPU=" << result.gpu[i].v;
      fail(error.str());
    }
  }
  ++count.encoded_cases;
  count.encoded_words += result.cpu.size();
  return result;
}

std::vector<F> reference_column(const std::vector<Words> &main,
                                const std::vector<Words> &mask, size_t x) {
  std::vector<F> column;
  for (const auto &part : main)
    for (size_t row = 0; row < part.rows; ++row)
      column.push_back(part.cpu[row * part.n + x]);
  for (const auto &part : mask)
    for (size_t row = 0; row < part.rows; ++row)
      column.push_back(part.cpu[row * part.n + x % part.n]);
  return column;
}

using Levels = std::vector<std::vector<Digest>>;

Levels check_parents(const TreeShape &shape, const std::vector<Digest> &cpu_leaves,
                     const std::vector<Digest> &gpu_leaves, Counts &count) {
  Levels cpu(shape.log_n + 1);
  cpu.back() = cpu_leaves;
  std::vector<Digest> children = gpu_leaves;
  const Tag tag = shape.vertex_tag();
  for (unsigned depth = shape.log_n; depth > 0; --depth) {
    auto &expected = cpu[depth - 1];
    expected.resize(cpu[depth].size() / 2);
    // Do not use Tree to construct the CPU reference: the Pascal build patches
    // its constructor to call the GPU parent builder.
    for (size_t i = 0; i < expected.size(); ++i)
      expected[i] = vertex(tag, cpu[depth][2 * i], cpu[depth][2 * i + 1]);
    std::vector<Digest> parents(expected.size());
    build_merkle_level(shape, children, parents);
    if (parents.size() != expected.size()) fail("wrong parent level size");
    for (size_t i = 0; i < expected.size(); ++i)
      if (expected[i] != parents[i])
        fail("parent mismatch at depth " + std::to_string(depth - 1) +
             ", index " + std::to_string(i));
    ++count.parent_levels;
    count.parents += parents.size();
    children = std::move(parents);
  }
  return cpu;
}

// Independently enumerate the siblings required by the selected paths, using
// sets rather than Tree::open()/tree_walk(), to compare every opening digest.
std::vector<Digest> reference_opening(const Levels &cpu, const PositionList &list) {
  std::vector<Digest> given;
  std::set<u64> positions(list.all().begin(), list.all().end());
  for (unsigned depth = list.log_n(); depth > 0; --depth) {
    std::set<u64> parents;
    for (u64 position : positions) {
      if (!positions.count(position ^ 1)) given.push_back(cpu[depth][position ^ 1]);
      parents.insert(position >> 1);
    }
    positions = std::move(parents);
  }
  return given;
}

void check_openings(const OracleTreeShape &shape, const std::vector<Words> &main,
                    const std::vector<Words> &mask, const std::vector<u8> &salts,
                    const std::vector<Digest> &gpu_leaves, const Levels &cpu,
                    Counts &count) {
  const size_t n = gpu_leaves.size();
  Tree actual(shape.tree(), gpu_leaves);
  if (actual.root() != cpu[0][0]) fail("Tree integration root mismatch");
  std::vector<std::vector<u64>> draws{{n - 1},
      {n - 1, 0, 1, 3, n / 2, n / 2 + 1, n - 2, 0}};
  std::vector<u64> many;
  for (size_t x = 0; x < n; x += n <= 64 ? 1 : 3) many.push_back(x);
  draws.push_back(std::move(many));
  for (const auto &draw : draws) {
    const auto positions = PositionList::from_draws(draw, shape.log_n);
    Opening opening;
    opening.main_width = shape.main_width();
    opening.mask_width = shape.mask_width();
    opening.given = actual.open(positions);
    if (opening.given != reference_opening(cpu, positions))
      fail("opening digest mismatch in leaf case " + std::to_string(count.leaf_cases));
    for (u64 x : positions.all()) {
      const auto column = reference_column(main, mask, x);
      opening.columns.insert(opening.columns.end(), column.begin(), column.end());
      opening.salts.insert(opening.salts.end(), salts.begin() + x * shape.salt_bytes,
                           salts.begin() + (x + 1) * shape.salt_bytes);
    }
    if (!check_opening(cpu[0][0], shape, positions, opening)) fail("CPU rejected GPU opening");
    ++count.openings;

    Opening altered = opening;
    altered.columns[0] += F::one();
    if (check_opening(cpu[0][0], shape, positions, altered)) fail("accepted altered opening symbol");
    ++count.rejected_alterations;
    altered = opening;
    altered.salts[0] ^= 1;
    if (check_opening(cpu[0][0], shape, positions, altered)) fail("accepted altered opening salt");
    ++count.rejected_alterations;
    if (!opening.given.empty()) {
      altered = opening;
      altered.given[0].w[0] ^= 1;
      if (check_opening(cpu[0][0], shape, positions, altered)) fail("accepted altered opening sibling");
      ++count.rejected_alterations;
    }
  }
}

void check_leaves(unsigned log_n, unsigned log_mask, const std::vector<Words> &main,
                  const std::vector<Words> &mask, size_t salt_bytes, bool stored,
                  std::mt19937_64 &random, Counts &count) {
  OracleTreeShape shape;
  shape.log_n = log_n;
  shape.log_n_zk = log_mask;
  shape.tree_number = static_cast<u32>(13 + count.leaf_cases * 17);
  shape.salt_bytes = salt_bytes;
  shape.stored = stored;
  shape.parameters = test_digest(random);
  shape.run = stored ? Digest{} : test_digest(random);
  std::vector<EncodedRows> main_views, mask_views;
  for (const auto &part : main) {
    shape.main_symbols.push_back(part.rows);
    main_views.push_back(part.view());
  }
  for (const auto &part : mask) {
    shape.mask_symbols.push_back(part.rows);
    mask_views.push_back(part.view());
  }
  if (!shape.valid()) fail("invalid test oracle shape");
  const size_t n = size_t(1) << log_n;
  std::vector<u8> salts(n * salt_bytes);
  for (auto &byte : salts) byte = static_cast<u8>(random());
  std::vector<Digest> cpu(n), gpu(n);
  const LeafHash leaf_hash(shape);
  for (size_t x = 0; x < n; ++x) {
    const auto column = reference_column(main, mask, x);
    cpu[x] = leaf_hash(x, column.data(), column.size(), salts.data() + x * salt_bytes);
  }
  hash_leaves(shape, main_views, mask_views, salts.data(), gpu.data());
  for (size_t x = 0; x < n; ++x)
    if (cpu[x] != gpu[x])
      fail("leaf mismatch in case " + std::to_string(count.leaf_cases) +
           ", position " + std::to_string(x) + ", width " + std::to_string(shape.width()) +
           ", salt_bytes " + std::to_string(salt_bytes));
  const auto cpu_levels = check_parents(shape.tree(), cpu, gpu, count);
  check_openings(shape, main, mask, salts, gpu, cpu_levels, count);
  ++count.leaf_cases;
  count.leaves += n;
}

} // namespace

void self_test_commitments() {
  if (!gpu_commitments_enabled()) fail("GPU commitments are disabled; a GPU test is required");
  std::mt19937_64 random(0x70617363616c3631ull);
  Counts count;

  // Degenerate dimension, full transform, incomplete coefficient blocks, and
  // changes of code length exercise transform edge cases and scratch reuse.
  const std::vector<Code> codes{{1, 1, 0}, {2, 2, 2}, {5, 7, 5},
                               {8, 19, 0}, {10, 123, 17}, {12, 257, 31}, {4, 1, 7}};
  for (const Code &code : codes)
    for (unsigned degree : {1u, 3u})
      (void)check_encoding(code, degree, code.log_n == 12 ? 19 : 3, random, count);

  // Main parts of both fields, a missing main part, shorter extension masks,
  // and an empty mask part. A seven-leaf chunk limit crosses both mask wraps
  // and the final partial chunk: PASCAL_HASH_CHUNK_LEAVES=7 commit-self-test.
  const unsigned log_n = 10, log_mask = 4;
  std::vector<Words> main{
      check_encoding(Code{log_n, 31, 13}, 1, 3, random, count),
      check_encoding(Code{log_n, 17, 0}, 3, 2, random, count), Words{}};
  std::vector<Words> mask{
      check_encoding(Code{log_mask, 5, 3}, 3, 2, random, count), Words{},
      check_encoding(Code{log_mask, 1, 7}, 3, 1, random, count)};
  for (size_t salt_bytes : {size_t(40), size_t(64)})
    for (bool stored : {false, true})
      check_leaves(log_n, log_mask, main, mask, salt_bytes, stored, random, count);

  // These widths bracket the salt padding boundaries for both salt sizes and
  // multiple BLAKE2b blocks; absent masks and mask-only trees also get coverage.
  for (size_t width : {size_t(1), size_t(6), size_t(7), size_t(9), size_t(10),
                       size_t(14), size_t(15), size_t(16), size_t(17), size_t(31), size_t(33)}) {
    const auto part = check_encoding(Code{5, 7, 3}, 1, width, random, count);
    for (size_t salt_bytes : {size_t(40), size_t(64)})
      check_leaves(5, 0, {part}, {Words{}}, salt_bytes, (width & 1) != 0, random, count);
  }
  const auto mask_only = check_encoding(Code{6, 11, 5}, 3, 3, random, count);
  for (size_t salt_bytes : {size_t(40), size_t(64)})
    for (bool stored : {false, true})
      check_leaves(6, 6, {Words{}}, {mask_only}, salt_bytes, stored, random, count);

  // Parent hashes support the separate binding-tree domain as well. Build the
  // reference explicitly so a domain omission cannot agree with itself.
  std::vector<Digest> binding_leaves(64);
  for (auto &leaf : binding_leaves) leaf = test_digest(random);
  (void)check_parents(TreeShape::plain(6, test_digest(random), true),
                      binding_leaves, binding_leaves, count);

  std::cout << "{\"test\":\"pascal_commitments\",\"verified\":true"
            << ",\"encoding_cases\":" << count.encoded_cases
            << ",\"encoded_words_checked\":" << count.encoded_words
            << ",\"leaf_cases\":" << count.leaf_cases
            << ",\"leaf_digests_checked\":" << count.leaves
            << ",\"parent_levels_checked\":" << count.parent_levels
            << ",\"parent_digests_checked\":" << count.parents
            << ",\"openings_checked\":" << count.openings
            << ",\"altered_openings_rejected\":" << count.rejected_alterations
            << "}\n";
}
} // namespace flash_pascal
