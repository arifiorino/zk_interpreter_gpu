// The first engine is the unmodified, pinned CPU reference. Its class is renamed
// so both implementations can be exercised in one process with identical inputs.
#define EngineCpu ReferenceEngineCpu
#include "../vendor/flashprove/blocks/engine/engine_cpu.h"
#undef EngineCpu
#include "engine/engine_cpu.h"
#include "../native/pascal_fold.h"
#include "../native/pascal_fold_device.h"
#include "../native/pascal_form_device.h"
#include "coins/coins.h"

#include <exception>
#include <iostream>
#include <thread>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

namespace flash_pascal {
namespace {
using namespace blk;

[[noreturn]] void fail(const std::string &what) {
  throw std::runtime_error("Pascal folding self-test: " + what);
}

F field(std::mt19937_64 &random, size_t index) {
  switch (index % 9) {
  case 0: return F::zero();
  case 1: return F::one();
  case 2: return F{P - 1};
  case 3: return F{P - 2};
  case 4: return F{0xffffffffull};
  case 5: return F{0x100000000ull};
  default: return from_u64(random());
  }
}

E extension(std::mt19937_64 &random, size_t index) {
  E value;
  for (unsigned d = 0; d < E_DEGREE; ++d) value.c[d] = field(random, index + d);
  return value;
}

std::string describe(const E &value) {
  std::ostringstream out;
  out << '[' << value.c[0].v << ',' << value.c[1].v << ',' << value.c[2].v << ']';
  return out.str();
}

void compare(const Table &cpu, const Table &gpu, const std::string &where) {
  if (cpu.deg != gpu.deg || cpu.rows != gpu.rows || cpu.len != gpu.len ||
      cpu.log_rows != gpu.log_rows || cpu.a.size() != gpu.a.size())
    fail(where + ": table shape differs");
  for (size_t i = 0; i < cpu.a.size(); ++i)
    if (cpu.a[i] != gpu.a[i])
      fail(where + ", field word " + std::to_string(i) + ": CPU=" +
           std::to_string(cpu.a[i].v) + ", GPU=" + std::to_string(gpu.a[i].v));
}

struct PartSpec { unsigned deg; size_t rows, first; };
struct Spec {
  unsigned k;
  size_t ell, tail;
  std::vector<PartSpec> parts;
  bool borrowed;
};

template <class Implementation> struct Fixture {
  // The borrower must be destroyed before its lender.
  Implementation lender, engine;
  std::vector<TableId> own_tables, lender_tables;
  std::vector<CommitId> own_trees, lender_trees, borrowed_trees;
  std::vector<FoldPart> parts;
  std::vector<Digest> roots;
  Code code{};

  Fixture(const Spec &spec, size_t number) {
    code = Code{std::max(1u, ceil_log2(spec.ell + spec.tail) + 1), spec.ell, spec.tail};
    if (!code_ok(code)) fail("invalid fixture code");
    // These keys are public test fixtures only. Equal draws let us compare tails
    // and roots without changing production randomness or its stream schedule.
    CoinKey key{};
    for (unsigned i = 0; i < 8; ++i) key.w[i] = 0x666f6c64u + 31 * i;
    StreamCoins coins(key, CoinContext{number, 1, 17, 0});
    std::mt19937_64 random(0x666f6c64696e6731ull + number);
    const size_t groups = spec.borrowed ? 2 : 1;
    if (spec.borrowed) {
      // Make the lender's table ids differ from the borrower's ids. Following a
      // borrowed tree must use its owner's ids, not accidentally index locally.
      lender_tables.push_back(lender.put(Table(1, 1, 1)));
      lender_tables.push_back(lender.put(Table(1, 1, 1)));
    }
    for (size_t group = 0; group < groups; ++group) {
      const bool borrowed = group == 1;
      Implementation &owner = borrowed ? lender : engine;
      auto &tables = borrowed ? lender_tables : own_tables;
      const size_t first = borrowed ? 1 : 0;
      const size_t last = spec.borrowed && !borrowed ? 1 : spec.parts.size();
      std::vector<OraclePart> oracle;
      OracleTreeShape shape;
      shape.log_n = code.log_n;
      shape.tree_number = static_cast<u32>(number * 2 + group);
      shape.parameters.w[0] = 0x12345678;
      shape.run.w[0] = 0x87654321;
      for (size_t i = first; i < last; ++i) {
        const auto &p = spec.parts[i];
        Table message(p.deg, p.rows, spec.ell);
        for (size_t j = 0; j < message.a.size(); ++j) message.a[j] = field(random, j + i);
        OraclePart part;
        part.main = owner.put(message);
        part.code = code;
        tables.push_back(part.main);
        oracle.push_back(part);
        shape.main_symbols.push_back(p.rows * p.deg);
        shape.mask_symbols.push_back(0);
      }
      Digest root;
      const CommitId original = owner.commit(oracle, shape, coins, root);
      roots.push_back(root);
      CommitId used = original;
      if (borrowed) {
        lender_trees.push_back(original);
        used = engine.borrow_tree(lender, original);
        borrowed_trees.push_back(used);
        if (engine.borrowed_tables(used).size() != oracle.size()) fail("borrowed part count");
      } else own_trees.push_back(original);
      for (size_t i = first; i < last; ++i)
        parts.push_back(FoldPart{used, static_cast<unsigned>(i - first), spec.parts[i].first});
    }
  }

  void release() {
    for (CommitId id : borrowed_trees) engine.close(id);
    for (CommitId id : own_trees) engine.close(id);
    for (CommitId id : lender_trees) lender.close(id);
    for (TableId id : own_tables) engine.drop(id);
    for (TableId id : lender_tables) lender.drop(id);
  }
};

Tensor ordinary_tensor(unsigned vars, std::mt19937_64 &random, unsigned kind) {
  Tensor tensor;
  tensor.scalar = extension(random, 8 + kind);
  for (unsigned bit = 0; bit < vars; ++bit) {
    if (kind == 1 && bit % 3 == 0)
      tensor.push(bit % 2 ? E::one() : E::zero(), bit % 2 ? E::zero() : E::one());
    else if (kind == 2)
      tensor.push(E::one(), E::from(field(random, bit + 2)));
    else {
      const E high = extension(random, bit + 3);
      tensor.push(E::one() - high, high);
    }
  }
  return tensor;
}

struct Coefficients { Form form; std::vector<TableId> tables; };

TableId put_vector(Engine &engine, const std::vector<E> &values,
                   Coefficients &out, unsigned degree = E_DEGREE, bool padded = false) {
  // Three real rows occupy a four-row logical block. Every fourth logical entry
  // is zero; physical storage and logical vector order are deliberately distinct.
  padded = padded && values.size() >= 4;
  Table table(degree, padded ? 3 : 1, padded ? (values.size() + 3) / 4 : values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    if (padded && i % 4 == 3) continue;
    table.set_entry(i, degree == 1 ? E::from(values[i].c[0]) : values[i]);
  }
  const TableId id = engine.put(table);
  out.tables.push_back(id);
  return id;
}

Coefficients coefficients(Engine &engine, unsigned vars, unsigned kind) {
  Coefficients out;
  auto &form = out.form;
  const size_t n = size_t(1) << vars;
  std::mt19937_64 random(0x636f656666696365ull + vars * 29 + kind);
  if (kind == 0) return out; // An empty form is the zero vector.
  if (kind == 1 || kind == 7) {
    for (unsigned t = 0; t < 3; ++t) form.add(ordinary_tensor(vars, random, t));
    form.add_entry(n - 1, extension(random, 7));
    form.add_entry(n - 1, extension(random, 8)); // Deliberate duplicate index.
  }
  if (kind == 2 || kind == 7) {
    std::vector<unsigned> dense;
    if (vars) dense.push_back(0);
    if (vars > 2) dense.push_back(vars - 1);
    auto values = std::make_shared<std::vector<E>>((size_t(1) << dense.size()) + 3);
    for (size_t i = 0; i < values->size(); ++i) (*values)[i] = extension(random, i);
    const TableId held[] = {put_vector(engine, *values, out, E_DEGREE, true),
                            put_vector(engine, *values, out, 1, true)};
    const u64 held_length = engine.get(held[0]).entries();
    for (unsigned variant = 0; variant < 4; ++variant) {
      Tensor tensor;
      tensor.scalar = extension(random, variant + 3);
      tensor.dense_vars = dense;
      for (unsigned bit = 0; bit < vars; ++bit) {
        if (std::find(dense.begin(), dense.end(), bit) != dense.end())
          tensor.push(E::one(), E::one());
        else if (bit % 2) tensor.push(E::zero(), E::one());
        else tensor.push(extension(random, bit), extension(random, bit + 2));
      }
      if (variant >= 2 || dense.empty()) tensor.set_held(held[variant == 3], 1, held_length);
      else tensor.set_values(values, 1); // Both tensors share a nonzero-offset slice.
      form.add(std::move(tensor));
    }
  }
  if (kind == 3 || kind == 7) {
    const unsigned choices = std::min(vars, 2u);
    Form nested;
    nested.add(ordinary_tensor(vars - choices, random, 1));
    nested.add_entry(0, extension(random, 5));
    nested.add_entry(0, extension(random, 6));
    nested.freeze(vars - choices);
    if (choices) nested.insert_choice(0, 1, 1);
    nested.scale(extension(random, 3));
    nested.freeze(vars - choices + (choices != 0));
    if (choices > 1) nested.insert_choice(vars - 1, 1, 0);
    form.add(nested, extension(random, 4));

    // A choice value with a bit outside its mask makes a frozen term zero at
    // every logical index. Form::fits accepts it; flattening must preserve zero.
    Form impossible;
    impossible.add_entry(0, E::one());
    impossible.freeze(vars);
    impossible.frozen[0].choice_value = 1;
    form.add(impossible, E::one());

    // The same impossible choice below another frozen layer, whose own choice
    // is valid, must remain zero when recursively materializing the coefficient.
    const unsigned inner_vars = vars ? vars - 1 : 0;
    Form nested_impossible;
    nested_impossible.add_entry(0, E::one());
    nested_impossible.freeze(inner_vars);
    nested_impossible.frozen[0].choice_value = 1;
    nested_impossible.freeze(inner_vars);
    if (vars) nested_impossible.insert_choice(0, 1, 1);
    form.add(nested_impossible, extension(random, 6));
  }
  if (kind == 4 || kind == 7) {
    u64 mask = vars ? 1 : 0;
    if (vars > 2) mask |= u64(1) << (vars - 1);
    const size_t length = size_t(1) << (vars - __builtin_popcountll(mask));
    std::vector<E> values(length);
    for (size_t i = 0; i < values.size(); ++i) values[i] = extension(random, i);
    form.engine_terms.push_back(EngineTerm{put_vector(engine, values, out, E_DEGREE, true),
        extension(random, 4), mask, mask});
    form.engine_terms.push_back(EngineTerm{put_vector(engine, values, out, 1, true),
        extension(random, 7), mask, 0});
  }
  if (kind == 5 || kind == 7) {
    const unsigned inner_vars = vars ? vars - 1 : 0;
    Form hinted;
    hinted.add(ordinary_tensor(inner_vars, random, 0));
    hinted.add_entry(0, extension(random, 7));
    hinted.add_entry(0, extension(random, 8));
    std::vector<E> values(size_t(1) << inner_vars, E::zero());
    hinted.add_to(values.data(), inner_vars);
    Held hint;
    hint.vector = put_vector(engine, values, out);
    hint.to = hinted.tensors.size();
    hint.entries_to = hinted.entries.size();
    hinted.held.push_back(hint);
    hinted.scale(extension(random, 3));
    if (vars) hinted.insert_choice(vars / 2, 1, 1);
    form.add(hinted, extension(random, 8));
    form.add(ordinary_tensor(vars, random, 2)); // Outside the hinted ranges.
  }
  if (kind == 6) {
    Tensor point;
    point.scalar = extension(random, 4);
    for (unsigned bit = 0; bit < vars; ++bit) point.push(E::zero(), E::one());
    form.add(point);
    point.scalar = E::zero();
    form.add(point);
    const E value = extension(random, 6);
    form.add_entry(0, value);
    form.add_entry(0, E::zero() - value);
  }
  if (!form.fits(vars)) fail("invalid coefficient fixture " + std::to_string(kind));
  return out;
}

struct Counts { size_t cases = 0, rounds = 0, final_words = 0, rejected_hints = 0, handoffs = 0; };

void check_hint_rejection(Counts &counts) {
  namespace forms = pascal_form_device;
  auto view = [](const Table &table) {
    return forms::DenseView{reinterpret_cast<const std::uint64_t *>(table.a.data()),
                            table.rows, table.len, table.log_rows, table.deg};
  };
  std::mt19937_64 random(0x68696e745f636865ull);
  Table source(E_DEGREE, 3, 8);
  for (size_t i = 0; i < source.a.size(); ++i) source.a[i] = field(random, i);
  constexpr unsigned vars = 5, row_bits = 2;
  auto fold = pascal_device::make_fold(row_bits, 8, 0);
  auto *output = fold->coefficients();
  forms::clear(output, vars); // Completes default-stream initialization.
  const forms::EngineTerm correct{pascal_device::E::from({1}), 0, 0, view(source)};
  forms::add_to(output, vars, row_bits, {}, {}, {correct});
  if (!forms::check_output(output, vars, row_bits, correct)) fail("exact hint control rejected");
  auto reject = [&](const forms::EngineTerm &wrong, const char *where) {
    // This exact predicate is enforced by prepare_folding's BLK_REQUIRE.
    // Calling it directly avoids forking after CUDA initialization.
    if (forms::check_output(output, vars, row_bits, wrong)) fail(std::string("accepted altered hint: ") + where);
    ++counts.rejected_hints;
  };
  Table altered = source;
  altered.a[1] += F::one();
  auto wrong = correct;
  wrong.table = view(altered);
  reject(wrong, "one extension coordinate");
  wrong = correct;
  wrong.scale = pascal_device::E::zero();
  reject(wrong, "scale");
  Table unpadded(E_DEGREE, 4, 8);
  for (size_t i = 0; i < source.entries(); ++i) unpadded.set_entry(i, source.entry(i));
  wrong = correct;
  wrong.table = view(unpadded);
  if (!forms::check_output(output, vars, row_bits, wrong)) fail("padded hint control rejected");
  unpadded.set(3, 0, E::one());
  reject(wrong, "omitted padded row");
  wrong = correct;
  wrong.choice_value = 1; // With no choice bits, this represents zero everywhere.
  reject(wrong, "impossible choice value");
  Table short_table(E_DEGREE, 3, 4);
  wrong = correct;
  wrong.table = view(short_table);
  bool rejected = false;
  try { (void)forms::check_output(output, vars, row_bits, wrong); }
  catch (const std::runtime_error &) { rejected = true; }
  if (!rejected) fail("accepted a hint table shorter than the named vector");
  ++counts.rejected_hints;
  // CPU hints may refer to a longer table; only its required logical prefix is
  // compared, including implicit padding.
  Table longer(E_DEGREE, 3, 16);
  for (size_t i = 0; i < source.entries(); ++i)
    if (i % 4 != 3) longer.set_entry(i, source.entry(i));
  wrong = correct;
  wrong.table = view(longer);
  if (!forms::check_output(output, vars, row_bits, wrong)) fail("longer-table hint control rejected");
}

void check_pair(Fixture<ReferenceEngineCpu> &cpu, Fixture<EngineCpu> &gpu,
                const Spec &spec, size_t fixture, unsigned first_kind, Counts &counts) {
  struct Active {
    Coefficients cpu_c, gpu_c;
    FoldId cpu_id, gpu_id;
    unsigned kind;
    std::string where;
  };
  std::vector<Active> active;
  const unsigned vars = spec.k + ceil_log2(spec.ell);
  // Two live folds are deliberately interleaved: scratch reuse must not overwrite
  // another fold's state, even when the engine and the committed rows are shared.
  for (unsigned kind = first_kind; kind < first_kind + 2; ++kind) {
    Active a;
    a.kind = kind;
    a.where = "fixture " + std::to_string(fixture) + ", form " + std::to_string(kind);
    a.cpu_c = coefficients(cpu.engine, vars, kind);
    a.gpu_c = coefficients(gpu.engine, vars, kind);
    a.cpu_id = cpu.engine.fold_begin(cpu.parts, spec.k, a.cpu_c.form);
    a.gpu_id = gpu.engine.fold_begin(gpu.parts, spec.k, a.gpu_c.form);
    active.push_back(std::move(a));
  }
  std::mt19937_64 random(0x67616d6d617331ull + fixture * 17 + first_kind);
  for (unsigned round = 0; round < spec.k; ++round) {
    for (auto &a : active) {
      E expected[3], actual[3], repeated[3];
      cpu.engine.fold_round(a.cpu_id, expected);
      gpu.engine.fold_round(a.gpu_id, actual);
      gpu.engine.fold_round(a.gpu_id, repeated);
      for (unsigned d = 0; d < 3; ++d) {
        if (expected[d] != actual[d])
          fail(a.where + ", round " + std::to_string(round) + ", coefficient " +
               std::to_string(d) + ": CPU=" + describe(expected[d]) + ", GPU=" + describe(actual[d]));
        if (actual[d] != repeated[d]) fail(a.where + ": repeated round changed state");
      }
      E gamma = extension(random, round + a.kind + 5);
      if (round % 4 == 1) gamma = E::zero();
      if (round % 4 == 2) gamma = E::one();
      cpu.engine.fold_bind(a.cpu_id, gamma);
      gpu.engine.fold_bind(a.gpu_id, gamma);
      ++counts.rounds;
    }
    if (round == 0 && spec.k > 1) {
      // Handoff after bind also exercises pending work when phase timing is off.
      cpu.engine.let_go();
      gpu.engine.let_go();
      std::exception_ptr failure;
      std::thread worker([&] {
        cpu.engine.take_over();
        gpu.engine.take_over();
        try {
          for (auto &a : active) {
            E expected[3], actual[3];
            cpu.engine.fold_round(a.cpu_id, expected);
            gpu.engine.fold_round(a.gpu_id, actual);
            for (unsigned d = 0; d < 3; ++d)
              if (expected[d] != actual[d]) fail(a.where + ": round differs after thread handoff");
          }
        } catch (...) { failure = std::current_exception(); }
        cpu.engine.let_go();
        gpu.engine.let_go();
      });
      worker.join();
      cpu.engine.take_over();
      gpu.engine.take_over();
      if (failure) std::rethrow_exception(failure);
      ++counts.handoffs;
    }
  }
  for (auto &a : active) {
    Table cpu_tail, gpu_tail;
    TableId cpu_c = NO_ID, gpu_c = NO_ID;
    const bool with_c = a.kind % 2 != 0;
    const TableId cpu_m = cpu.engine.fold_end(a.cpu_id, cpu_tail, with_c ? &cpu_c : nullptr);
    const TableId gpu_m = gpu.engine.fold_end(a.gpu_id, gpu_tail, with_c ? &gpu_c : nullptr);
    compare(cpu.engine.get(cpu_m), gpu.engine.get(gpu_m), a.where + ", folded message");
    compare(cpu_tail, gpu_tail, a.where + ", folded tail");
    if (with_c) {
      compare(cpu.engine.get(cpu_c), gpu.engine.get(gpu_c), a.where + ", folded coefficients");
      cpu.engine.drop(cpu_c);
      gpu.engine.drop(gpu_c);
    }
    cpu.engine.drop(cpu_m);
    gpu.engine.drop(gpu_m);
    for (TableId id : a.cpu_c.tables) cpu.engine.drop(id);
    for (TableId id : a.gpu_c.tables) gpu.engine.drop(id);
    ++counts.cases;
    counts.final_words += E_DEGREE * (spec.ell * (with_c ? 2 : 1) + spec.tail);
  }
}
} // namespace

void self_test_folding() {
  if (!gpu_folds_enabled()) fail("GPU folding is disabled; a GPU test is required");
  const std::vector<Spec> specs{
      {0, 1, 0, {{1, 1, 0}}, false},
      {1, 8, 3, {{1, 1, 0}}, false},
      {1, 16, 0, {{3, 2, 0}}, false},
      {3, 8, 5, {{1, 3, 0}, {3, 2, 4}}, true},
      {4, 32, 17, {{3, 5, 0}, {1, 3, 8}, {3, 1, 14}}, true},
      {5, 64, 7, {{1, 7, 0}, {3, 9, 16}}, false},
      {7, 16, 0, {{1, 31, 0}, {3, 17, 64}, {3, 1, 127}}, true},
      {6, 1024, 31, {{1, 31, 0}, {3, 17, 32}}, true}};
  Counts counts;
  check_hint_rejection(counts);
  for (size_t number = 0; number < specs.size(); ++number) {
    const auto &spec = specs[number];
    Fixture<ReferenceEngineCpu> cpu(spec, number);
    Fixture<EngineCpu> gpu(spec, number);
    if (cpu.roots != gpu.roots) fail("fixture " + std::to_string(number) + ": commitment roots differ");
    for (size_t part = 0; part < cpu.parts.size(); ++part)
      compare(cpu.engine.tail(cpu.parts[part].commit, cpu.parts[part].part),
              gpu.engine.tail(gpu.parts[part].commit, gpu.parts[part].part),
              "fixture " + std::to_string(number) + ", original tail " + std::to_string(part));
    for (unsigned kind = 0; kind < 8; kind += 2) check_pair(cpu, gpu, spec, number, kind, counts);
    gpu.release();
    cpu.release();
  }
  std::cout << "{\"fold_self_test\":true,\"cases_checked\":" << counts.cases
            << ",\"rounds_checked\":" << counts.rounds
            << ",\"final_field_words_checked\":" << counts.final_words
            << ",\"altered_hints_rejected\":" << counts.rejected_hints
            << ",\"thread_handoffs_checked\":" << counts.handoffs << "}\n";
}
} // namespace flash_pascal
