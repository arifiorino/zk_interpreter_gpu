#include "pascal_fold.h"
#include "pascal_fold_device.h"
#include "pascal_form_device.h"
#include "pascal.h"
#include "phase_timing.h"
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace flash_pascal {
namespace {
namespace device = pascal_form_device;
using namespace blk;
static_assert(sizeof(E) == sizeof(pascal_device::E) && offsetof(E, c) == 0 && std::is_trivially_copyable_v<E>);
static_assert(sizeof(F) == sizeof(std::uint64_t) && offsetof(F, v) == 0 && std::is_trivially_copyable_v<F>);

pascal_device::E encode(const E &x) { return {{{x.c[0].v}, {x.c[1].v}, {x.c[2].v}}}; }
E decode(const pascal_device::E &x) { return {{F{x.c[0].value}, F{x.c[1].value}, F{x.c[2].value}}}; }
device::DenseView view(const Table &t) {
  return {reinterpret_cast<const std::uint64_t *>(t.a.data()), t.rows, t.len, t.log_rows, t.deg};
}
// Expand only the structured metadata. Unlike Form::thaw(), preserve the CPU
// writer's zero value for a frozen part with an impossible choice assignment.
Form flattened(const Form &form, unsigned vars, bool inside_frozen = false) {
  BLK_REQUIRE(form.fits(vars), "Pascal fold: the coefficient form does not fit");
  if (inside_frozen) {
    form.require_written("Pascal fold: an engine term cannot be frozen");
    BLK_REQUIRE(!form.has_held_factor(), "Pascal fold: an engine-held factor cannot be frozen");
  }
  Form result = form;
  result.frozen.clear();
  for (const FrozenPart &part : form.frozen) {
    BLK_REQUIRE(part.form, "Pascal fold: a frozen part has no form");
    Form inner = flattened(*part.form, part.vars, true);
    if (part.choice_value & ~part.choice_mask) continue;
    for (unsigned bit = 0; bit < vars; ++bit)
      if ((part.choice_mask >> bit) & 1)
        inner.insert_choice(bit, 1, (part.choice_value >> bit) & 1);
    for (Tensor &tensor : inner.tensors) {
      tensor.scalar = tensor.scalar * part.scale;
      result.tensors.push_back(std::move(tensor));
    }
    for (const auto &entry : inner.entries)
      result.entries.emplace_back(entry.first, entry.second * part.scale);
  }
  return result;
}
struct PackedForm {
  Form source; // Own the shared dense factors for the duration of the GPU calls.
  std::vector<device::Tensor> tensors;
  std::vector<device::Entry> entries;
  std::vector<device::EngineTerm> terms;
};
PackedForm pack(const Form &form, unsigned vars, const TableLookup &table) {
  PackedForm result;
  BLK_REQUIRE(form.fits(vars), "Pascal fold: the coefficient form does not fit");
  result.source = flattened(form, vars);
  for (const Tensor &v : result.source.tensors) {
    device::Tensor t;
    t.scalar = encode(v.scalar);
    t.choice_mask = v.pick_mask();
    t.choice_value = v.pick_value();
    for (unsigned i = 0; i < vars; ++i)
      if (!v.picks(i)) { t.pairs.push_back(encode(v.lo(i))); t.pairs.push_back(encode(v.hi(i))); }
    t.has_dense = v.has_dense();
    if (t.has_dense) {
      t.dense_vars = v.dense_vars;
      t.first = v.first;
      if (v.is_held()) {
        const Table &held = table(v.held);
        BLK_REQUIRE(held.entries() == v.held_length, "Pascal fold: dense factor has the wrong table length");
        t.dense = view(held);
      } else {
        BLK_REQUIRE(v.values, "Pascal fold: dense factor has no values");
        t.dense = {reinterpret_cast<const std::uint64_t *>(v.values->data()), 1, v.values->size(), 0, E_DEGREE};
      }
    }
    result.tensors.push_back(std::move(t));
  }
  for (const auto &entry : result.source.entries) result.entries.push_back({entry.first, encode(entry.second)});
  for (const EngineTerm &term : result.source.engine_terms) {
    const Table &held = table(term.vector);
    BLK_REQUIRE(held.entries() == (u64(1) << (vars - __builtin_popcountll(term.choice_mask))),
                "Pascal fold: engine term table has the wrong length");
    result.terms.push_back({encode(term.scale), term.choice_mask, term.choice_value, view(held)});
  }
  return result;
}
class Folding final : public GpuFolding {
public:
  Folding(unsigned row_bits, size_t ell, size_t r) : ell_(ell), r_(r), device_(pascal_device::make_fold(row_bits, ell, r)) {}
  pascal_device::Fold &device() { return *device_; }
  void round(E q[3]) override {
    const auto values = device_->round();
    for (unsigned i = 0; i < 3; ++i) q[i] = decode(values[i]);
  }
  void bind(const E &challenge) override {
    device_->bind(encode(challenge));
    if (flash_timing::enabled()) sync();
  }
  void finish(Table &message, Table &tail, Table *coefficients) override {
    message = Table(E_DEGREE, 1, ell_);
    tail = Table(E_DEGREE, 1, r_);
    if (coefficients) *coefficients = Table(E_DEGREE, 1, ell_);
    device_->finish(reinterpret_cast<pascal_device::E *>(message.a.data()),
                     reinterpret_cast<pascal_device::E *>(tail.a.data()),
                     coefficients ? reinterpret_cast<pascal_device::E *>(coefficients->a.data()) : nullptr);
  }
private:
  size_t ell_, r_;
  std::unique_ptr<pascal_device::Fold> device_;
};
}

bool gpu_folds_enabled() {
  static const bool enabled = [] {
    const char *setting = std::getenv("FLASH_PASCAL_CPU_FOLDS");
    return !setting || std::strcmp(setting, "1") != 0;
  }();
  return enabled;
}

std::unique_ptr<GpuFolding> prepare_folding(const std::vector<FoldInput> &parts,
    unsigned row_bits, size_t ell, size_t r, const Form &coefficients,
    const TableLookup &table) {
  BLK_REQUIRE(ell && (ell & (ell - 1)) == 0 && row_bits < 63 &&
              ceil_log2(ell) + row_bits < 63, "Pascal fold: invalid dimensions");
  const unsigned vars = row_bits + ceil_log2(ell);
  auto folding = std::make_unique<Folding>(row_bits, ell, r);
  for (const FoldInput &part : parts) {
    BLK_REQUIRE(part.message && part.tail && part.message->len == ell && part.tail->len == r &&
                part.message->rows == part.tail->rows && part.message->deg == part.tail->deg,
                "Pascal fold: inconsistent message/tail tables");
    folding->device().add_part(part.first_row, part.message->deg, part.message->rows,
        reinterpret_cast<const std::uint64_t *>(part.message->a.data()),
        reinterpret_cast<const std::uint64_t *>(part.tail->a.data()));
  }
  // Fold storage initialization and table lifting run on the default stream;
  // form materialization uses its own nonblocking stream. Complete the handoff
  // before that stream reads or updates the coefficient allocation.
  sync();
  auto *output = folding->device().coefficients();
  // Hints remain checked against their named terms, just as on the reference
  // engine. Reuse the coefficient buffer so validation needs no second dense
  // coefficient vector on a six-gigabyte card.
  for (const Held &hint : coefficients.held) {
    BLK_REQUIRE(hint.from <= hint.to && hint.to <= coefficients.tensors.size() &&
                hint.entries_from <= hint.entries_to && hint.entries_to <= coefficients.entries.size(),
                "Pascal fold: a hint names missing terms");
    Form named;
    named.tensors.assign(coefficients.tensors.begin() + hint.from, coefficients.tensors.begin() + hint.to);
    named.entries.assign(coefficients.entries.begin() + hint.entries_from, coefficients.entries.begin() + hint.entries_to);
    const auto packed = pack(named, vars, table);
    device::add_to(output, vars, row_bits, packed.tensors, packed.entries, packed.terms);
    device::EngineTerm expected{encode(hint.scale), hint.choice_mask, hint.choice_value, view(table(hint.vector))};
    BLK_REQUIRE(device::check_output(output, vars, row_bits, expected), "Pascal fold: a hint differs from its named terms");
    device::clear(output, vars);
  }
  const auto packed = pack(coefficients, vars, table);
  device::add_to(output, vars, row_bits, packed.tensors, packed.entries, packed.terms);
  return folding;
}
}
