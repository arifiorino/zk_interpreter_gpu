"""Generate an isolated copy of the example with a public first product.

Retain the native parameter solver, message schedule, masking, commitment,
Fiat-Shamir chain, proximity proof, opening paths and CPU verification.
"""
from pathlib import Path
import sys

text = Path("FlashProve/blocks/toy/product.h").read_text()


def replace(old, new):
    global text
    if text.count(old) != 1:
        raise ValueError(f"Unexpected source revision at {old}")
    text = text.replace(old, new)


# Bind C[0] as part of the first query and add its evaluation to the list
# of linear claims on the very same committed oracle. Both sides do this.
replace("struct ToyShape {", "struct ToyShape {\n  E first = E::from(F{32});")
replace("struct ToyPublic {", "struct ToyPublic {\n  Public<E> first;")
replace('in.choice = binder.parameter("the choices of the proximity test", toy_choice());',
        '''in.choice = binder.parameter("the choices of the proximity test", toy_choice());
  in.first = binder.statement("first product", shape.first);''')
replace("return 3 + set.samples;", "return 4 + set.samples;")
replace("PscOutput<E> &&out) {\n  Row u;", """PscOutput<E> &&out, const E &first) {
  Row published;
  published.name = "first product";
  std::vector<E> zero(out.point.size(), E::zero());
  published.add(o, Part::MAIN, toy_row_at(st, o, 2, zero, E::one()));
  published.target = first;
  st.add_row(g, std::move(published));
  Row u;""")
for context in ("pr", "vf"):
    replace(f"toy_rows({context}.st, g, o, std::move(out));",
            f"toy_rows({context}.st, g, o, std::move(out), {context}.ch.get(in.first));")

# Transfer the witness once, as in EngineGpu::put. The oracle and sumcheck
# use the same device buffer, kept alive until all openings finish.
replace("const Table &abc, FoldMask &mask) {",
        "const Table &abc, FoldMask &mask, const F *device_abc, bool reference) {")
replace("draft.main = pr.engine.put(abc);",
        "draft.main = flash_bench::adopt(pr.engine, device_abc, abc.len);")
replace("const Table &abc, Engine &engine, Coins &coins, Writer &proof) {",
        "const Table &abc, Engine &engine, Coins &coins, Writer &proof, bool reference = false) {")
replace("const GroupId g = toy_prove_preamble(pr, in, abc, mask);",
        """const auto device_abc = flash_bench::copy_input(abc);
  const GroupId g = toy_prove_preamble(pr, in, abc, mask, device_abc.get(), reference);""")
replace("""  std::vector<std::vector<E>> maps(3, std::vector<E>(abc.len));
  for (size_t row = 0; row < 3; row++)
    for (size_t i = 0; i < abc.len; i++) maps[row][i] = abc.at(row, i);
  SumcheckCpu<E> inner(summand, claim.vars, std::move(maps));""",
        """  std::unique_ptr<SumcheckProver<E>> inner;
  if (reference) {
    std::vector<std::vector<E>> maps(3, std::vector<E>(abc.len));
    for (size_t row = 0; row < 3; row++)
      for (size_t i = 0; i < abc.len; i++) maps[row][i] = abc.at(row, i);
    inner = std::make_unique<SumcheckCpu<E>>(summand, claim.vars, std::move(maps));
  } else {
    inner = flash_bench::inner(device_abc, abc.len, zeta);
  }""")
replace("summand, inner, std::move(fresh)", "summand, *inner, std::move(fresh)")

# Use separate names to allow an unmodified native reference in the same binary.
text = text.replace("toy_", "bench_").replace("Toy", "Bench").replace("TOY_LABEL", "BENCH_LABEL")
Path(sys.argv[1]).write_text(text)
