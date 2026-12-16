#pragma once
#include <array>
#include "product.h"
#include "poseidon_circuit.h"

namespace flash_poseidon {
using namespace blk;

struct Shape : ToyShape {
  unsigned log_batch = 0;
  std::array<E, 4> digest{};
};
struct Run {
  Shape shape;
  Planned plan;
  std::vector<IoppStage> stages;
  explicit Run(const Setting &set) { shape.set = set; }
};
struct Inputs {
  std::array<Public<E>, 4> digest;
  Public<Digest> configuration;
  Public<Codes> codes;
  Public<OracleNotice> oracle;
  Public<std::vector<IoppStage>> stages;
  Public<IoppChoice> choice;
};
// A distinct transcript domain from the multiplication example.
inline constexpr u64 LABEL = 0x504f5345ULL;
inline Inputs bind(Binder &binder, const Shape &shape, const std::vector<IoppStage> &stages) {
  Inputs in;
  in.configuration = binder.configuration(configuration_digest({shape.text}));
  in.codes = binder.parameter("codes", shape.codes);
  in.oracle = binder.parameter("Poseidon multiplication gates", OracleNotice{shape.oracle(), 0});
  in.stages = binder.parameter("the stages of the proximity test", stages);
  in.choice = binder.parameter("the choices of the proximity test", toy_choice());
  for (unsigned j = 0; j < 4; ++j) in.digest[j] = binder.statement(("Poseidon first digest word " + std::to_string(j)).c_str(), shape.digest[j]);
  return in;
}

// Gate weights have only 512 entries; the hash-instance factors stay as a
// tensor, so neither prover nor verifier expands the wiring coefficients over
// the batch. Variables are row bits, hash-instance bits, then gate bits.
inline Tensor gate_tensor(const Statement &st, OracleId o, unsigned row,
                          const std::vector<E> &point, std::vector<E> coefficients) {
  const unsigned log_batch = unsigned(point.size()) - GATE_BITS;
  Tensor tensor = Tensor::eq(point.data(), log_batch);
  tensor.push_dense(GATE_BITS);
  tensor.set_values(std::make_shared<const std::vector<E>>(std::move(coefficients)), 0);
  tensor.insert_choice(0, st.row_bits(o, Part::MAIN), row);
  return tensor;
}
inline Row wiring_row(const Statement &st, OracleId o, const std::vector<E> &point, bool right) {
  const unsigned log_batch = unsigned(point.size()) - GATE_BITS;
  const Tensor gate_weights = Tensor::eq(point.data() + log_batch, GATE_BITS);
  std::vector<E> inputs(GATES), outputs(GATES);
  E constant = E::zero();
  const auto &forms = right ? circuit().right : circuit().left;
  for (unsigned gate = 0; gate < ACTIVE_GATES; ++gate) {
    const E weight = gate_weights.at(gate);
    inputs[gate] = weight;
    constant = constant + weight * forms[gate].constant;
    for (unsigned prior = 0; prior < GATES; ++prior)
      if (forms[gate].terms[prior] != F::zero()) outputs[prior] = outputs[prior] - weight * forms[gate].terms[prior];
  }
  Row row;
  row.name = right ? "Poseidon right input wiring" : "Poseidon left input wiring";
  row.add(o, Part::MAIN, gate_tensor(st, o, right ? 1 : 0, point, std::move(inputs)));
  row.add(o, Part::MAIN, gate_tensor(st, o, 2, point, std::move(outputs)));
  row.target = constant;
  return row;
}
inline void rows(Statement &st, GroupId g, OracleId o, PscOutput<E> &&out,
                 const std::vector<E> &left, const std::vector<E> &right,
                 const std::array<E, 4> &digest) {
  const unsigned log_batch = unsigned(out.point.size()) - GATE_BITS;
  for (unsigned j = 0; j < 4; ++j) {
    std::vector<E> point(out.point.size(), E::zero());
    for (unsigned bit = 0; bit < GATE_BITS; ++bit) point[log_batch + bit] = E::from(F{((OUTPUT_GATE + j) >> bit) & 1u});
    Row row;
    row.name = "Poseidon first digest word " + std::to_string(j);
    row.add(o, Part::MAIN, toy_row_at(st, o, 2, point, E::one()));
    row.target = digest[j];
    st.add_row(g, std::move(row));
  }
  st.add_row(g, wiring_row(st, o, left, false));
  st.add_row(g, wiring_row(st, o, right, true));
  Row u;
  u.name = "hiding polynomial and gate products";
  for (MaskTerm<E> &m : out.row_masks) u.add_mask(std::move(m));
  for (const KeptTerm<E> &t : out.row_maps) u.add(o, Part::MAIN, toy_row_at(st, o, 2 + t.map, out.point, t.coeff));
  u.target = out.row_target;
  st.add_row(g, std::move(u));
  for (size_t j = 0; j < out.ends.size(); ++j) {
    Row e;
    e.name = j == 0 ? "left gate inputs at the point" : "right gate inputs at the point";
    e.add(o, Part::MAIN, toy_row_at(st, o, j, out.ends[j].point, E::one()));
    for (MaskTerm<E> &m : out.ends[j].masks) e.add_mask(std::move(m));
    e.target = out.ends[j].value;
    st.add_row(g, std::move(e));
  }
}
inline u64 rows_batched(const Setting &set) { return 9 + set.samples; }
inline void plan_preamble(Plan &plan, const Shape &shape, const std::vector<IoppStage> &stages, const TestedIn &tested) {
  const auto sent = toy_first_message(OracleNotice{shape.oracle(), 0}, stages);
  plan_send(plan, "Poseidon gates", {SampleSize{Send::cube(shape.codes, shape.oracle()).bits, tested}}, unsigned(tree_sizes(shape.codes, sent).size()));
  plan_zero(plan, "Poseidon gate products", shape.vars());
  plan_zero(plan, "Poseidon left wiring", shape.vars());
  plan_zero(plan, "Poseidon right wiring", shape.vars());
  plan_psc(plan, "Poseidon gate products", psc_size(toy_claim(std::vector<E>(shape.vars())), toy_summand()));
}
template <class Channel> inline std::vector<E> draw_point(Channel &ch, unsigned vars) {
  std::vector<E> point(vars);
  auto draw = ch.close_algebraic(R_ZERO);
  for (E &z : point) z = draw.draw();
  return point;
}
template <class Channel> inline std::array<E, 4> public_digest(Channel &ch, const Inputs &in) {
  std::array<E, 4> digest;
  for (unsigned j = 0; j < 4; ++j) digest[j] = ch.get(in.digest[j]);
  return digest;
}
inline GroupId prove_preamble(ProverContext &pr, const Inputs &in, const Table &abc, FoldMask &mask) {
  const OracleNotice &notice = pr.ch.get(in.oracle);
  const auto &stages = pr.ch.get(in.stages);
  OracleDraft draft;
  draft.shape = notice.shape; draft.leaf_class = notice.leaf_class;
  draft.main = pr.engine.put(abc);
  draft.mask = Send::fresh_mask(pr.st.codes(), draft.shape, pr.coins);
  std::vector<OracleDraft> drafts;
  drafts.push_back(std::move(draft));
  if (!stages.empty()) {
    const FoldShape fold = iopp_fold_shape(stages[0], GroupLayout());
    mask = fold_mask_make(fold, pr);
    drafts.push_back(fold_mask_draft(pr.st.codes(), fold, mask));
  }
  const auto sent = send_prove(pr, std::move(drafts));
  const OracleId o = sent[0];
  if (!stages.empty()) mask.sent_as(sent[1]);
  const unsigned vars = pr.st.codes().base[notice.shape.code].log_ell();
  auto zeta = draw_point(pr.ch, vars), left = draw_point(pr.ch, vars), right = draw_point(pr.ch, vars);
  auto summand = toy_summand();
  auto claim = toy_claim(zeta);
#ifdef FLASH_PASCAL
  auto inner = flash_pascal::inner(abc, zeta);
#else
  std::vector<std::vector<E>> maps(3, std::vector<E>(abc.len));
  for (unsigned row = 0; row < 3; ++row)
    for (size_t j = 0; j < abc.len; ++j) maps[row][j] = abc.at(row, j);
  auto inner = std::make_unique<SumcheckCpu<E>>(summand, claim.vars, std::move(maps));
#endif
  auto fresh = pr.st.masks(o).take(psc_masks(claim, summand));
  auto out = psc_prove<E>(pr.ch, std::move(claim), summand, *inner, std::move(fresh),
                          [&pr](u32 oracle, u32 index) { return pr.behind[oracle].mask.entry(index); });
  const GroupId g = pr.st.new_group("Poseidon gates", 0);
  pr.st.join(g, o);
  rows(pr.st, g, o, std::move(out), left, right, public_digest(pr.ch, in));
  return g;
}
inline bool verify_preamble(VerifierContext &vf, const Inputs &in, GroupId &g, FoldMask &mask) {
  const OracleNotice &notice = vf.ch.get(in.oracle);
  std::vector<OracleId> ids;
  if (!send_verify(vf, toy_first_message(notice, vf.ch.get(in.stages)), ids)) return false;
  const OracleId o = ids[0];
  if (ids.size() > 1) mask.sent_as(ids[1]);
  const unsigned vars = vf.st.codes().base[notice.shape.code].log_ell();
  auto zeta = draw_point(vf.ch, vars), left = draw_point(vf.ch, vars), right = draw_point(vf.ch, vars);
  auto summand = toy_summand();
  auto claim = toy_claim(zeta);
  auto fresh = vf.st.masks(o).take(psc_masks(claim, summand));
  PscOutput<E> out;
  if (!psc_verify<E>(vf.ch, std::move(claim), summand, std::move(fresh), out)) return false;
  g = vf.st.new_group("Poseidon gates", 0);
  vf.st.join(g, o);
  rows(vf.st, g, o, std::move(out), left, right, public_digest(vf.ch, in));
  return true;
}

inline Run size(const Setting &set, unsigned log_len, unsigned log_n, unsigned mask_log_n,
                       const std::vector<StageChoice> &further, const char *run_words = "product") {
  Run run(set);
  run.shape.log_batch = log_len - GATE_BITS;
  run.shape.text = toy_text(run_words, set, {{"log-length", log_len}, {"log-n", log_n}, {"mask-log-n", mask_log_n}}, further);
  run.shape.text += "poseidon-profile goldilocks-width12-x7-full8-partial22-input8-output4\n";
  run.shape.text += "poseidon-constants plonky2-5d9da5a65bbcba2c66eb29c035090eb2e9ccb05f\n";
  run.shape.text += "poseidon-state X0,X1,X2,X3,X4,X5,X6,X7,0,0,0,0\n";
  Plan plan(set);
  GroupSize g;
  g.name = "a, b, c";
  g.k = 2, g.h = 0; // three rows in a table of four; one mask row
  g.main.name = "rows", g.main.log_n = log_n, g.main.ell = u64(1) << log_len;
  const u64 masks = 1 + 2 * u64(log_len) + 2 + 2; // what PSC takes: the hiding polynomial's coefficients and two inner masks
  g.mask.name = "mask row", g.mask.log_n = mask_log_n, g.mask.over_E = true;
  g.mask.ell = pow2_at_least(std::max<u64>(masks + set.samples, 2 * g.k + 1 - g.h));
  // The random tails must hide as many positions as are drawn, and that number depends on the
  // rate, so on the tails: t rises from 0 until it settles.
  u64 t = 0;
  for (int turn = 0; turn < 16; turn++) {
    g.main.r = g.mask.r = tail_for(set, t);
    GroupLoad load;
    load.cube_bits = stage_cube_bits(g);
    load.batched_rows = rows_batched(set);
    g = size_group(set, plan.scope(), g, load);
    if (analysis(set, g).bad()) {  // size_group has found no m
      plan.refuse("no slack holds the first stage's rounds at the target");
      return run.plan = plan.finish(), run;
    }
    const u64 more = plan_positions(plan, analysis(set, g).at.agree, Bound(Real::two_to(-(long)set.target - 30)));
    if (more <= t) break;
    t = more;
  }
  const std::vector<Stage> stages = solve_stages(plan, g, t, further);
  if (plan.refused()) return run.plan = plan.finish(), run;
  run.stages = iopp_stages(stages, run.shape.codes);
  if (const char *fault = iopp_sized_fault(run.shape.codes, run.stages, stages)) return plan.refuse(fault), run.plan = plan.finish(), run; // required before `plan_iopp` (see blocks/iop/iopp.h)
  plan_chain_start(plan, "Poseidon Goldilocks width twelve", true);
  plan_preamble(plan, run.shape, run.stages, {g});
  plan_iopp(plan, g.name, stages, tree_sizes(run.shape.codes, toy_first_message(OracleNotice{run.shape.oracle(), 0}, run.stages)),
            rows_batched(set), 0, true);
  return run.plan = plan.finish(), run;
}
inline void prove(const Run &run, const Table &trace, Engine &engine, Coins &coins, Writer &proof) {
  Binder binder(LABEL, run.plan);
  const Inputs in = bind(binder, run.shape, run.stages);
  ProverRounds ch(binder, random_digest(coins), proof, [&engine](const ChainPrefix &p, unsigned bits) { return engine.search_nonce(p, bits); });
  ProverContext pr(in.codes, ch, engine, coins);
  FoldMask mask;
  const GroupId g = prove_preamble(pr, in, trace, mask);
  iopp_prove(pr, g, in.stages, in.choice, std::move(mask));
  ch.finish();
  pr.st.require_all_tested();
}
inline Inputs bind_run(Binder &binder, const Run &run) { return bind(binder, run.shape, run.stages); }
inline bool decide(VerifierRounds &ch, const Inputs &in, Notes *notes) {
  VerifierContext vf(in.codes, ch);
  vf.notes = notes;
  GroupId g = 0;
  FoldMask mask;
  if (!verify_preamble(vf, in, g, mask) || !iopp_verify(vf, g, in.stages, in.choice, std::move(mask))) return false;
  vf.st.require_all_tested();
  return true;
}
inline bool verify(const Run &run, const u8 *proof, size_t bytes, const char **why = nullptr) {
  return run_verifier(LABEL, run.plan, run, bind_run, decide, proof, bytes, why, nullptr);
}
} // namespace flash_poseidon
