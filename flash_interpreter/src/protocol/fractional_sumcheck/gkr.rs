//! General rational-sum GKR: uncommitted fraction trees reduce a checked
//! root identity to numerator and denominator evaluations at their leaves.
//! Trees of equal depth form one batch that shares every challenge, so their
//! leaf claims land on one point. Each round is verified before sampling its
//! next challenge; the interpreter authenticates terminal vector evaluations
//! through later reductions/openings.
use crate::sumcheck::{Claim, bookeeping};
use crate::zk::{Linear, Secret, Session};
use ark_bn254::Fr;
use ark_ff::Field;
use ark_std::{One, UniformRand, Zero};
use rand::RngCore;
use rayon::prelude::*;
use crate::profiling::{scope, Side};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Fraction {
    pub(crate) p: Fr,
    pub(crate) q: Fr,
}

impl Fraction {
    fn add(self, other: Self) -> Self {
        Self {
            p: self.p * other.q + other.p * self.q,
            q: self.q * other.q,
        }
    }
}

pub(crate) struct Tree {
    layers: Vec<Vec<Fraction>>,
}

impl Tree {
    pub(crate) fn new(leaves: Vec<Fraction>) -> Self {
        let _timing = scope(Side::Prover, "fractional_tree");
        assert!(leaves.len().is_power_of_two());
        let mut layers = vec![leaves];
        // Keep small layers local; split large layers into useful batches of work.
        while layers.last().unwrap().len() > 1 {
            layers.push(
                layers
                    .last()
                    .unwrap()
                    .par_chunks_exact(2)
                    .with_min_len(1024)
                    .map(|pair| pair[0].add(pair[1]))
                    .collect(),
            );
        }
        Self { layers }
    }

    fn root(&self) -> Fraction {
        self.layers.last().unwrap()[0]
    }

    fn depth(&self) -> usize {
        self.layers.len() - 1
    }

    pub(crate) fn prove_checked(
        &self,
        rng: &mut impl RngCore,
    ) -> Result<(TreeProof, Claim, Claim), String> {
        let (proof, mut claims) = prove_batch(&[self], rng)?;
        let (p, q) = claims.pop().unwrap();
        Ok((proof, p, q))
    }
}

/// Prove trees of one depth together. Each layer combines the trees' gate
/// claims with powers of a fresh eta, runs one sumcheck, then receives every
/// tree's four child evaluations before sampling the next point coordinate.
pub(crate) fn prove_batch(
    trees: &[&Tree],
    rng: &mut impl RngCore,
) -> Result<(TreeProof, Vec<(Claim, Claim)>), String> {
    let _timing = scope(Side::Prover, "fractional_rounds");
    let depth = trees[0].depth();
    assert!(trees.iter().all(|tree| tree.depth() == depth));
    let roots: Vec<_> = trees.iter().map(|tree| tree.root()).collect();
    let (mut values, mut point) = (roots.clone(), Vec::new());
    let mut layers = Vec::new();
    for level in (0..depth).rev() {
        let (gamma, etas) = layer_challenges(trees.len(), rng);
        // Four linear tables per tree; A*B+C*D is the batched gate expression.
        // The first round reads them straight from the child layer, so only
        // the half-size folded tables are ever stored.
        let child_gate = |t: usize, i: usize| {
            let c = &trees[t].layers[level];
            let (a, b) = (c[2 * i], c[2 * i + 1]);
            [a.p + gamma * a.q, b.q, b.p, a.q]
        };
        let mut gates: Vec<Vec<[Fr; 4]>> = if point.is_empty() {
            (0..trees.len()).map(|t| vec![child_gate(t, 0)]).collect()
        } else {
            Vec::new()
        };
        let mut claim = combine(&etas, values.iter().map(|v| v.p + gamma * v.q));
        let mut prefix = Fr::one();
        let mut next_point = Vec::new();
        let mut messages = Vec::new();
        for (round, &rho) in point.iter().enumerate() {
            let first = round == 0;
            let half = if first {
                trees[0].layers[level].len() / 4
            } else {
                gates[0].len() / 2
            };
            let gate_at = |t: usize, i: usize| if first { child_gate(t, i) } else { gates[t][i] };
            let weights = bookeeping(&point[round + 1..]);
            let tree_sums = |t: usize, at: fn([Fr; 4], [Fr; 4]) -> [Fr; 2]| {
                (0..half)
                    .into_par_iter()
                    .with_min_len(1024)
                    .map(|i| {
                        let [lo, two] = at(gate_at(t, i), gate_at(t, i + half));
                        [weights[i] * lo, weights[i] * two]
                    })
                    .reduce(|| [Fr::zero(); 2], |a, b| [a[0] + b[0], a[1] + b[1]])
            };
            let message_timing = scope(Side::Prover, "fractional_message");
            let sums = (0..trees.len()).fold([Fr::zero(); 2], |acc, t| {
                let [lo, two] = tree_sums(t, |lo, hi| {
                    [
                        gate(lo),
                        gate(std::array::from_fn(|j| hi[j] + hi[j] - lo[j])),
                    ]
                });
                [acc[0] + etas[t] * lo, acc[1] + etas[t] * two]
            });
            let e0 = prefix * (Fr::one() - rho);
            let e1 = prefix * rho;
            let h1 = match e1.inverse() {
                Some(inv) => (claim - e0 * sums[0]) * inv,
                None => combine(
                    &etas,
                    (0..trees.len()).map(|t| tree_sums(t, |_, hi| [gate(hi), Fr::zero()])[0]),
                ),
            };
            // g(t) = prefix * eq(rho,t) * h(t), degree 3; h has degree 2.
            let message = [sums[0], h1, sums[1]];
            messages.push(message);
            drop(message_timing);
            let (next_claim, next_prefix, r) = receive_round(claim, prefix, rho, message, rng)?;
            claim = next_claim;
            prefix = next_prefix;
            let fold_timing = scope(Side::Prover, "fractional_fold");
            let fold =
                |lo: [Fr; 4], hi: [Fr; 4]| std::array::from_fn(|j| lo[j] + (hi[j] - lo[j]) * r);
            if first {
                gates = (0..trees.len())
                    .map(|t| {
                        (0..half)
                            .into_par_iter()
                            .with_min_len(1024)
                            .map(|i| fold(child_gate(t, i), child_gate(t, i + half)))
                            .collect()
                    })
                    .collect();
            } else {
                for g in &mut gates {
                    let (lo, hi) = g.split_at_mut(half);
                    lo.par_iter_mut()
                        .with_min_len(1024)
                        .zip(hi.par_iter())
                        .for_each(|(a, b)| *a = fold(*a, *b));
                    g.truncate(half);
                }
            }
            drop(fold_timing);
            next_point.push(r);
        }
        let children: Vec<_> = gates
            .iter()
            .map(|g| {
                let [a, b, c, d] = g[0];
                [
                    Fraction {
                        p: a - gamma * d,
                        q: d,
                    },
                    Fraction { p: c, q: b },
                ]
            })
            .collect();
        check_children(claim, prefix, &children, gamma, &etas)?;
        let r = verifier_challenge(rng); // After all child evaluations.
        values = {
            let _timing = scope(Side::Verifier, "fractional_claim_update");
            children.iter().map(|&c| blend(c, r)).collect()
        };
        next_point.push(r);
        point = next_point;
        layers.push(LayerProof { messages, children });
    }
    Ok((TreeProof { roots, layers }, claims(&point, &values)))
}

/// Interactive fractional sumcheck: fix all roots, check their rational sum is
/// zero, then verify every GKR message before sampling its next challenge. The
/// caller must authenticate both terminal leaf claims for each tree.
pub(crate) fn prove_fractional_checked(
    tables: Vec<(Vec<Fr>, Vec<Fr>)>,
    rng: &mut impl RngCore,
) -> Result<Vec<(Claim, Claim)>, String> {
    let leaves = tables
        .into_iter()
        .map(|(p, q)| {
            if p.len() != q.len() {
                return Err("fraction tables must have equal power-of-two lengths".into());
            }
            Ok(p.into_iter()
                .zip(q)
                .map(|(p, q)| Fraction { p, q })
                .collect())
        })
        .collect::<Result<Vec<_>, String>>()?;
    prove_fractional_leaves_checked(leaves, rng)
}

/// Build fraction trees directly from leaves, without separate numerator and
/// denominator vectors. This keeps compact witnesses compact during preparation.
pub(crate) fn prove_fractional_leaves_checked(
    leaves: Vec<Vec<Fraction>>,
    rng: &mut impl RngCore,
) -> Result<Vec<(Claim, Claim)>, String> {
    if leaves.iter().any(|leaves| !leaves.len().is_power_of_two()) {
        return Err("fraction leaves must have power-of-two lengths".into());
    }
    let trees: Vec<_> = leaves.into_iter().map(Tree::new).collect();
    if trees.is_empty() {
        return Err("fractional sumcheck requires at least one fraction tree".into());
    }
    {
        let _timing = scope(Side::Verifier, "fractional_roots_check");
        let total = trees.iter().fold(
            Fraction { p: Fr::zero(), q: Fr::one() },
            |total, tree| total.add(tree.root()),
        );
        if total.q.is_zero() {
            return Err("fractional sumcheck encountered a zero denominator".into());
        }
        if !total.p.is_zero() {
            return Err("fractional sumcheck roots do not sum to zero".into());
        }
    }
    // Batch equal depths in order of first appearance.
    let mut depths = Vec::new();
    for tree in &trees {
        if !depths.contains(&tree.depth()) {
            depths.push(tree.depth());
        }
    }
    let mut claims = vec![None; trees.len()];
    for depth in depths {
        let members: Vec<_> = (0..trees.len())
            .filter(|&i| trees[i].depth() == depth)
            .collect();
        let batch: Vec<_> = members.iter().map(|&i| &trees[i]).collect();
        let (_, batch_claims) = prove_batch(&batch, rng)?;
        for (i, claim) in members.into_iter().zip(batch_claims) {
            claims[i] = Some(claim);
        }
    }
    Ok(claims.into_iter().map(Option::unwrap).collect())
}

#[derive(Clone)]
struct HiddenFraction {
    p: Secret,
    q: Secret,
}

impl HiddenFraction {
    fn commit(value: Fraction, zk: &mut Session) -> Self {
        Self { p: zk.commit(value.p), q: zk.commit(value.q) }
    }

    fn blend(children: &[Self; 2], r: Fr) -> Self {
        let linear = |a: &Secret, b: &Secret| Secret::linear(
            &[(Fr::one() - r, a.clone()), (r, b.clone())], Fr::zero(),
        );
        Self { p: linear(&children[0].p, &children[1].p), q: linear(&children[0].q, &children[1].q) }
    }
}

/// Hide roots, children and leaves; round claims use direct sparse matrix rows.
/// The only field elements the verifier learns are its own challenges.
pub(crate) fn prove_fractional_leaves_hidden(
    leaves: Vec<Vec<Fraction>>,
    rng: &mut impl RngCore,
    zk: &mut Session,
) -> Result<Vec<((Claim, Secret), (Claim, Secret))>, String> {
    let _timing = scope(Side::Prover, "fractional_rounds");
    if leaves.is_empty() || leaves.iter().any(|values| !values.len().is_power_of_two()) {
        return Err("fractional sumcheck requires nonempty power-of-two trees".into());
    }
    let trees: Vec<_> = leaves.into_iter().map(Tree::new).collect();
    let roots: Vec<_> = trees.iter().map(|tree| HiddenFraction::commit(tree.root(), zk)).collect();
    let mut fractions = Vec::new();
    for root in &roots {
        let inverse = root.q.value.inverse()
            .ok_or("fractional sumcheck encountered a zero denominator")?;
        let inverse = zk.commit(inverse);
        let unit = zk.mul(&root.q, &inverse)?;
        zk.equal(&unit, &Secret::public(Fr::one()))?;
        fractions.push((Fr::one(), zk.mul(&root.p, &inverse)?));
    }
    zk.equal(&Secret::linear(&fractions, Fr::zero()), &Secret::public(Fr::zero()))?;
    let mut depths = Vec::new();
    for tree in &trees {
        if !depths.contains(&tree.depth()) { depths.push(tree.depth()); }
    }
    let mut terminal = vec![None; trees.len()];
    for depth in depths {
        let members: Vec<_> = (0..trees.len()).filter(|&i| trees[i].depth() == depth).collect();
        let batch: Vec<_> = members.iter().map(|&i| &trees[i]).collect();
        let values = members.iter().map(|&i| roots[i].clone()).collect();
        for (i, claims) in members.into_iter().zip(prove_batch_hidden(&batch, values, rng, zk)?) {
            terminal[i] = Some(claims);
        }
    }
    Ok(terminal.into_iter().map(Option::unwrap).collect())
}

fn prove_batch_hidden(
    trees: &[&Tree],
    mut values: Vec<HiddenFraction>,
    rng: &mut impl RngCore,
    zk: &mut Session,
) -> Result<Vec<((Claim, Secret), (Claim, Secret))>, String> {
    let mut point = Vec::new();
    for level in (0..trees[0].depth()).rev() {
        let (gamma, etas) = layer_challenges(trees.len(), rng);
        let child_gate = |t: usize, i: usize| {
            let c = &trees[t].layers[level];
            let (a, b) = (c[2 * i], c[2 * i + 1]);
            [a.p + gamma * a.q, b.q, b.p, a.q]
        };
        let mut gates: Vec<Vec<[Fr; 4]>> = if point.is_empty() {
            (0..trees.len()).map(|t| vec![child_gate(t, 0)]).collect()
        } else { Vec::new() };
        let mut claim: Linear = Secret::linear(&values.iter().zip(&etas).flat_map(|(v, eta)| [
            (*eta, v.p.clone()), (*eta * gamma, v.q.clone()),
        ]).collect::<Vec<_>>(), Fr::zero()).into();
        let mut prefix = Fr::one();
        let mut next_point = Vec::new();
        for (round, &rho) in point.iter().enumerate() {
            let first = round == 0;
            let half = if first { trees[0].layers[level].len() / 4 } else { gates[0].len() / 2 };
            let gate_at = |t: usize, i: usize| if first { child_gate(t, i) } else { gates[t][i] };
            let weights = bookeeping(&point[round + 1..]);
            let tree_sums = |t: usize, at: fn([Fr; 4], [Fr; 4]) -> [Fr; 2]| {
                (0..half).into_par_iter().with_min_len(1024).map(|i| {
                    let [lo, two] = at(gate_at(t, i), gate_at(t, i + half));
                    [weights[i] * lo, weights[i] * two]
                }).reduce(|| [Fr::zero(); 2], |a, b| [a[0] + b[0], a[1] + b[1]])
            };
            let message_timing = scope(Side::Prover, "fractional_message");
            let sums = (0..trees.len()).fold([Fr::zero(); 2], |acc, t| {
                let [lo, two] = tree_sums(t, |lo, hi| [
                    gate(lo), gate(std::array::from_fn(|j| hi[j] + hi[j] - lo[j])),
                ]);
                [acc[0] + etas[t] * lo, acc[1] + etas[t] * two]
            });
            let e0 = prefix * (Fr::one() - rho);
            let e1 = prefix * rho;
            let h1 = match e1.inverse() {
                Some(inv) => (claim.value - e0 * sums[0]) * inv,
                None => combine(&etas, (0..trees.len()).map(|t| tree_sums(t, |_, hi| [gate(hi), Fr::zero()])[0])),
            };
            drop(message_timing);
            let message = zk.block(&[sums[0], h1, sums[1]]);
            let endpoints = zk.dot(&message, &[e0, e1, Fr::zero()]);
            zk.equal_linear(&endpoints, &claim)?;
            let r = verifier_challenge(rng);
            prefix *= eq_bit(rho, r);
            let half_inv = Fr::from(2).inverse().unwrap();
            let lagrange = [
                (r - Fr::one()) * (r - Fr::from(2)) * half_inv,
                r * (Fr::from(2) - r),
                r * (r - Fr::one()) * half_inv,
            ];
            claim = zk.dot(&message, &lagrange.map(|weight| prefix * weight));
            let fold_timing = scope(Side::Prover, "fractional_fold");
            let fold = |lo: [Fr; 4], hi: [Fr; 4]| std::array::from_fn(|j| lo[j] + (hi[j] - lo[j]) * r);
            if first {
                gates = (0..trees.len()).map(|t| {
                    (0..half).into_par_iter().with_min_len(1024)
                        .map(|i| fold(child_gate(t, i), child_gate(t, i + half))).collect()
                }).collect();
            } else {
                for g in &mut gates {
                    let (lo, hi) = g.split_at_mut(half);
                    lo.par_iter_mut().with_min_len(1024).zip(hi.par_iter())
                        .for_each(|(a, b)| *a = fold(*a, *b));
                    g.truncate(half);
                }
            }
            drop(fold_timing);
            next_point.push(r);
        }
        let children: Vec<_> = gates.iter().map(|g| {
            let [a, b, c, d] = g[0];
            [HiddenFraction::commit(Fraction { p: a - gamma * d, q: d }, zk),
                HiddenFraction::commit(Fraction { p: c, q: b }, zk)]
        }).collect();
        let mut terminal = Vec::new();
        for ([a, b], eta) in children.iter().zip(&etas) {
            terminal.push((prefix * eta, zk.mul(&a.p, &b.q)?));
            terminal.push((prefix * eta, zk.mul(&b.p, &a.q)?));
            terminal.push((prefix * eta * gamma, zk.mul(&a.q, &b.q)?));
        }
        zk.equal_linear(&claim, &Secret::linear(&terminal, Fr::zero()).into())?;
        let r = verifier_challenge(rng);
        values = {
            let _timing = scope(Side::Verifier, "fractional_claim_update");
            children.iter().map(|c| HiddenFraction::blend(c, r)).collect()
        };
        next_point.push(r);
        point = next_point;
    }
    Ok(values.into_iter().map(|v| {
        let claim = |secret: Secret| (Claim { point: point.clone(), value: secret.value }, secret);
        (claim(v.p), claim(v.q))
    }).collect())
}

/// Shape-correct fake messages, with the same hidden verifier relations and
/// challenges as the real reduction. No fraction trees or witness folds exist.
pub(crate) fn synthetic_hidden(
    depths: &[usize], rng: &mut impl RngCore, zk: &mut Session,
) -> Result<Vec<((Claim, Secret), (Claim, Secret))>, String> {
    let roots: Vec<_> = depths.iter().map(|_| HiddenFraction::commit(
        Fraction { p: Fr::rand(&mut *rng), q: Fr::one() }, zk)).collect();
    let mut fractions = Vec::new();
    for root in &roots {
        let inverse = zk.commit(Fr::one());
        let unit = zk.mul(&root.q, &inverse)?;
        zk.equal(&unit, &Secret::public(Fr::one()))?;
        fractions.push((Fr::one(), zk.mul(&root.p, &inverse)?));
    }
    zk.equal(&Secret::linear(&fractions, Fr::zero()), &Secret::public(Fr::zero()))?;
    let mut unique = Vec::new();
    for depth in depths { if !unique.contains(depth) { unique.push(*depth); } }
    let mut terminal = vec![None; depths.len()];
    for depth in unique {
        let members: Vec<_> = (0..depths.len()).filter(|&i| depths[i] == depth).collect();
        let mut values: Vec<_> = members.iter().map(|&i| roots[i].clone()).collect();
        let mut point: Vec<Fr> = Vec::new();
        for _level in (0..depth).rev() {
            let (gamma, etas) = layer_challenges(values.len(), rng);
            let mut claim: Linear = Secret::linear(&values.iter().zip(&etas).flat_map(|(v, eta)| [
                (*eta, v.p.clone()), (*eta * gamma, v.q.clone()),
            ]).collect::<Vec<_>>(), Fr::zero()).into();
            let mut prefix = Fr::one();
            let mut next_point = Vec::new();
            for &rho in &point {
                let message = zk.block(&[Fr::rand(&mut *rng), Fr::rand(&mut *rng), Fr::rand(&mut *rng)]);
                let endpoints = zk.dot(&message, &[prefix * (Fr::one() - rho), prefix * rho, Fr::zero()]);
                zk.equal_linear(&endpoints, &claim)?;
                let r = verifier_challenge(rng);
                prefix *= eq_bit(rho, r);
                let half_inv = Fr::from(2).inverse().unwrap();
                let lagrange = [(r - Fr::one()) * (r - Fr::from(2)) * half_inv,
                    r * (Fr::from(2) - r), r * (r - Fr::one()) * half_inv];
                claim = zk.dot(&message, &lagrange.map(|weight| prefix * weight));
                next_point.push(r);
            }
            let children: Vec<_> = values.iter().map(|_| std::array::from_fn::<_, 2, _>(|_| {
                HiddenFraction::commit(Fraction { p: Fr::rand(&mut *rng), q: Fr::rand(&mut *rng) }, zk)
            })).collect();
            let mut terms = Vec::new();
            for ([a, b], eta) in children.iter().zip(&etas) {
                terms.push((prefix * eta, zk.mul(&a.p, &b.q)?));
                terms.push((prefix * eta, zk.mul(&b.p, &a.q)?));
                terms.push((prefix * eta * gamma, zk.mul(&a.q, &b.q)?));
            }
            zk.equal_linear(&claim, &Secret::linear(&terms, Fr::zero()).into())?;
            let r = verifier_challenge(rng);
            values = children.iter().map(|c| HiddenFraction::blend(c, r)).collect();
            next_point.push(r);
            point = next_point;
        }
        for (index, value) in members.into_iter().zip(values) {
            let claim = |secret: Secret| (Claim { point: point.clone(), value: secret.value }, secret);
            terminal[index] = Some((claim(value.p), claim(value.q)));
        }
    }
    Ok(terminal.into_iter().map(Option::unwrap).collect())
}

fn layer_challenges(trees: usize, rng: &mut impl RngCore) -> (Fr, Vec<Fr>) {
    let _timing = scope(Side::Verifier, "fractional_challenge");
    let gamma = Fr::rand(&mut *rng);
    let eta = Fr::rand(&mut *rng);
    let etas = std::iter::successors(Some(Fr::one()), |power| Some(*power * eta))
        .take(trees)
        .collect();
    (gamma, etas)
}

fn verifier_challenge(rng: &mut impl RngCore) -> Fr {
    let _timing = scope(Side::Verifier, "fractional_challenge");
    Fr::rand(rng)
}

fn combine(etas: &[Fr], values: impl Iterator<Item = Fr>) -> Fr {
    etas.iter()
        .zip(values)
        .map(|(eta, value)| *eta * value)
        .sum()
}

fn claims(point: &[Fr], values: &[Fraction]) -> Vec<(Claim, Claim)> {
    values
        .iter()
        .map(|value| {
            let claim = |value| Claim {
                point: point.to_vec(),
                value,
            };
            (claim(value.p), claim(value.q))
        })
        .collect()
}

// These verifier checks read only the current claim and prover messages.
fn receive_round(
    claim: Fr,
    prefix: Fr,
    rho: Fr,
    message: [Fr; 3],
    rng: &mut impl RngCore,
) -> Result<(Fr, Fr, Fr), String> {
    let _timing = scope(Side::Verifier, "fractional_round");
    if prefix * ((Fr::one() - rho) * message[0] + rho * message[1]) != claim {
        return Err("fractional sumcheck round claim mismatch".into());
    }
    let r = Fr::rand(rng);
    let prefix = prefix * eq_bit(rho, r);
    Ok((prefix * quadratic(message, r), prefix, r))
}

fn check_children(
    claim: Fr,
    prefix: Fr,
    children: &[[Fraction; 2]],
    gamma: Fr,
    etas: &[Fr],
) -> Result<(), String> {
    let _timing = scope(Side::Verifier, "fractional_terminal");
    let gates = children
        .iter()
        .map(|[a, b]| a.p * b.q + b.p * a.q + gamma * a.q * b.q);
    if claim != prefix * combine(etas, gates) {
        return Err("fractional sumcheck terminal claim mismatch".into());
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub(crate) struct LayerProof {
    pub(crate) messages: Vec<[Fr; 3]>,
    pub(crate) children: Vec<[Fraction; 2]>,
}
#[derive(Clone, Debug)]
pub(crate) struct TreeProof {
    pub(crate) roots: Vec<Fraction>,
    pub(crate) layers: Vec<LayerProof>,
}

/// Standalone verifier for one batch of depth-n trees.
pub(crate) fn verify_tree(
    proof: &TreeProof,
    n: usize,
    rng: &mut impl RngCore,
) -> Option<Vec<(Claim, Claim)>> {
    let _timing = scope(Side::Verifier, "fractional_tree");
    if proof.layers.len() != n || proof.roots.is_empty() {
        return None;
    }
    let (mut values, mut point) = (proof.roots.clone(), Vec::new());
    for (k, layer) in proof.layers.iter().enumerate() {
        if layer.messages.len() != k || layer.children.len() != values.len() {
            return None;
        }
        let (gamma, etas) = layer_challenges(values.len(), rng);
        let mut claim = combine(&etas, values.iter().map(|v| v.p + gamma * v.q));
        let mut prefix = Fr::one();
        let mut next_point = Vec::new();
        for (&rho, &message) in point.iter().zip(&layer.messages) {
            let (next_claim, next_prefix, r) =
                receive_round(claim, prefix, rho, message, rng).ok()?;
            claim = next_claim;
            prefix = next_prefix;
            next_point.push(r);
        }
        check_children(claim, prefix, &layer.children, gamma, &etas).ok()?;
        let r = Fr::rand(&mut *rng);
        values = layer.children.iter().map(|&c| blend(c, r)).collect();
        next_point.push(r);
        point = next_point;
    }
    Some(claims(&point, &values))
}

fn gate([a, b, c, d]: [Fr; 4]) -> Fr {
    a * b + c * d
}
fn eq_bit(a: Fr, b: Fr) -> Fr {
    (Fr::one() - a) * (Fr::one() - b) + a * b
}
fn blend([a, b]: [Fraction; 2], r: Fr) -> Fraction {
    Fraction {
        p: a.p + (b.p - a.p) * r,
        q: a.q + (b.q - a.q) * r,
    }
}
fn quadratic([h0, h1, h2]: [Fr; 3], r: Fr) -> Fr {
    let second = (h2 - h1 - h1 + h0) * Fr::from(2).inverse().unwrap();
    h0 + r * (h1 - h0 + (r - Fr::one()) * second)
}
