//! Small interactive sumchecks. A challenge is sampled after each round message.
use crate::vector::{DenseVector, Vector};
use ark_bn254::Fr;
use ark_ff::Field;
use ark_std::{One, UniformRand, Zero};
use rand::RngCore;
use rayon::prelude::*;
use crate::profiling::{scope, Side};

#[derive(Clone, Debug, PartialEq)]
pub struct Claim {
    pub point: Vec<Fr>,
    pub value: Fr,
}

pub fn point(n: usize, rng: &mut dyn RngCore) -> Vec<Fr> {
    (0..n).map(|_| Fr::rand(rng)).collect()
}

pub fn eq(a: &[Fr], b: &[Fr]) -> Fr {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&a, &b)| a * b + (Fr::one() - a) * (Fr::one() - b))
        .product()
}

pub fn evaluate(mut table: Vec<Fr>, point: &[Fr]) -> Fr {
    let _timing = crate::profiling::scope_current("multilinear_evaluation");
    assert_eq!(table.len(), 1 << point.len());
    for &r in point {
        fold(&mut table, r);
    }
    table[0]
}

fn fold(table: &mut Vec<Fr>, r: Fr) {
    let half = table.len() / 2;
    let (lo, hi) = table.split_at_mut(half);
    // Late rounds are too small to benefit from splitting across workers.
    lo.par_iter_mut()
        .with_min_len(1024)
        .zip(hi.par_iter())
        .for_each(|(a, b)| *a += (*b - *a) * r);
    table.truncate(half);
}

/// Evaluate the degree <= d polynomial specified at 0, ..., d.
pub fn interpolate(values: &[Fr], r: Fr) -> Fr {
    let n = values.len();
    let inv = inverse_factorials(n);
    let mut prefix = vec![Fr::one(); n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] * (r - Fr::from(i as u64));
    }
    let (mut result, mut suffix) = (Fr::zero(), Fr::one());
    for i in (0..n).rev() {
        let term = values[i] * prefix[i] * suffix * inv[i] * inv[n - 1 - i];
        result += if (n - 1 - i) % 2 == 0 { term } else { -term };
        suffix *= r - Fr::from(i as u64);
    }
    result
}

pub(crate) fn inverse_factorials(n: usize) -> Vec<Fr> {
    assert!(n > 0);
    let factorial: Fr = (1..n).map(|i| Fr::from(i as u64)).product();
    let mut inv = vec![Fr::one(); n];
    inv[n - 1] = factorial
        .inverse()
        .expect("degree exceeds field characteristic");
    for i in (1..n).rev() {
        inv[i - 1] = inv[i] * Fr::from(i as u64);
    }
    inv
}

/// Verifier state containing only the claimed sum and the protocol parameters.
/// A round challenge is sampled only after its message passes verification.
pub struct Verifier {
    degree: usize,
    rounds_remaining: usize,
    claim: Fr,
}

impl Verifier {
    pub fn new(rounds: usize, degree: usize, claim: Fr) -> Result<Self, String> {
        if degree == 0 || degree.checked_add(1).is_none() {
            return Err("sumcheck degree must be positive and fit in usize".into());
        }
        Ok(Self {
            degree,
            rounds_remaining: rounds,
            claim,
        })
    }

    pub fn receive_round(&mut self, message: &[Fr], rng: &mut dyn RngCore) -> Result<Fr, String> {
        let _timing = scope(Side::Verifier, "sumcheck_round");
        if self.rounds_remaining == 0 {
            return Err("sumcheck received too many rounds".into());
        }
        if message.len() != self.degree + 1 {
            return Err(format!(
                "sumcheck round message must contain {} evaluations for degree {}",
                self.degree + 1,
                self.degree,
            ));
        }
        if message[0] + message[1] != self.claim {
            return Err("sumcheck round mismatch".into());
        }
        let challenge = {
            let _timing = scope(Side::Verifier, "sumcheck_challenge");
            Fr::rand(rng)
        };
        self.claim = {
            let _timing = scope(Side::Verifier, "sumcheck_interpolation");
            interpolate(message, challenge)
        };
        self.rounds_remaining -= 1;
        Ok(challenge)
    }

    /// The running claim, which the honest prover uses to derive s(1).
    pub fn claim(&self) -> Fr {
        self.claim
    }

    pub fn finish(&self, value: Fr) -> Result<(), String> {
        let _timing = scope(Side::Verifier, "sumcheck_terminal");
        if self.rounds_remaining != 0 {
            return Err("sumcheck is missing round messages".into());
        }
        if value != self.claim {
            return Err("sumcheck terminal mismatch".into());
        }
        Ok(())
    }
}

/// Prove and verify sum_x expression(tables[0](x), ...) = claim together.
/// Returns the final point and table evaluations; the caller must bind those
/// evaluations to its inputs, e.g. with polynomial commitment openings.
pub fn prove_checked(
    tables: Vec<Vec<Fr>>,
    degree: usize,
    claim: Fr,
    expression: impl Fn(&[Fr]) -> Fr + Sync,
    rng: &mut dyn RngCore,
) -> Result<(Vec<Fr>, Vec<Fr>), String> {
    let len = tables.first().ok_or("sumcheck requires at least one table")?.len();
    if !len.is_power_of_two() { return Err("sumcheck table length must be a nonzero power of two".into()); }
    let mut verifier = Verifier::new(len.ilog2() as usize, degree, claim)?;
    let result = prove_rounds(tables, degree, claim, &expression,
        &mut |message, rng| verifier.receive_round(message, rng), rng)?;
    verifier.finish(expression(&result.1))?;
    Ok(result)
}

/// Prover field arithmetic shared by clear and committed-message transports.
pub(crate) fn prove_rounds(
    mut tables: Vec<Vec<Fr>>,
    degree: usize,
    mut claim: Fr,
    expression: impl Fn(&[Fr]) -> Fr + Sync,
    receive: &mut impl FnMut(&[Fr], &mut dyn RngCore) -> Result<Fr, String>,
    rng: &mut dyn RngCore,
) -> Result<(Vec<Fr>, Vec<Fr>), String> {
    let _timing = scope(Side::Prover, "sumcheck_rounds");
    let len = tables
        .first()
        .ok_or("sumcheck requires at least one table")?
        .len();
    if !len.is_power_of_two() {
        return Err("sumcheck table length must be a nonzero power of two".into());
    }
    if tables.iter().any(|table| table.len() != len) {
        return Err("sumcheck tables must have equal lengths".into());
    }
    let mut point = Vec::new();
    while tables[0].len() > 1 {
        let half = tables[0].len() / 2;
        // One pass per round: step each table from t to t+1 by adding its
        // difference, and skip s(1), which the running claim determines.
        let width = tables.len();
        let message_timing = scope(Side::Prover, "sumcheck_message");
        let mut message = (0..half)
            .into_par_iter()
            .with_min_len(1024)
            .fold(
                || (vec![Fr::zero(); 2 * width], vec![Fr::zero(); degree + 1]),
                |(mut scratch, mut sums), i| {
                    let (values, steps) = scratch.split_at_mut(width);
                    for ((value, step), table) in
                        values.iter_mut().zip(steps.iter_mut()).zip(&tables)
                    {
                        *value = table[i];
                        *step = table[i + half] - table[i];
                    }
                    sums[0] += expression(values);
                    for t in 1..=degree {
                        values.iter_mut().zip(&*steps).for_each(|(v, d)| *v += d);
                        if t > 1 {
                            sums[t] += expression(values);
                        }
                    }
                    (scratch, sums)
                },
            )
            .map(|(_, sums)| sums)
            .reduce(
                || vec![Fr::zero(); degree + 1],
                |mut a, b| {
                    a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                    a
                },
            );
        message[1] = claim - message[0];
        drop(message_timing);
        let r = receive(&message, rng)?;
        claim = interpolate(&message, r);
        {
            let _timing = scope(Side::Prover, "sumcheck_fold");
            for table in &mut tables {
                fold(table, r);
            }
        }
        point.push(r);
    }
    let values: Vec<_> = tables.iter().map(|t| t[0]).collect();
    Ok((point, values))
}

/// Booleanity over packed bits. Only the first message uses binary endpoints;
/// all later rounds fold the usual field-valued multilinear tables.
pub fn prove_binary_booleanity(
    a: &DenseVector,
    q: &[Fr],
    claim: Fr,
    positive: bool,
    rng: &mut dyn RngCore,
) -> Result<(Vec<Fr>, Vec<Fr>), String> {
    let mut verifier = Verifier::new(q.len(), 3, claim)?;
    let result = prove_binary_rounds(a, q, claim, positive,
        &mut |message, rng| verifier.receive_round(message, rng), rng)?;
    let value = result.1[1];
    let sign = if positive { -Fr::one() } else { Fr::one() };
    verifier.finish(sign * result.1[0] * value * (value - Fr::one()))?;
    Ok(result)
}

pub(crate) fn prove_binary_rounds(
    a: &DenseVector,
    q: &[Fr],
    _claim: Fr,
    positive: bool,
    receive: &mut impl FnMut(&[Fr], &mut dyn RngCore) -> Result<Fr, String>,
    rng: &mut dyn RngCore,
) -> Result<(Vec<Fr>, Vec<Fr>), String> {
    let _timing = scope(Side::Prover, "sumcheck_binary_rounds");
    if q.len() != a.num_vars() {
        return Err("Booleanity mask has the wrong dimension".into());
    }
    let sign = if positive { -Fr::one() } else { Fr::one() };
    if q.is_empty() {
        return Ok((vec![], vec![Fr::one(), Fr::from(a.bit(0))]));
    }
    let half = a.len() / 2;
    let message_timing = scope(Side::Prover, "sumcheck_message");
    let weights = bookeeping(&q[1..]);
    let differing: Fr = weights
        .par_iter()
        .enumerate()
        .filter(|(i, _)| a.bit(*i) != a.bit(*i + half))
        .map(|(_, &weight)| weight)
        .sum();
    // A(t)(A(t)-1) = (a0-a1)^2 t(t-1) for Boolean a0,a1.
    let message = [
        Fr::zero(),
        Fr::zero(),
        sign * (Fr::from(3) * q[0] - Fr::one()) * Fr::from(2) * differing,
        sign * (Fr::from(5) * q[0] - Fr::from(2)) * Fr::from(6) * differing,
    ];
    drop(message_timing);
    let first = receive(&message, rng)?;
    let prefix = eq(&q[..1], &[first]);
    let binary_table = scope(Side::Prover, "sumcheck_binary_table");
    let values = (0..half)
        .into_par_iter()
        .map(|i| match (a.bit(i), a.bit(i + half)) {
            (false, false) => Fr::zero(),
            (true, true) => Fr::one(),
            (false, true) => first,
            (true, false) => Fr::one() - first,
        })
        .collect();
    drop(binary_table);
    let expression = |v: &[Fr]| sign * prefix * v[0] * v[1] * (v[1] - Fr::one());
    let (tail, values) = prove_rounds(
        vec![weights, values],
        3,
        interpolate(&message, first),
        expression,
        receive,
        rng,
    )?;
    if values[0] != eq(&q[1..], &tail) {
        return Err("Booleanity equality factor has an invalid terminal evaluation".into());
    }
    let point = [vec![first], tail].concat();
    Ok((point, vec![prefix * values[0], values[1]]))
}

/// Multilinear equality weights in the same order used by `evaluate`.
pub fn bookeeping(r: &[Fr]) -> Vec<Fr> {
    let _timing = crate::profiling::scope_current("equality_basis");
    let mut weights = vec![Fr::one()];
    for (i, &ri) in r.iter().enumerate() {
        // Each pair needs one multiplication: even = weight - odd.
        let mut next = vec![Fr::zero(); 1 << (i + 1)];
        next.par_chunks_mut(2)
            .with_min_len(1024)
            .zip(weights.par_iter())
            .for_each(|(pair, &g)| {
                let odd = g * ri;
                pair[0] = g - odd;
                pair[1] = odd;
            });
        weights = next;
    }
    weights
}
