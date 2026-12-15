//! Hyrax commit-and-prove messages. Secret openings stay on the prover side;
//! the verification helpers below consume only commitments and masked responses.
use crate::hyrax::Key;
use ark_bn254::{Fr, G1Affine, G1Projective};
use ark_ec::{CurveGroup, VariableBaseMSM, scalar_mul::BatchMulPreprocessing};
use ark_ff::{BigInteger, PrimeField, Zero};
use ark_serialize::CanonicalSerialize;
use ark_std::UniformRand;
use rand::{SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use std::sync::LazyLock;
use std::time::Instant;
use crate::profiling::{scope, Side};

static SCALAR_BASES: LazyLock<(G1Affine, G1Affine)> = LazyLock::new(|| {
    let key = Key::new(0, 1);
    (key.key.com_key[0], key.key.h)
});

pub(crate) fn scalar_commitment(value: Fr, blind: Fr) -> G1Projective {
    SCALAR_BASES.0 * value + SCALAR_BASES.1 * blind
}

/// Only verifier-visible responses use these lookup tables. Keep them separate
/// from prover commitments so the first verifier pays their preparation cost.
/// The generators are public and immutable; all scalar bits are still used.
struct VerifierBase(BatchMulPreprocessing<G1Projective>);

impl VerifierBase {
    fn new(base: G1Affine) -> Self {
        // A five-bit window: about 100 KiB per public base, reused by thousands
        // of response checks. The library derives and normalizes every entry.
        Self(BatchMulPreprocessing::new(base.into(), 256))
    }

    fn mul(&self, scalar: Fr) -> G1Projective {
        let scalar = scalar.into_bigint();
        let mut result = G1Projective::zero();
        for (window, table) in self.0.table.iter().enumerate() {
            let mut digit = 0;
            for bit in 0..self.0.window {
                if scalar.get_bit(window * self.0.window + bit) {
                    digit |= 1 << bit;
                }
            }
            result += table[digit];
        }
        result
    }
}

static VERIFIER_SCALAR_BASES: LazyLock<(VerifierBase, VerifierBase)> = LazyLock::new(|| {
    (VerifierBase::new(SCALAR_BASES.0), VerifierBase::new(SCALAR_BASES.1))
});

fn verifier_scalar_commitment(value: Fr, blind: Fr) -> G1Projective {
    VERIFIER_SCALAR_BASES.0.mul(value) + VERIFIER_SCALAR_BASES.1.mul(blind)
}

struct VerifierVectorBases<'a> {
    bases: &'a [G1Affine],
    // Sumcheck blocks normally have only two or three entries. Bound lookup
    // memory for arbitrary protocols; larger vectors retain the ordinary MSM.
    extra: Option<Vec<VerifierBase>>,
}

impl<'a> VerifierVectorBases<'a> {
    fn new(bases: &'a [G1Affine], checks: usize) -> Self {
        Self {
            bases,
            extra: (checks >= 32 && bases.len() <= 16).then(|| {
                bases.iter().skip(1).copied().map(VerifierBase::new).collect()
            }),
        }
    }

    fn commitment(&self, values: &[Fr], blind: Fr) -> G1Projective {
        if let Some(extra) = &self.extra {
            let mut result = verifier_scalar_commitment(values[0], blind);
            for (base, value) in extra.iter().zip(&values[1..]) {
                result += base.mul(*value);
            }
            result
        } else {
            G1Projective::msm_unchecked(&self.bases[..values.len()], values)
                + VERIFIER_SCALAR_BASES.1.mul(blind)
        }
    }
}

#[cfg(test)]
mod synthetic_tests {
    use super::*;

    fn session_workload(mut session: Session) -> (Stats, BatchStatement, BatchChallenges, BatchProof) {
        let left = session.commit(Fr::from(3));
        let right = session.commit(Fr::from(4));
        let product = session.mul(&left, &right).unwrap();
        session.equal(&product, &Secret::public(Fr::from(12))).unwrap();
        let block = session.block(&[Fr::from(3), Fr::from(4)]);
        let sum = session.dot(&block, &[Fr::from(1), Fr::from(1)]);
        session.equal_linear(&sum, &Secret::public(Fr::from(7)).into()).unwrap();
        session.finish_proof().unwrap()
    }

    #[test]
    fn synthetic_failures_are_counted_and_do_not_stop_the_workload() {
        let (stats, statement, challenges, proof) = session_workload(Session::new_synthetic([13; 32], [17; 32]));
        assert_eq!(stats.synthetic_failures, 2); // multiplication and final batch
        assert_eq!(stats.multiplication_proofs, 1);
        assert_eq!(stats.round_commitments, 1);
        assert!(stats.synthetic_generation_s > 0.0);
        assert!(stats.synthetic_mul_verify_s > 0.0);
        assert!(stats.synthetic_batch_verify_s > 0.0);
        assert!(!verify_batch(&statement, &challenges, &proof));
        assert!(!verify_batch_with_mode(&statement, &challenges, &proof, true));
    }

    #[test]
    fn real_proofs_still_pass_both_equation_evaluation_modes() {
        let (stats, statement, challenges, proof) = session_workload(Session::new([13; 32], [17; 32]));
        assert_eq!(stats.synthetic_failures, 0);
        assert_eq!(stats.synthetic_generation_s, 0.0);
        assert_eq!(stats.synthetic_mul_verify_s, 0.0);
        assert_eq!(stats.synthetic_batch_verify_s, 0.0);
        assert!(verify_batch(&statement, &challenges, &proof));
        assert!(verify_batch_with_mode(&statement, &challenges, &proof, true));
    }
}

#[cfg(test)]
mod verifier_table_tests {
    use super::*;

    #[test]
    fn verifier_tables_match_full_scalar_arithmetic_and_vector_fallback() {
        let mut rng = StdRng::from_seed([41; 32]);
        let mut values = vec![Fr::zero(), Fr::from(1), -Fr::from(1)];
        values.extend((0..32).map(|_| Fr::rand(&mut rng)));
        for value in values {
            let blind = Fr::rand(&mut rng);
            assert_eq!(VERIFIER_SCALAR_BASES.0.mul(value), SCALAR_BASES.0 * value);
            assert_eq!(VERIFIER_SCALAR_BASES.1.mul(value), SCALAR_BASES.1 * value);
            assert_eq!(verifier_scalar_commitment(value, blind), scalar_commitment(value, blind));
        }
        for width in [1, 3, 16, 17] {
            let bases = vector_bases(width);
            let values = (0..width).map(|_| Fr::rand(&mut rng)).collect::<Vec<_>>();
            let blind = Fr::rand(&mut rng);
            for checks in [1, 64] {
                let prepared = VerifierVectorBases::new(&bases, checks);
                assert_eq!(prepared.extra.is_some(), checks >= 32 && width <= 16);
                assert_eq!(prepared.commitment(&values, blind), vector_commitment(&bases, &values, blind));
                // A batch can mix narrow blocks with its widest block.
                assert_eq!(prepared.commitment(&values[..1], blind), vector_commitment(&bases[..1], &values[..1], blind));
            }
        }
    }

    #[test]
    fn multiplication_tables_preserve_every_equation_and_reject_tampering() {
        let mut rng = StdRng::from_seed([43; 32]);
        let reference = |a, b, c, challenge: Fr, proof: &MultiplicationProof| {
            !challenge.is_zero()
                && scalar_commitment(proof.z, proof.z_r) == proof.d + a * challenge
                && b * proof.z + SCALAR_BASES.1 * proof.z_e == proof.e + c * challenge
        };
        for _ in 0..4 {
            let [a, b, ra, rb, rc, d, rd, re, challenge] = std::array::from_fn(|_| Fr::rand(&mut rng));
            let [ca, cb, cc] = [scalar_commitment(a, ra), scalar_commitment(b, rb), scalar_commitment(a*b, rc)];
            let proof = MultiplicationProof {
                d: scalar_commitment(d, rd), e: cb*d + SCALAR_BASES.1*re,
                z: d+challenge*a, z_r: rd+challenge*ra, z_e: re+challenge*(rc-a*rb),
            };
            for change in 0..6 {
                let mut candidate = proof.clone();
                match change {
                    0 => {}, 1 => candidate.d += SCALAR_BASES.0, 2 => candidate.e += SCALAR_BASES.0,
                    3 => candidate.z += Fr::from(1), 4 => candidate.z_r += Fr::from(1),
                    _ => candidate.z_e += Fr::from(1),
                }
                let valid = reference(ca, cb, cc, challenge, &candidate);
                assert_eq!(valid, change == 0);
                assert_eq!(verify_mul(ca, cb, cc, challenge, &candidate), valid);
                assert_eq!(verify_mul_all(ca, cb, cc, challenge, &candidate), valid);
            }
            for (a, b, c, challenge) in [(ca+SCALAR_BASES.0, cb, cc, challenge),
                (ca, cb+SCALAR_BASES.0, cc, challenge), (ca, cb, cc+SCALAR_BASES.0, challenge),
                (ca, cb, cc, Fr::zero()), (ca, cb, cc, challenge+Fr::from(1))] {
                assert!(!reference(a, b, c, challenge, &proof));
                assert!(!verify_mul(a, b, c, challenge, &proof));
                assert!(!verify_mul_all(a, b, c, challenge, &proof));
            }
        }
    }

    #[test]
    fn prepared_block_checks_reject_each_response_location() {
        let mut session = Session::new([47; 32], [53; 32]);
        for _ in 0..40 {
            let block = session.block(&[Fr::from(2), Fr::from(3), Fr::from(5)]);
            let sum = session.dot(&block, &[Fr::from(1); 3]);
            session.equal_linear(&sum, &Secret::public(Fr::from(10)).into()).unwrap();
        }
        let (_, statement, challenges, proof) = session.finish_proof().unwrap();
        assert!(verify_batch(&statement, &challenges, &proof));
        assert!(verify_batch_with_mode(&statement, &challenges, &proof, true));
        for index in [0, 20, 39] {
            for column in 0..3 {
                let mut bad = proof.clone();
                bad.responses[index][column] += Fr::from(1);
                assert!(!verify_batch(&statement, &challenges, &bad));
                assert!(!verify_batch_with_mode(&statement, &challenges, &bad, true));
            }
        }
    }
}

fn vector_bases(width: usize) -> Vec<G1Affine> {
    let _timing = scope(Side::Setup, "zk_vector_bases");
    assert!(width > 0);
    let bits = width.next_power_of_two().ilog2() as usize;
    let key = Key::new(bits, 1);
    assert_eq!(key.key.com_key[0], SCALAR_BASES.0);
    assert_eq!(key.key.h, SCALAR_BASES.1);
    key.key.com_key[..width].to_vec()
}

fn vector_commitment(bases: &[G1Affine], values: &[Fr], blind: Fr) -> G1Projective {
    G1Projective::msm_unchecked(bases, values) + SCALAR_BASES.1 * blind
}

fn inner(left: &[Fr], right: &[Fr]) -> Fr {
    left.iter().zip(right).map(|(a, b)| *a * b).sum()
}

fn aggregate(points: impl Iterator<Item = G1Projective>, weights: &[Fr]) -> G1Projective {
    if weights.len() < 32 {
        return points
            .zip(weights)
            .map(|(point, weight)| point * weight)
            .sum();
    }
    let points: Vec<_> = points.collect();
    G1Projective::msm_unchecked(&G1Projective::normalize_batch(&points), weights)
}

fn nonzero(rng: &mut StdRng) -> Fr {
    loop {
        let value = Fr::rand(&mut *rng);
        if !value.is_zero() {
            return value;
        }
    }
}

/// A prover-only opening paired with its public commitment.
#[derive(Clone, Debug)]
pub(crate) struct Secret {
    pub(crate) value: Fr,
    pub(crate) blind: Fr,
    pub(crate) commitment: G1Projective,
    pub(crate) public: bool,
}

impl Secret {
    pub(crate) fn public(value: Fr) -> Self {
        let _timing = scope(Side::Verifier, "zk_public_arithmetic");
        Self {
            value,
            blind: Fr::zero(),
            commitment: scalar_commitment(value, Fr::zero()),
            public: true,
        }
    }

    pub(crate) fn linear(terms: &[(Fr, Secret)], constant: Fr) -> Self {
        let _timing = scope(Side::Verifier, "zk_public_arithmetic");
        let mut result = Self::public(constant);
        for (coefficient, term) in terms {
            result.value += *coefficient * term.value;
            result.blind += *coefficient * term.blind;
            result.commitment += term.commitment * coefficient;
            result.public &= term.public || coefficient.is_zero();
        }
        result
    }

    pub(crate) fn add(&self, other: &Self) -> Self {
        let _timing = scope(Side::Verifier, "zk_public_arithmetic");
        Self::linear(
            &[
                (Fr::from(1u64), self.clone()),
                (Fr::from(1u64), other.clone()),
            ],
            Fr::zero(),
        )
    }

    pub(crate) fn sub(&self, other: &Self) -> Self {
        let _timing = scope(Side::Verifier, "zk_public_arithmetic");
        Self::linear(
            &[
                (Fr::from(1u64), self.clone()),
                (-Fr::from(1u64), other.clone()),
            ],
            Fr::zero(),
        )
    }

    pub(crate) fn scale(&self, coefficient: Fr) -> Self {
        let _timing = scope(Side::Verifier, "zk_public_arithmetic");
        Self::linear(&[(coefficient, self.clone())], Fr::zero())
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Block {
    id: usize,
    values: Vec<Fr>,
    blind: Fr,
    pub(crate) commitment: G1Projective,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Stats {
    pub(crate) proof_bytes: usize,
    pub(crate) scalar_commitments: usize,
    pub(crate) round_commitments: usize,
    pub(crate) multiplication_proofs: usize,
    pub(crate) linear_relations: usize,
    pub(crate) synthetic_failures: usize,
    pub(crate) synthetic_generation_s: f64,
    pub(crate) synthetic_mul_verify_s: f64,
    pub(crate) synthetic_batch_verify_s: f64,
}

/// Sigma proof of A=Com(a), B=Com(b), C=Com(ab).
#[derive(Clone, Debug)]
pub(crate) struct MultiplicationProof {
    pub(crate) d: G1Projective,
    pub(crate) e: G1Projective,
    pub(crate) z: Fr,
    pub(crate) z_r: Fr,
    pub(crate) z_e: Fr,
}

pub(crate) fn verify_mul(
    a: G1Projective,
    b: G1Projective,
    c: G1Projective,
    challenge: Fr,
    proof: &MultiplicationProof,
) -> bool {
    let _timing = scope(Side::Verifier, "zk_multiplication_check");
    !challenge.is_zero()
        && verifier_scalar_commitment(proof.z, proof.z_r) == proof.d + a * challenge
        && b * proof.z + VERIFIER_SCALAR_BASES.1.mul(proof.z_e) == proof.e + c * challenge
}

fn verify_mul_all(a: G1Projective, b: G1Projective, c: G1Projective,
                  challenge: Fr, proof: &MultiplicationProof) -> bool {
    let _timing = scope(Side::Verifier, "zk_multiplication_check");
    let first = verifier_scalar_commitment(proof.z, proof.z_r) == proof.d + a * challenge;
    let second = b * proof.z + VERIFIER_SCALAR_BASES.1.mul(proof.z_e) == proof.e + c * challenge;
    !challenge.is_zero() & first & second
}

#[derive(Clone, Debug)]
pub(crate) struct BlockStatement {
    pub(crate) width: usize,
    pub(crate) commitment: G1Projective,
}

#[derive(Clone, Debug)]
pub(crate) struct LinearTerm {
    pub(crate) block: usize,
    pub(crate) weights: Vec<Fr>,
}

/// One sparse row of M: sum of block dot products equals a scalar commitment.
#[derive(Clone, Debug)]
pub(crate) struct LinearStatement {
    pub(crate) terms: Vec<LinearTerm>,
    pub(crate) output: G1Projective,
}

/// A prover-side linear expression; no new commitment is sent for this value.
#[derive(Clone, Debug)]
pub(crate) struct Linear {
    pub(crate) value: Fr,
    terms: Vec<LinearTerm>,
    scalar: Secret,
}

impl From<Secret> for Linear {
    fn from(scalar: Secret) -> Self {
        Self { value: scalar.value, terms: Vec::new(), scalar }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct BatchStatement {
    pub(crate) blocks: Vec<BlockStatement>,
    pub(crate) rows: Vec<LinearStatement>,
    pub(crate) equalities: Vec<(G1Projective, G1Projective)>,
}

#[derive(Clone, Debug)]
pub(crate) struct BatchChallenges {
    pub(crate) rows: Vec<Fr>,
    pub(crate) equalities: Vec<Fr>,
    pub(crate) schnorr: Fr,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct BatchProof {
    pub(crate) masks: Vec<G1Projective>,
    pub(crate) output_mask: G1Projective,
    pub(crate) responses: Vec<Vec<Fr>>,
    pub(crate) blinding_responses: Vec<Fr>,
    pub(crate) output_blinding_response: Fr,
    pub(crate) equality_mask: G1Projective,
    pub(crate) equality_blinding_response: Fr,
}

fn batch_weights(statement: &BatchStatement, challenges: &BatchChallenges) -> Option<Vec<Vec<Fr>>> {
    let _timing = crate::profiling::scope_current("zk_linear_weights");
    if challenges.rows.len() != statement.rows.len()
        || challenges.equalities.len() != statement.equalities.len()
        || challenges.schnorr.is_zero()
        || statement.blocks.iter().any(|block| block.width == 0)
    {
        return None;
    }
    let mut weights: Vec<_> = statement
        .blocks
        .iter()
        .map(|b| vec![Fr::zero(); b.width])
        .collect();
    for (row, coefficient) in statement.rows.iter().zip(&challenges.rows) {
        for term in &row.terms {
            let block = weights.get_mut(term.block)?;
            if block.len() != term.weights.len() {
                return None;
            }
            for (weight, source) in block.iter_mut().zip(&term.weights) {
                *weight += *coefficient * source;
            }
        }
    }
    Some(weights)
}

/// All inputs here are verifier-visible; in particular this never reads Secret.
pub(crate) fn verify_batch(
    statement: &BatchStatement,
    challenges: &BatchChallenges,
    proof: &BatchProof,
) -> bool {
    verify_batch_with_mode(statement, challenges, proof, false)
}

fn verify_batch_with_mode(
    statement: &BatchStatement,
    challenges: &BatchChallenges,
    proof: &BatchProof,
    check_all: bool,
) -> bool {
    let _timing = scope(Side::Verifier, "zk_linear_check");
    let Some(weights) = batch_weights(statement, challenges) else {
        return false;
    };
    let count = statement.blocks.len();
    if proof.masks.len() != count
        || proof.responses.len() != count
        || proof.blinding_responses.len() != count
    {
        return false;
    }
    let bases = statement
        .blocks
        .iter()
        .map(|b| b.width)
        .max()
        .map(vector_bases)
        .unwrap_or_default();
    let verifier_bases = {
        let _timing = scope(Side::Verifier, "zk_verifier_preparation");
        VerifierVectorBases::new(&bases, count)
    };
    let block_checks = scope(Side::Verifier, "zk_linear_block_checks");
    let check_block = |(index, block): (usize, &BlockStatement)| {
            proof.responses[index].len() == block.width
                && verifier_bases.commitment(
                    &proof.responses[index],
                    proof.blinding_responses[index],
                ) == proof.masks[index] + block.commitment * challenges.schnorr
        };
    let blocks = statement.blocks.par_iter().enumerate().with_min_len(32);
    let blocks_valid = if check_all {
        blocks.map(check_block).reduce(|| true, |a, b| a & b)
    } else { blocks.all(check_block) };
    drop(block_checks);
    if !blocks_valid && !check_all { return false; }
    let _aggregate_checks = scope(Side::Verifier, "zk_linear_aggregate_checks");
    let response_value = weights
        .iter()
        .zip(&proof.responses)
        .map(|(w, z)| inner(w, z))
        .sum();
    let output = aggregate(
        statement.rows.iter().map(|relation| relation.output),
        &challenges.rows,
    );
    let output_valid = verifier_scalar_commitment(response_value, proof.output_blinding_response)
        == proof.output_mask + output * challenges.schnorr;
    if !output_valid && !check_all { return false; }
    let equality = aggregate(
        statement
            .equalities
            .iter()
            .map(|(left, right)| *left - right),
        &challenges.equalities,
    );
    let equality_valid = VERIFIER_SCALAR_BASES.1.mul(proof.equality_blinding_response)
        == proof.equality_mask + equality * challenges.schnorr;
    blocks_valid & output_valid & equality_valid
}

pub(crate) struct Session {
    synthetic: bool,
    prover_rng: StdRng,
    verifier_rng: StdRng,
    blocks: Vec<Block>,
    bases: Vec<G1Affine>,
    rows: Vec<(LinearStatement, Fr)>,
    equalities: Vec<((G1Projective, G1Projective), Fr)>,
    stats: Stats,
}

impl Session {
    pub(crate) fn new(prover_seed: [u8; 32], verifier_seed: [u8; 32]) -> Self {
        Self {
            synthetic: false,
            prover_rng: StdRng::from_seed(prover_seed),
            verifier_rng: StdRng::from_seed(verifier_seed),
            blocks: Vec::new(),
            bases: Vec::new(),
            rows: Vec::new(),
            equalities: Vec::new(),
            stats: Stats::default(),
        }
    }

    pub(crate) fn new_synthetic(prover_seed: [u8; 32], verifier_seed: [u8; 32]) -> Self {
        Self { synthetic: true, ..Self::new(prover_seed, verifier_seed) }
    }

    pub(crate) fn commit(&mut self, value: Fr) -> Secret {
        let _timing = scope(Side::Prover, "zk_scalar_commitment");
        if self.synthetic {
            let started = Instant::now();
            let secret = Secret {
                value,
                blind: Fr::rand(&mut self.prover_rng),
                commitment: crate::hyrax::synthetic_point(&mut self.prover_rng).into(),
                public: false,
            };
            self.stats.scalar_commitments += 1;
            self.stats.proof_bytes += secret.commitment.compressed_size();
            self.stats.synthetic_generation_s += started.elapsed().as_secs_f64();
            return secret;
        }
        let blind = Fr::rand(&mut self.prover_rng);
        let commitment = scalar_commitment(value, blind);
        self.stats.scalar_commitments += 1;
        self.stats.proof_bytes += commitment.compressed_size();
        Secret {
            value,
            blind,
            commitment,
            public: false,
        }
    }

    /// Called before the verifier samples the next sumcheck-round challenge.
    pub(crate) fn block(&mut self, values: &[Fr]) -> Block {
        let _timing = scope(Side::Prover, "zk_round_commitment");
        assert!(!values.is_empty());
        if self.synthetic {
            let started = Instant::now();
            let block = Block {
                id: self.blocks.len(), values: values.to_vec(),
                blind: Fr::rand(&mut self.prover_rng),
                commitment: crate::hyrax::synthetic_point(&mut self.prover_rng).into(),
            };
            self.blocks.push(block.clone());
            self.stats.round_commitments += 1;
            self.stats.proof_bytes += block.commitment.compressed_size();
            self.stats.synthetic_generation_s += started.elapsed().as_secs_f64();
            return block;
        }
        if self.bases.len() < values.len() {
            self.bases = vector_bases(values.len());
        }
        let blind = Fr::rand(&mut self.prover_rng);
        let commitment = vector_commitment(&self.bases[..values.len()], values, blind);
        let block = Block {
            id: self.blocks.len(),
            values: values.to_vec(),
            blind,
            commitment,
        };
        self.blocks.push(block.clone());
        self.stats.round_commitments += 1;
        self.stats.proof_bytes += commitment.compressed_size();
        block
    }

    pub(crate) fn dot(&self, block: &Block, weights: &[Fr]) -> Linear {
        let _timing = scope(Side::Verifier, "zk_linear_statement");
        assert_eq!(block.values.len(), weights.len());
        assert_eq!(self.blocks[block.id].commitment, block.commitment);
        let value = {
            let _timing = scope(Side::Prover, "zk_linear_evaluation");
            inner(&block.values, weights)
        };
        Linear {
            value,
            terms: vec![LinearTerm { block: block.id, weights: weights.to_vec() }],
            scalar: Secret::public(Fr::zero()),
        }
    }

    /// Connect adjacent round messages directly, without committing their sums
    /// or evaluations. The output commitment contains only existing scalars.
    pub(crate) fn equal_linear(&mut self, left: &Linear, right: &Linear) -> Result<(), String> {
        let _timing = scope(Side::Verifier, "zk_linear_statement");
        if left.terms.is_empty() && right.terms.is_empty() {
            return self.equal(&left.scalar, &right.scalar);
        }
        let mut terms = left.terms.clone();
        terms.extend(right.terms.iter().map(|term| LinearTerm {
            block: term.block,
            weights: term.weights.iter().map(|weight| -*weight).collect(),
        }));
        self.rows.push((LinearStatement {
            terms,
            output: right.scalar.commitment - left.scalar.commitment,
        }, right.scalar.blind - left.scalar.blind));
        self.stats.linear_relations += 1;
        Ok(())
    }

    pub(crate) fn equal(&mut self, left: &Secret, right: &Secret) -> Result<(), String> {
        let _timing = scope(Side::Verifier, "zk_linear_statement");
        self.equalities.push((
            (left.commitment, right.commitment),
            left.blind - right.blind,
        ));
        self.stats.linear_relations += 1;
        Ok(())
    }

    pub(crate) fn mul(&mut self, left: &Secret, right: &Secret) -> Result<Secret, String> {
        let _timing = scope(Side::Prover, "zk_multiplication_proof");
        if left.public {
            return Ok(right.scale(left.value));
        }
        if right.public {
            return Ok(left.scale(right.value));
        }
        let output = self.commit(left.value * right.value);
        if self.synthetic {
            let started = Instant::now();
            let proof = MultiplicationProof {
                d: crate::hyrax::synthetic_point(&mut self.prover_rng).into(),
                e: crate::hyrax::synthetic_point(&mut self.prover_rng).into(),
                z: Fr::rand(&mut self.prover_rng), z_r: Fr::rand(&mut self.prover_rng),
                z_e: Fr::rand(&mut self.prover_rng),
            };
            self.stats.synthetic_generation_s += started.elapsed().as_secs_f64();
            let challenge = {
                let _timing = scope(Side::Verifier, "zk_challenge");
                nonzero(&mut self.verifier_rng)
            };
            let started = Instant::now();
            self.stats.synthetic_failures += usize::from(!verify_mul_all(
                left.commitment, right.commitment, output.commitment, challenge, &proof));
            self.stats.synthetic_mul_verify_s += started.elapsed().as_secs_f64();
            self.stats.multiplication_proofs += 1;
            self.stats.proof_bytes += proof.d.compressed_size() + proof.e.compressed_size()
                + proof.z.compressed_size() + proof.z_r.compressed_size() + proof.z_e.compressed_size();
            return Ok(output);
        }
        let mask = Fr::rand(&mut self.prover_rng);
        let blind = Fr::rand(&mut self.prover_rng);
        let product_blind = Fr::rand(&mut self.prover_rng);
        let d = scalar_commitment(mask, blind);
        let e = right.commitment * mask + SCALAR_BASES.1 * product_blind;
        let challenge = {
            let _timing = scope(Side::Verifier, "zk_challenge");
            nonzero(&mut self.verifier_rng)
        };
        let proof = MultiplicationProof {
            d,
            e,
            z: mask + challenge * left.value,
            z_r: blind + challenge * left.blind,
            z_e: product_blind + challenge * (output.blind - left.value * right.blind),
        };
        if !verify_mul(
            left.commitment,
            right.commitment,
            output.commitment,
            challenge,
            &proof,
        ) {
            return Err("zero-knowledge multiplication proof failed".into());
        }
        self.stats.multiplication_proofs += 1;
        self.stats.proof_bytes += d.compressed_size()
            + e.compressed_size()
            + proof.z.compressed_size()
            + proof.z_r.compressed_size()
            + proof.z_e.compressed_size();
        Ok(output)
    }

    pub(crate) fn finish(self) -> Result<Stats, String> {
        self.finish_proof().map(|(stats, _, _, _)| stats)
    }

    /// Exposes the public transcript separately so tests can tamper with every
    /// verifier input without obtaining any prover blinding or witness value.
    pub(crate) fn finish_proof(
        mut self,
    ) -> Result<(Stats, BatchStatement, BatchChallenges, BatchProof), String> {
        let _timing = scope(Side::Prover, "zk_linear_proof");
        let statement_preparation = scope(Side::Prover, "zk_linear_statement_prepare");
        let statement = BatchStatement {
            blocks: self
                .blocks
                .iter()
                .map(|b| BlockStatement {
                    width: b.values.len(),
                    commitment: b.commitment,
                })
                .collect(),
            rows: self
                .rows
                .iter()
                .map(|(relation, _)| relation.clone())
                .collect(),
            equalities: self
                .equalities
                .iter()
                .map(|(relation, _)| *relation)
                .collect(),
        };
        drop(statement_preparation);
        // Every statement commitment is fixed before the independent J values.
        let mut challenges = {
            let _timing = scope(Side::Verifier, "zk_challenge");
            BatchChallenges {
            rows: self
                .rows
                .iter()
                .map(|_| Fr::rand(&mut self.verifier_rng))
                .collect(),
            equalities: self
                .equalities
                .iter()
                .map(|_| Fr::rand(&mut self.verifier_rng))
                .collect(),
            schnorr: Fr::from(1u64),
            }
        };
        if self.synthetic {
            let started = Instant::now();
            let proof = BatchProof {
                masks: self.blocks.iter().map(|_| crate::hyrax::synthetic_point(&mut self.prover_rng).into()).collect(),
                output_mask: crate::hyrax::synthetic_point(&mut self.prover_rng).into(),
                responses: self.blocks.iter().map(|block| block.values.iter()
                    .map(|_| Fr::rand(&mut self.prover_rng)).collect()).collect(),
                blinding_responses: self.blocks.iter().map(|_| Fr::rand(&mut self.prover_rng)).collect(),
                output_blinding_response: Fr::rand(&mut self.prover_rng),
                equality_mask: crate::hyrax::synthetic_point(&mut self.prover_rng).into(),
                equality_blinding_response: Fr::rand(&mut self.prover_rng),
            };
            self.stats.synthetic_generation_s += started.elapsed().as_secs_f64();
            challenges.schnorr = {
                let _timing = scope(Side::Verifier, "zk_challenge");
                nonzero(&mut self.verifier_rng)
            };
            let started = Instant::now();
            self.stats.synthetic_failures += usize::from(!verify_batch_with_mode(&statement, &challenges, &proof, true));
            self.stats.synthetic_batch_verify_s += started.elapsed().as_secs_f64();
            self.stats.proof_bytes += proof.masks.iter().map(CanonicalSerialize::compressed_size).sum::<usize>()
                + proof.output_mask.compressed_size() + proof.equality_mask.compressed_size()
                + proof.responses.iter().flatten().map(CanonicalSerialize::compressed_size).sum::<usize>()
                + proof.blinding_responses.iter().map(CanonicalSerialize::compressed_size).sum::<usize>()
                + proof.output_blinding_response.compressed_size() + proof.equality_blinding_response.compressed_size();
            return Ok((self.stats, statement, challenges, proof));
        }
        let weights = batch_weights(&statement, &challenges)
            .ok_or("invalid zero-knowledge linear statement")?;
        let mask_sampling = scope(Side::Prover, "zk_linear_masks");
        let masks: Vec<Vec<Fr>> = self
            .blocks
            .iter()
            .map(|b| {
                b.values
                    .iter()
                    .map(|_| Fr::rand(&mut self.prover_rng))
                    .collect()
            })
            .collect();
        let blindings: Vec<_> = self
            .blocks
            .iter()
            .map(|_| Fr::rand(&mut self.prover_rng))
            .collect();
        drop(mask_sampling);
        let mask_commitments_timing = scope(Side::Prover, "zk_linear_mask_commitments");
        let mask_commitments: Vec<_> = masks
            .par_iter()
            .zip(&blindings)
            .with_min_len(32)
            .map(|(mask, blind)| vector_commitment(&self.bases[..mask.len()], mask, *blind))
            .collect();
        let output_blind = Fr::rand(&mut self.prover_rng);
        let mask_value = weights.iter().zip(&masks).map(|(w, m)| inner(w, m)).sum();
        let output_mask = scalar_commitment(mask_value, output_blind);
        let equality_blind = Fr::rand(&mut self.prover_rng);
        let equality_mask = SCALAR_BASES.1 * equality_blind;
        drop(mask_commitments_timing);
        // The Schnorr challenge follows every first message, including the
        // scalar-output and equality masks; it is never a prover RNG draw.
        challenges.schnorr = {
            let _timing = scope(Side::Verifier, "zk_challenge");
            nonzero(&mut self.verifier_rng)
        };
        let c = challenges.schnorr;
        let response_timing = scope(Side::Prover, "zk_linear_responses");
        let proof = BatchProof {
            masks: mask_commitments,
            output_mask,
            responses: masks
                .iter()
                .zip(&self.blocks)
                .map(|(mask, block)| {
                    mask.iter()
                        .zip(&block.values)
                        .map(|(d, x)| *d + c * x)
                        .collect()
                })
                .collect(),
            blinding_responses: blindings
                .iter()
                .zip(&self.blocks)
                .map(|(d, block)| *d + c * block.blind)
                .collect(),
            output_blinding_response: output_blind
                + c * self
                    .rows
                    .iter()
                    .zip(&challenges.rows)
                    .map(|((_, blind), j)| *blind * j)
                    .sum::<Fr>(),
            equality_mask,
            equality_blinding_response: equality_blind
                + c * self
                    .equalities
                    .iter()
                    .zip(&challenges.equalities)
                    .map(|((_, blind), j)| *blind * j)
                    .sum::<Fr>(),
        };
        drop(response_timing);
        if !verify_batch(&statement, &challenges, &proof) {
            return Err("zero-knowledge batched linear proof failed".into());
        }
        let _size_accounting = scope(Side::Runtime, "proof_size_accounting");
        self.stats.proof_bytes += proof
            .masks
            .iter()
            .map(CanonicalSerialize::compressed_size)
            .sum::<usize>()
            + proof.output_mask.compressed_size()
            + proof.equality_mask.compressed_size()
            + proof
                .responses
                .iter()
                .flatten()
                .map(CanonicalSerialize::compressed_size)
                .sum::<usize>()
            + proof
                .blinding_responses
                .iter()
                .map(CanonicalSerialize::compressed_size)
                .sum::<usize>()
            + proof.output_blinding_response.compressed_size()
            + proof.equality_blinding_response.compressed_size();
        Ok((self.stats, statement, challenges, proof))
    }
}
