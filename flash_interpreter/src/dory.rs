//! Dory multilinear PCS over BN254, including a hiding evaluation bridge.
//!
//! Dory's hidden evaluation uses different Pedersen generators from the scalar
//! protocol. A shared-response Schnorr proof links the two representations;
//! neither the evaluation nor either blinding is disclosed to the verifier.
use crate::profiling::{scope, Side};
use crate::vector::{DenseVector, Vector};
use crate::zk::{scalar_commitment, Secret};
use ark_bn254::{Bn254, Fq, Fq2, Fr, G1Affine, G1Projective, G2Affine};
use ark_ec::{pairing::Pairing, AffineRepr, CurveGroup, VariableBaseMSM};
use ark_ff::{PrimeField, UniformRand, Zero};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use blake2::{Blake2b512, Blake2s256, Digest};
use dory_pcs::backends::arkworks::{
    ArkDoryProof, ArkFr, ArkG1, ArkG2, ArkGT, Blake2bTranscript, G1Routines,
    G2Routines, BN254,
};
use dory_pcs::primitives::arithmetic::{DoryRoutines, Group, PairingCurve};
use dory_pcs::{DoryError, Mode, MultilinearLagrange, Polynomial, ProverSetup,
    Transparent, VerifierSetup, ZK};
use rand::RngCore;
use rayon::prelude::*;
use std::sync::Mutex;

/// Borrow the interpreter's compact witness storage. No full field table is
/// created for integer or packed-binary inputs.
#[derive(Clone, Copy)]
pub(crate) enum Values<'a> {
    Field(&'a [Fr]),
    U64(&'a [u64]),
    U16(&'a [u16]),
    Binary(&'a DenseVector),
    Constant(Fr, usize),
}

impl Values<'_> {
    fn len(self) -> usize {
        match self {
            Self::Field(v) => v.len(), Self::U64(v) => v.len(),
            Self::U16(v) => v.len(), Self::Binary(v) => v.len(),
            Self::Constant(_, len) => len,
        }
    }
    fn value(self, index: usize) -> Fr {
        match self {
            Self::Field(v) => v[index], Self::U64(v) => Fr::from(v[index]),
            Self::U16(v) => Fr::from(v[index]),
            Self::Binary(v) => Fr::from(v.bit(index)), Self::Constant(v, _) => v,
        }
    }
    fn small(self, index: usize) -> u64 {
        match self {
            Self::U64(v) => v[index], Self::U16(v) => v[index] as u64,
            Self::Binary(v) => u64::from(v.bit(index)), _ => unreachable!(),
        }
    }
}

struct CompactPolynomial<'a> {
    values: Values<'a>,
    n: usize,
    product: Mutex<Option<(Vec<ArkFr>, Vec<ArkFr>)>>,
}

impl<'a> CompactPolynomial<'a> {
    fn new(values: Values<'a>, n: usize) -> Result<Self, String> {
        if n >= usize::BITS as usize || values.len() != 1usize << n {
            return Err("Dory witness has the wrong length".into());
        }
        Ok(Self { values, n, product: Mutex::new(None) })
    }
}

impl Polynomial<ArkFr> for CompactPolynomial<'_> {
    fn num_vars(&self) -> usize { self.n }

    fn evaluate(&self, point: &[ArkFr]) -> ArkFr {
        let _timing = scope(Side::Prover, "dory_opening_evaluation");
        let nu = self.n / 2;
        let sigma = self.n - nu;
        let (left, right) = {
            let _basis = scope(Side::Prover, "dory_opening_basis");
            self.compute_evaluation_vectors(point, nu, sigma)
        };
        let folded = self.vector_matrix_product(&left, nu, sigma);
        ArkFr(folded.iter().zip(right).map(|(a, b)| a.0 * b.0).sum())
    }

    fn commit<E, Mo, M1>(&self, nu: usize, sigma: usize, setup: &ProverSetup<E>)
        -> Result<(E::GT, Vec<E::G1>, ArkFr), DoryError>
    where E: PairingCurve, Mo: Mode, M1: DoryRoutines<E::G1>,
        E::G1: Group<Scalar = ArkFr>, E::GT: Group<Scalar = ArkFr>,
    {
        if nu + sigma != self.n || nu > sigma
            || setup.g1_vec.len() < 1usize << sigma
            || setup.g2_vec.len() < 1usize << nu {
            return Err(DoryError::InvalidProof);
        }
        let width = 1usize << sigma;
        let rows: Vec<_> = (0..1usize << nu).into_par_iter().map(|row| {
            let scalars = (0..width).map(|col| ArkFr(self.values.value(row * width + col)))
                .collect::<Vec<_>>();
            M1::msm(&setup.g1_vec[..width], &scalars)
        }).collect();
        let blind = Mo::sample::<ArkFr>();
        let commitment = Mo::mask(E::multi_pair_g2_setup(&rows, &setup.g2_vec[..rows.len()]), &setup.ht, &blind);
        Ok((commitment, rows, blind))
    }
}

impl MultilinearLagrange<ArkFr> for CompactPolynomial<'_> {
    fn vector_matrix_product(&self, left: &[ArkFr], nu: usize, sigma: usize) -> Vec<ArkFr> {
        let _timing = scope(Side::Prover, "dory_matrix_fold");
        if let Some((key, product)) = self.product.lock().unwrap().as_ref() {
            if key == left { return product.clone(); }
        }
        let (rows, cols) = (1usize << nu, 1usize << sigma);
        assert_eq!(self.n, nu + sigma);
        assert_eq!(left.len(), rows);
        let folded: Vec<Fr> = if let Values::Constant(value, _) = self.values {
            vec![value * left.iter().map(|v| v.0).sum::<Fr>(); cols]
        } else if let Values::Binary(bits) = self.values {
            let chunk = rows.div_ceil(2 * rayon::current_num_threads()).max(1);
            (0..rows).into_par_iter().with_min_len(chunk)
                .fold(|| vec![Fr::zero(); cols], |mut result, row| {
                    if cols >= 64 {
                        let start = row * cols / 64;
                        for (word, &packed) in bits.packed()[start..start + cols / 64].iter().enumerate() {
                            let mut packed = packed;
                            while packed != 0 {
                                result[word * 64 + packed.trailing_zeros() as usize] += left[row].0;
                                packed &= packed - 1;
                            }
                        }
                    } else {
                        for (col, value) in result.iter_mut().enumerate() {
                            if bits.bit(row * cols + col) { *value += left[row].0; }
                        }
                    }
                    result
                }).reduce(|| vec![Fr::zero(); cols], |mut a, b| {
                    a.iter_mut().zip(b).for_each(|(a, b)| *a += b); a
                })
        } else {
            let mut result = vec![Fr::zero(); cols];
            let block_width = cols.div_ceil(2 * rayon::current_num_threads()).clamp(1, 1024);
            result.par_chunks_mut(block_width).enumerate().for_each(|(block, out)| {
                for (row, weight) in left.iter().enumerate() {
                    let start = row * cols + block * block_width;
                    for (column, value) in out.iter_mut().enumerate() {
                        *value += weight.0 * self.values.value(start + column);
                    }
                }
            });
            result
        };
        let folded = folded.into_iter().map(ArkFr).collect::<Vec<_>>();
        // Upstream requests the same contraction for evaluation and VMV. Keep
        // only this O(sqrt(N)) result, avoiding a second full witness traversal.
        *self.product.lock().unwrap() = Some((left.to_vec(), folded.clone()));
        folded
    }
}

#[derive(Clone, CanonicalSerialize, CanonicalDeserialize)]
pub(crate) struct Committed {
    pub(crate) commitment: ArkGT,
    rows: Vec<ArkG1>,
    blind: ArkFr,
    key_id: [u8; 32],
}

impl Committed {
    pub(crate) fn to_bytes(&self) -> Result<Vec<u8>, String> { encode(self) }
    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self, String> { decode(bytes) }
}

#[derive(Clone, CanonicalSerialize, CanonicalDeserialize)]
struct Bridge {
    evaluation_commitment: G1Projective,
    dory_mask: G1Projective,
    scalar_mask: G1Projective,
    value_response: Fr,
    dory_blind_response: Fr,
    scalar_blind_response: Fr,
}

#[derive(Clone, CanonicalSerialize, CanonicalDeserialize)]
pub(crate) struct Opening {
    proof: ArkDoryProof,
    bridge: Option<Bridge>,
    // Prover cache only: serialization is local benchmark state, not the wire
    // proof. Verifier checks below never read these fields in hidden mode.
    evaluation_value: Fr,
    evaluation_blinding: Fr,
}

impl Opening {
    pub(crate) fn to_bytes(&self) -> Result<Vec<u8>, String> { encode(self) }
    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self, String> { decode(bytes) }
}

pub(crate) struct Key {
    n: usize,
    nu: usize,
    sigma: usize,
    prover: ProverSetup<BN254>,
    verifier: VerifierSetup<BN254>,
    bases: Vec<G1Affine>,
    id: [u8; 32],
}

impl Key {
    pub(crate) fn new(n: usize) -> Result<Self, String> {
        let _timing = scope(Side::Setup, "dory_setup");
        if n >= usize::BITS as usize { return Err("Dory dimension is too large".into()); }
        let (nu, sigma) = (n / 2, n.div_ceil(2));
        let count = 1usize << sigma;
        let generators = scope(Side::Setup, "dory_setup_generators");
        let bases: Vec<_> = (0..count).into_par_iter().map(|i| hash_g1(b"columns", i)).collect();
        let g1_vec = bases.iter().map(|base| ArkG1(base.into_group())).collect();
        let g2_vec = (0..count).into_par_iter().map(|i| ArkG2(hash_g2(b"rows", i).into_group())).collect();
        let h1 = ArkG1(hash_g1(b"hiding", 0).into_group());
        let h2 = ArkG2(hash_g2(b"hiding", 0).into_group());
        drop(generators);
        let pairings = scope(Side::Setup, "dory_setup_pairings");
        let prover = ProverSetup { g1_vec, g2_vec, h1, h2,
            ht: ArkGT(Bn254::pairing(h1.0, h2.0)) };
        dory_pcs::backends::arkworks::init_cache(&prover.g1_vec, &prover.g2_vec);
        drop(pairings);
        let verifier = {
            let _verifier = scope(Side::Setup, "dory_setup_verifier");
            prover.to_verifier_setup()
        };
        // Parameters are fixed by this versioned public derivation and n.
        let mut digest = Blake2s256::new();
        digest.update(b"zk_graphs/dory/bn254/hash-to-curve/v1");
        digest.update((n as u64).to_le_bytes());
        let id = digest.finalize().into();
        Ok(Self { n, nu, sigma, prover, verifier, bases, id })
    }

    pub(crate) fn id(&self) -> [u8; 32] { self.id }

    fn validate(&self, state: &Committed) -> Result<(), String> {
        if state.key_id != self.id || state.rows.len() != 1usize << self.nu {
            return Err("Dory cached commitment has an incompatible key or layout".into());
        }
        Ok(())
    }

    pub(crate) fn state_from_bytes(&self, bytes: &[u8]) -> Result<Committed, String> {
        let state = Committed::from_bytes(bytes)?;
        self.validate(&state)?;
        Ok(state)
    }

    fn rows(&self, values: Values<'_>, side: Side) -> Vec<ArkG1> {
        let _timing = scope(side, "dory_row_commitments");
        let (rows, cols) = (1usize << self.nu, 1usize << self.sigma);
        match values {
            Values::Constant(value, _) => {
                let base_sum: G1Projective = self.bases.iter().copied().map(G1Projective::from).sum();
                vec![ArkG1(base_sum * value); rows]
            }
            Values::Field(values) => values.par_chunks_exact(cols)
                .map(|row| ArkG1(G1Projective::msm_unchecked(&self.bases, row))).collect(),
            Values::U64(_) | Values::U16(_) => {
                let chunk = rows.div_ceil(2 * rayon::current_num_threads()).clamp(1, 64);
                (0..rows.div_ceil(chunk)).into_par_iter().flat_map_iter(|block| {
                    let first = block * chunk;
                    let scalars: Vec<Vec<u64>> = (first..rows.min(first + chunk)).map(|row| {
                        (0..cols).map(|col| values.small(row * cols + col)).collect()
                    }).collect();
                    crate::hyrax::msm_small_rows(&self.bases, &scalars).into_iter().map(ArkG1)
                }).collect()
            }
            Values::Binary(bits) => {
                let chunk = rows.div_ceil(rayon::current_num_threads()).clamp(32, 256);
                (0..rows.div_ceil(chunk)).into_par_iter().flat_map_iter(|block| {
                    let first = block * chunk;
                    let words: Vec<Vec<u64>> = (first..rows.min(first + chunk)).map(|row| {
                        if cols >= 64 {
                            bits.packed()[row * cols / 64..(row + 1) * cols / 64].to_vec()
                        } else {
                            vec![(0..cols).fold(0u64, |word, col| word | (u64::from(bits.bit(row * cols + col)) << col))]
                        }
                    }).collect();
                    let slices = words.iter().map(Vec::as_slice).collect::<Vec<_>>();
                    crate::hyrax::binary::sum_rows(&slices, &self.bases).into_iter().map(ArkG1)
                }).collect()
            }
        }
    }

    pub(crate) fn commit(&self, values: Values<'_>, rng: &mut impl RngCore,
        zero_knowledge: bool) -> Result<Committed, String> {
        CompactPolynomial::new(values, self.n)?;
        let rows = self.rows(values, Side::Prover);
        let blind = {
            let _blinding = scope(Side::Prover, "dory_commit_blinding");
            ArkFr(if zero_knowledge { Fr::rand(rng) } else { Fr::zero() })
        };
        let unblinded = {
            let _pairing = scope(Side::Prover, "dory_pairing_commitment");
            BN254::multi_pair_g2_setup(&rows, &self.prover.g2_vec[..rows.len()])
        };
        let commitment = {
            let _blinding = scope(Side::Prover, "dory_commit_blinding");
            unblinded + self.prover.ht.scale(&blind)
        };
        Ok(Committed { commitment, rows, blind, key_id: self.id })
    }

    pub(crate) fn public_constant(&self, value: Fr) -> Result<Committed, String> {
        let rows = self.rows(Values::Constant(value, 1usize << self.n), Side::Verifier);
        let commitment = {
            let _pairing = scope(Side::Verifier, "dory_pairing_commitment");
            BN254::multi_pair_g2_setup(&rows, &self.prover.g2_vec[..rows.len()])
        };
        Ok(Committed { commitment, rows, blind: ArkFr(Fr::zero()), key_id: self.id })
    }

    pub(crate) fn combine(&self, terms: &[(&Committed, Fr)]) -> Result<Committed, String> {
        let _timing = scope(Side::Prover, "dory_homomorphic_witness");
        let mut combined = Committed { commitment: ArkGT::identity(),
            rows: vec![ArkG1::identity(); 1usize << self.nu],
            blind: ArkFr(Fr::zero()), key_id: self.id };
        for (state, coefficient) in terms {
            self.validate(state)?;
            {
                let _timing = scope(Side::Verifier, "dory_homomorphic_combination");
                combined.commitment = combined.commitment + state.commitment.scale(&ArkFr(*coefficient));
            }
            {
                for (sum, row) in combined.rows.iter_mut().zip(&state.rows) {
                    *sum = *sum + row.scale(&ArkFr(*coefficient));
                }
                combined.blind.0 += *coefficient * state.blind.0;
            }
        }
        Ok(combined)
    }

    pub(crate) fn open(&self, values: Values<'_>, state: &Committed, point: &[Fr],
        rng: &mut impl RngCore, zero_knowledge: bool) -> Result<Opening, String> {
        let _opening = scope(Side::Prover, "dory_opening_prepare");
        self.validate(state)?;
        if point.len() != self.n { return Err("Dory opening point has the wrong dimension".into()); }
        if !zero_knowledge && !state.blind.0.is_zero() {
            return Err("a hiding Dory commitment needs a hiding opening".into());
        }
        let polynomial = CompactPolynomial::new(values, self.n)?;
        // The interpreter folds most significant coordinates first. Dory's
        // basis indexes least significant coordinates first.
        let dory_point = point.iter().rev().copied().map(ArkFr).collect::<Vec<_>>();
        let value = polynomial.evaluate(&dory_point).0;
        let mut transcript = {
            let _transcript = scope(Side::Prover, "dory_opening_transcript");
            self.transcript(state, point, zero_knowledge, value)?
        };
        let (proof, blind) = {
            let _timing = scope(Side::Prover, "dory_opening_proof");
            if zero_knowledge {
                dory_pcs::prove::<_, BN254, G1Routines, G2Routines, _, _, ZK>(
                    &polynomial, &dory_point, state.rows.clone(), state.blind,
                    self.nu, self.sigma, &self.prover, &mut transcript)
            } else {
                dory_pcs::prove::<_, BN254, G1Routines, G2Routines, _, _, Transparent>(
                    &polynomial, &dory_point, state.rows.clone(), state.blind,
                    self.nu, self.sigma, &self.prover, &mut transcript)
            }
        }.map_err(|e| format!("Dory opening: {e}"))?;
        let scalar_blind = if zero_knowledge { Fr::rand(rng) } else { Fr::zero() };
        let bridge = if zero_knowledge {
            let _timing = scope(Side::Prover, "dory_evaluation_bridge");
            let dory_blind = blind.ok_or("Dory hiding proof omitted its evaluation blind")?.0;
            let evaluation_commitment = scalar_commitment(value, scalar_blind);
            let (mask, dory_mask_blind, scalar_mask_blind) = (Fr::rand(&mut *rng), Fr::rand(&mut *rng), Fr::rand(&mut *rng));
            let dory_mask = self.prover.g1_vec[0].0 * mask + self.prover.h1.0 * dory_mask_blind;
            let scalar_mask = scalar_commitment(mask, scalar_mask_blind);
            let y_com = proof.y_com.as_ref().ok_or("Dory hiding proof omitted y_com")?;
            let challenge = self.bridge_challenge(Side::Prover, state, point, &proof, y_com.0,
                evaluation_commitment, dory_mask, scalar_mask)?;
            Some(Bridge { evaluation_commitment, dory_mask, scalar_mask,
                value_response: mask + challenge * value,
                dory_blind_response: dory_mask_blind + challenge * dory_blind,
                scalar_blind_response: scalar_mask_blind + challenge * scalar_blind })
        } else { None };
        Ok(Opening { proof, bridge, evaluation_value: value, evaluation_blinding: scalar_blind })
    }

    pub(crate) fn verify(&self, state: &Committed, point: &[Fr], expected: Fr,
        opening: &Opening, zero_knowledge: bool) -> Result<Option<Secret>, String> {
        let _timing = scope(Side::Verifier, "dory_opening_check");
        self.validate(state)?;
        if point.len() != self.n || opening.proof.nu != self.nu || opening.proof.sigma != self.sigma
            || opening.bridge.is_some() != zero_knowledge
            || opening.proof.y_com.is_some() != zero_knowledge {
            return Err("Dory opening has an invalid mode or layout".into());
        }
        let dory_point = {
            let _basis = scope(Side::Verifier, "dory_opening_basis");
            point.iter().rev().copied().map(ArkFr).collect::<Vec<_>>()
        };
        let mut transcript = {
            let _transcript = scope(Side::Verifier, "dory_opening_transcript");
            self.transcript(state, point, zero_knowledge, expected)?
        };
        {
            let _protocol = scope(Side::Verifier, "dory_opening_protocol_check");
            dory_pcs::verify::<_, BN254, G1Routines, G2Routines, _>(
                state.commitment, ArkFr(expected), &dory_point, &opening.proof,
                self.verifier.clone(), &mut transcript).map_err(|e| format!("Dory verification: {e}"))?;
        }
        if !zero_knowledge { return Ok(None); }
        let _bridge = scope(Side::Verifier, "dory_evaluation_bridge_check");
        let bridge = opening.bridge.as_ref().ok_or("Dory evaluation bridge missing")?;
        let y_com = opening.proof.y_com.as_ref().ok_or("Dory hidden evaluation missing")?;
        let challenge = self.bridge_challenge(Side::Verifier, state, point, &opening.proof, y_com.0,
            bridge.evaluation_commitment, bridge.dory_mask, bridge.scalar_mask)?;
        let first = self.verifier.g1_0.0 * bridge.value_response
            + self.verifier.h1.0 * bridge.dory_blind_response
            == bridge.dory_mask + y_com.0 * challenge;
        let second = scalar_commitment(bridge.value_response, bridge.scalar_blind_response)
            == bridge.scalar_mask + bridge.evaluation_commitment * challenge;
        if !(first & second) { return Err("Dory evaluation bridge failed".into()); }
        // These scalars are retained only by the joint interpreter's prover
        // cache. The verifier equations above use only the public bridge.
        Ok(Some(Secret { value: opening.evaluation_value, blind: opening.evaluation_blinding,
            commitment: bridge.evaluation_commitment, public: false }))
    }

    fn transcript(&self, state: &Committed, point: &[Fr], zero_knowledge: bool,
        clear_evaluation: Fr) -> Result<Blake2bTranscript<BN254>, String> {
        use dory_pcs::primitives::transcript::Transcript;
        let mut transcript = Blake2bTranscript::new(b"zk_graphs/dory/pcs/v1");
        transcript.append_bytes(b"key", &self.id);
        transcript.append_bytes(b"commitment", &encode(&state.commitment)?);
        transcript.append_bytes(b"point", &encode(&point.to_vec())?);
        transcript.append_bytes(b"hiding", &[u8::from(zero_knowledge)]);
        if !zero_knowledge {
            transcript.append_bytes(b"evaluation", &encode(&clear_evaluation)?);
        }
        Ok(transcript)
    }

    fn bridge_challenge(&self, side: Side, state: &Committed, point: &[Fr], proof: &ArkDoryProof,
        y_com: G1Projective, evaluation_commitment: G1Projective,
        dory_mask: G1Projective, scalar_mask: G1Projective) -> Result<Fr, String> {
        let _transcript = scope(side, "dory_bridge_transcript");
        let mut digest = Blake2b512::new();
        digest.update(b"zk_graphs/dory/evaluation-equality/v1");
        digest.update(self.id);
        digest.update(encode(&state.commitment)?);
        digest.update(encode(&point.to_vec())?);
        digest.update(encode(proof)?);
        for element in [y_com, evaluation_commitment, dory_mask, scalar_mask] {
            digest.update(encode(&element)?);
        }
        let challenge = Fr::from_le_bytes_mod_order(&digest.finalize());
        if challenge.is_zero() { return Err("Dory bridge challenge was zero".into()); }
        Ok(challenge)
    }
}

fn encode(value: &impl CanonicalSerialize) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    value.serialize_compressed(&mut bytes).map_err(|e| e.to_string())?;
    Ok(bytes)
}

fn decode<T: CanonicalDeserialize>(mut bytes: &[u8]) -> Result<T, String> {
    let value = T::deserialize_compressed(&mut bytes).map_err(|e| e.to_string())?;
    if !bytes.is_empty() { return Err("trailing data in Dory cache record".into()); }
    Ok(value)
}

fn hash_coordinate(group: &[u8], domain: &[u8], index: usize, attempt: u64, coordinate: u8) -> Fq {
    let mut digest = Blake2b512::new();
    digest.update(b"zk_graphs/dory/bn254/hash-to-curve/v1");
    digest.update(group);
    digest.update((domain.len() as u64).to_le_bytes());
    digest.update(domain);
    digest.update((index as u64).to_le_bytes());
    digest.update(attempt.to_le_bytes());
    digest.update([coordinate]);
    Fq::from_le_bytes_mod_order(&digest.finalize())
}

fn hash_g1(domain: &[u8], index: usize) -> G1Affine {
    for attempt in 0u64.. {
        let x = hash_coordinate(b"G1", domain, index, attempt, 0);
        if let Some(point) = G1Affine::get_point_from_x_unchecked(x, false) {
            let point = point.mul_by_cofactor_to_group().into_affine();
            if !point.is_zero() { return point; }
        }
    }
    unreachable!()
}

fn hash_g2(domain: &[u8], index: usize) -> G2Affine {
    for attempt in 0u64.. {
        let x = Fq2::new(hash_coordinate(b"G2", domain, index, attempt, 0),
            hash_coordinate(b"G2", domain, index, attempt, 1));
        if let Some(point) = G2Affine::get_point_from_x_unchecked(x, false) {
            let point = point.mul_by_cofactor_to_group().into_affine();
            if !point.is_zero() { return point; }
        }
    }
    unreachable!()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    fn input(n: usize) -> Vec<Fr> {
        (0..1u64 << n).map(|i| Fr::from(i * i + 3 * i + 7)).collect()
    }
    fn point(n: usize) -> Vec<Fr> {
        (0..n).map(|i| Fr::from(2 * i as u64 + 3)).collect()
    }

    #[test]
    fn dory_subtimes_separate_pairing_blinding_folding_transcript_and_bridge() {
        crate::profiling::reset();
        let wall = std::time::Instant::now();
        let key = Key::new(4).unwrap();
        let values = input(4);
        let point = point(4);
        let mut rng = StdRng::seed_from_u64(11424);
        let committed = key.commit(Values::Field(&values), &mut rng, true).unwrap();
        let opening = key.open(Values::Field(&values), &committed, &point, &mut rng, true).unwrap();
        let expected = crate::sumcheck::evaluate(values, &point);
        assert!(key.verify(&committed, &point, expected, &opening, true).is_ok());
        let report = crate::profiling::snapshot();
        for name in ["prover.dory_row_commitments", "prover.dory_pairing_commitment",
            "prover.dory_commit_blinding", "prover.dory_opening_evaluation",
            "prover.dory_opening_basis", "prover.dory_matrix_fold",
            "prover.dory_opening_proof", "prover.dory_opening_transcript",
            "prover.dory_bridge_transcript", "prover.dory_evaluation_bridge",
            "verifier.dory_opening_protocol_check", "verifier.dory_opening_transcript",
            "verifier.dory_bridge_transcript", "verifier.dory_evaluation_bridge_check"] {
            assert!(report.operations.get(name).is_some_and(|timing| timing.calls > 0), "missing {name}");
        }
        let attributed = report.prover_s + report.verifier_s + report.setup_s + report.runtime_s;
        let operations: f64 = report.operations.values().map(|timing| timing.seconds).sum();
        assert!((attributed - operations).abs() < 1e-8);
        assert!(attributed <= wall.elapsed().as_secs_f64());
    }

    #[test]
    fn dory_matches_interpreter_coordinate_order_in_both_modes() {
        let mut rng = StdRng::seed_from_u64(4101);
        for n in [0, 1, 3, 4] {
            let key = Key::new(n).unwrap();
            let values = input(n);
            let point = point(n);
            let expected = crate::sumcheck::evaluate(values.clone(), &point);
            for hiding in [false, true] {
                let state = key.commit(Values::Field(&values), &mut rng, hiding).unwrap();
                let proof = key.open(Values::Field(&values), &state, &point, &mut rng, hiding).unwrap();
                let secret = key.verify(&state, &point, expected, &proof, hiding).unwrap();
                assert_eq!(secret.is_some(), hiding);
                if let Some(secret) = secret {
                    assert_eq!(secret.value, expected);
                    assert_eq!(secret.commitment, scalar_commitment(expected, secret.blind));
                }
            }
        }
    }

    #[test]
    fn compact_commitments_equal_field_commitments_and_do_not_expand_witnesses() {
        for n in [3, 12] {
            let key = Key::new(n).unwrap();
            let integers = (0..1u64 << n).map(|i| i % 127).collect::<Vec<_>>();
            let shorts = integers.iter().map(|&i| i as u16).collect::<Vec<_>>();
            let fields = integers.iter().map(|&i| Fr::from(i)).collect::<Vec<_>>();
            let commit = |values| key.commit(values, &mut StdRng::seed_from_u64(4102), true).unwrap();
            let reference = commit(Values::Field(&fields));
            for compact in [Values::U64(&integers), Values::U16(&shorts)] {
                let actual = commit(compact);
                assert_eq!(actual.commitment, reference.commitment);
                assert_eq!(actual.rows, reference.rows);
            }
            let bits = DenseVector::from_packed(vec![n],
                (0..(1usize << n).div_ceil(64)).map(|_| 0x5555_5555_5555_5555u64).map(|w|
                    if n < 6 { w & ((1u64 << (1usize << n)) - 1) } else { w }).collect()).unwrap();
            let fields = (0..1usize << n).map(|i| Fr::from(bits.bit(i))).collect::<Vec<_>>();
            let binary = commit(Values::Binary(&bits));
            let reference = commit(Values::Field(&fields));
            assert_eq!(binary.commitment, reference.commitment);
            assert_eq!(binary.rows, reference.rows);
            let p = point(n);
            let opening = key.open(Values::Binary(&bits), &binary, &p,
                &mut StdRng::seed_from_u64(4103), true).unwrap();
            let expected = crate::sumcheck::evaluate(fields, &p);
            assert!(key.verify(&binary, &p, expected, &opening, true).is_ok());
        }
    }

    #[test]
    fn wrong_points_values_commitments_modes_and_bridge_components_are_rejected() {
        let mut rng = StdRng::seed_from_u64(4104);
        let key = Key::new(3).unwrap();
        let values = input(3);
        let point = point(3);
        let expected = crate::sumcheck::evaluate(values.clone(), &point);
        for hiding in [false, true] {
            let state = key.commit(Values::Field(&values), &mut rng, hiding).unwrap();
            let proof = key.open(Values::Field(&values), &state, &point, &mut rng, hiding).unwrap();
            let mut wrong_point = point.clone();
            wrong_point[0] += Fr::from(1);
            assert!(key.verify(&state, &wrong_point, expected, &proof, hiding).is_err());
            let mut wrong_commitment = state.clone();
            wrong_commitment.commitment = wrong_commitment.commitment + key.prover.ht;
            assert!(key.verify(&wrong_commitment, &point, expected, &proof, hiding).is_err());
            assert!(key.verify(&state, &point, expected, &proof, !hiding).is_err());
            if !hiding {
                assert!(key.verify(&state, &point, expected + Fr::from(1), &proof, false).is_err());
            } else {
                // In hidden mode the evaluation is a commitment, not the
                // ignored clear API placeholder. Each bridge response and
                // public message is independently authenticated.
                for component in 0..6 {
                    let mut bad = proof.clone();
                    let bridge = bad.bridge.as_mut().unwrap();
                    match component {
                        0 => bridge.value_response += Fr::from(1),
                        1 => bridge.dory_blind_response += Fr::from(1),
                        2 => bridge.scalar_blind_response += Fr::from(1),
                        3 => bridge.dory_mask += key.prover.g1_vec[0].0,
                        4 => bridge.scalar_mask += key.prover.g1_vec[0].0,
                        _ => bridge.evaluation_commitment += key.prover.g1_vec[0].0,
                    }
                    assert!(key.verify(&state, &point, expected, &bad, true).is_err());
                }
                let mut bad = proof.clone();
                bad.proof.y_com = Some(ArkG1(bad.proof.y_com.unwrap().0 + key.prover.g1_vec[0].0));
                assert!(key.verify(&state, &point, expected, &bad, true).is_err());
            }
        }
    }

    #[test]
    fn deterministic_keys_cache_roundtrip_and_public_homomorphic_terms_work() {
        let mut rng = StdRng::seed_from_u64(4105);
        let key = Key::new(3).unwrap();
        let repeated = Key::new(3).unwrap();
        assert_eq!(key.id(), repeated.id());
        assert_eq!(key.prover.g1_vec, repeated.prover.g1_vec);
        assert_eq!(key.prover.g2_vec, repeated.prover.g2_vec);
        let values = input(3);
        let state = key.commit(Values::Field(&values), &mut rng, true).unwrap();
        let public = key.public_constant(Fr::from(5)).unwrap();
        let combined = key.combine(&[(&state, Fr::from(2)), (&public, Fr::from(3))]).unwrap();
        let values = values.into_iter().map(|v| v * Fr::from(2) + Fr::from(15)).collect::<Vec<_>>();
        let cached = repeated.state_from_bytes(&combined.to_bytes().unwrap()).unwrap();
        let point = point(3);
        let expected = crate::sumcheck::evaluate(values.clone(), &point);
        let proof = key.open(Values::Field(&values), &cached, &point, &mut rng, true).unwrap();
        let proof = Opening::from_bytes(&proof.to_bytes().unwrap()).unwrap();
        assert!(repeated.verify(&cached, &point, expected, &proof, true).is_ok());
        let mut bytes = combined.to_bytes().unwrap();
        bytes.push(0);
        assert!(key.state_from_bytes(&bytes).is_err());
        assert!(Key::new(4).unwrap().state_from_bytes(&combined.to_bytes().unwrap()).is_err());
        let mut bytes = proof.to_bytes().unwrap();
        bytes.push(0);
        assert!(Opening::from_bytes(&bytes).is_err());
    }
}
