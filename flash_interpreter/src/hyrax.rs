//! Shared rectangular Hyrax layout, hiding state, and opening proof machinery.
use crate::sumcheck::{Claim, bookeeping};
use crate::profiling::{scope, Side};
use ark_bn254::{Fq, Fr, G1Affine, G1Projective};
use ark_crypto_primitives::sponge::{
    CryptographicSponge,
    poseidon::{PoseidonConfig, PoseidonSponge, find_poseidon_ark_and_mds},
};
use ark_ec::{AdditiveGroup, AffineRepr, CurveGroup, VariableBaseMSM};
use ark_ff::{Field, PrimeField};
use ark_poly::evaluations::multivariate::multilinear::DenseMultilinearExtension;
use ark_poly_commit::{
    LabeledCommitment, PolynomialCommitment,
    hyrax::{HyraxCommitment, HyraxPC, HyraxProof, HyraxUniversalParams},
};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize, serialize_to_vec};
use ark_std::{UniformRand, Zero};
use rand::RngCore;
use blake2::{Blake2s256, Digest};
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::time::Instant;

pub mod binary;
pub mod general;

pub type Commitment = LabeledCommitment<HyraxCommitment<G1Affine>>;
pub(crate) type HyraxPCS = HyraxPC<G1Affine, DenseMultilinearExtension<Fr>>;
type Proof = <HyraxPCS as PolynomialCommitment<Fr, DenseMultilinearExtension<Fr>>>::Proof;

/// Both implementations share commitments, hiding state, and opening verification.
pub trait Hyrax {
    type Witness: ?Sized;
    fn commit(&self, witness: &Self::Witness, rng: &mut impl RngCore) -> (Commitment, State);
    fn open(
        &self,
        witness: &Self::Witness,
        committed: &(Commitment, State),
        point: &[Fr],
        rng: &mut impl RngCore,
    ) -> Opening;
    fn verify(&self, commitment: &Commitment, claim: &Claim, opening: &Opening) -> bool;
}

pub struct Opening {
    pub(crate) proof: Proof,
    // Prover-only evaluation opening; neither scalar is sent in hidden mode.
    pub(crate) evaluation_blinding: Fr,
    pub(crate) evaluation_value: Fr,
}

pub struct State {
    pub(crate) randomness: Vec<Fr>,
}

#[cfg(test)]
mod pcs_timing_tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn hyrax_subtimes_cover_commitment_and_opening_crypto_without_double_counting() {
        crate::profiling::reset();
        let wall = Instant::now();
        let key = general::GeneralKey::new(4, 4);
        let values = (0..16u64).map(Fr::from).collect::<Vec<_>>();
        let point = vec![Fr::from(3); 4];
        let mut rng = StdRng::seed_from_u64(11423);
        let committed = key.commit(&values, &mut rng);
        let opening = key.open(&values, &committed, &point, &mut rng);
        let claim = Claim { point, value: crate::sumcheck::evaluate(values, &vec![Fr::from(3); 4]) };
        assert!(key.verify(&committed.0, &claim, &opening));
        let report = crate::profiling::snapshot();
        for name in ["prover.hyrax_row_msm", "prover.hyrax_row_blinding",
            "prover.hyrax_row_normalization", "prover.hyrax_opening_fold",
            "prover.hyrax_opening_basis", "prover.hyrax_opening_mask",
            "prover.hyrax_opening_response", "prover.hyrax_opening_transcript",
            "verifier.hyrax_opening_basis", "verifier.hyrax_opening_transcript",
            "verifier.hyrax_opening_scalar_check", "verifier.hyrax_opening_msm_check"] {
            assert!(report.operations.get(name).is_some_and(|timing| timing.calls > 0), "missing {name}");
        }
        let attributed = report.prover_s + report.verifier_s + report.setup_s + report.runtime_s;
        let operations: f64 = report.operations.values().map(|timing| timing.seconds).sum();
        assert!((attributed - operations).abs() < 1e-8);
        assert!(attributed <= wall.elapsed().as_secs_f64());
    }
}

/// Prover cache encoding. Contains secret row blinds; never a wire message.
pub(crate) fn state_to_bytes(state: &(Commitment, State)) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    state.0.commitment().serialize_compressed(&mut bytes).map_err(|e| e.to_string())?;
    state.1.randomness.serialize_compressed(&mut bytes).map_err(|e| e.to_string())?;
    Ok(bytes)
}

pub(crate) fn state_from_bytes(mut bytes: &[u8], rows: usize) -> Result<(Commitment, State), String> {
    let commitment = HyraxCommitment::<G1Affine>::deserialize_compressed(&mut bytes).map_err(|e| e.to_string())?;
    let randomness = Vec::<Fr>::deserialize_compressed(&mut bytes).map_err(|e| e.to_string())?;
    if !bytes.is_empty() || commitment.row_coms.len() != rows || randomness.len() != rows {
        return Err("cached Hyrax state has incompatible dimensions".into());
    }
    Ok((LabeledCommitment::new("cached".into(), commitment, Some(1)), State { randomness }))
}

impl Opening {
    pub(crate) fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let mut bytes = Vec::new();
        self.proof.serialize_compressed(&mut bytes).map_err(|e| e.to_string())?;
        self.evaluation_blinding.serialize_compressed(&mut bytes).map_err(|e| e.to_string())?;
        self.evaluation_value.serialize_compressed(&mut bytes).map_err(|e| e.to_string())?;
        Ok(bytes)
    }
    pub(crate) fn from_bytes(mut bytes: &[u8]) -> Result<Self, String> {
        let proof = Proof::deserialize_compressed(&mut bytes).map_err(|e| e.to_string())?;
        let evaluation_blinding = Fr::deserialize_compressed(&mut bytes).map_err(|e| e.to_string())?;
        let evaluation_value = Fr::deserialize_compressed(&mut bytes).map_err(|e| e.to_string())?;
        if !bytes.is_empty() || proof.len() != 1 { return Err("invalid cached Hyrax opening".into()); }
        Ok(Self { proof, evaluation_blinding, evaluation_value })
    }
}

/// Nonidentity curve point for synthetic workload data, not a commitment to a
/// witness. Sampling is kept outside the reported synthetic verification time.
pub(crate) fn synthetic_point(rng: &mut impl RngCore) -> G1Affine {
    loop {
        let mut bytes = [0u8; 32];
        rng.fill_bytes(&mut bytes);
        if let Some(point) = G1Affine::from_random_bytes(&bytes) {
            let point = point.mul_by_cofactor_to_group().into_affine();
            if !point.is_zero() { return point; }
        }
    }
}

#[cfg(test)]
mod synthetic_tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn synthetic_opening_is_shape_correct_but_not_accepted() {
        let mut rng = rand::rngs::StdRng::from_seed([31; 32]);
        let key = Key::new(6, 8);
        let committed = key.synthetic_commitment(&mut rng);
        let opening = key.synthetic_opening(&mut rng);
        let point = vec![Fr::from(2); 6];
        assert_eq!(committed.0.commitment().row_coms.len(), 8);
        assert_eq!(opening.proof[0].z.len(), 8);
        assert!(committed.0.commitment().row_coms.iter().all(|p| !p.is_zero()));
        assert!(!key.verify_hidden(&committed.0, &point, &opening.proof));
        assert!(!key.verify_hidden_synthetic(&committed.0, &point, &opening.proof));
        let (valid, timing) = key.verify_hidden_synthetic_profiled(&committed.0, &point, &opening.proof);
        assert!(!valid);
        // Rejected equations still execute the expensive transcript and MSMs.
        assert!(timing.transcript_s > 0.0);
        assert!(timing.msm_s > 0.0);
        assert!(timing.transcript_s + timing.msm_s <= timing.total_s);
    }

    #[test]
    fn real_opening_remains_valid_in_check_all_mode() {
        let mut rng = rand::rngs::StdRng::from_seed([31; 32]);
        let key = general::GeneralKey::new(3, 2);
        let witness = (0..8).map(Fr::from).collect::<Vec<_>>();
        let committed = key.commit(&witness, &mut rng);
        let point = vec![Fr::from(2); 3];
        let opening = key.open(&witness, &committed, &point, &mut rng);
        assert!(key.0.verify_hidden(&committed.0, &point, &opening.proof));
        assert!(key.0.verify_hidden_synthetic(&committed.0, &point, &opening.proof));
        assert!(key.0.verify_hidden_synthetic_profiled(&committed.0, &point, &opening.proof).0);
    }

    #[test]
    fn malformed_opening_profiles_no_unexecuted_crypto_work() {
        let mut rng = rand::rngs::StdRng::from_seed([37; 32]);
        let key = Key::new(6, 8);
        let committed = key.synthetic_commitment(&mut rng);
        let mut opening = key.synthetic_opening(&mut rng);
        opening.proof[0].z.pop();
        let (valid, timing) = key.verify_hidden_synthetic_profiled(
            &committed.0, &vec![Fr::from(2); 6], &opening.proof);
        assert!(!valid);
        assert_eq!(timing.transcript_s, 0.0);
        assert_eq!(timing.msm_s, 0.0);
    }
}

#[cfg(test)]
mod transcript_cache_tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};
    use rayon::prelude::*;

    fn challenge(mut sponge: PoseidonSponge<Fr>) -> Vec<Fr> {
        sponge.squeeze_field_elements(3)
    }

    #[test]
    fn cached_transcripts_match_uncached_for_rectangular_layouts_and_points() {
        let mut rng = StdRng::seed_from_u64(723);
        for (vars, rows) in [(0, 1), (6, 1), (6, 4), (6, 8), (6, 32), (6, 64)] {
            let key = Key::new(vars, rows);
            let committed = key.synthetic_commitment(&mut rng);
            for _ in 0..3 {
                let point = (0..vars).map(|_| Fr::rand(&mut rng)).collect::<Vec<_>>();
                assert_eq!(challenge(key.single_transcript(&committed.0, &point)),
                           challenge(key.verifier_transcript(&committed.0, &point)));
            }
            let cache = key.verifier_transcripts.lock().unwrap();
            assert_eq!(cache.entries.len(), 1);
            assert!(cache.entries.values().next().unwrap().prefix.get().is_some());
        }
    }

    #[test]
    fn prover_does_not_prewarm_verifier_and_cached_checks_reject_changed_inputs() {
        let mut rng = StdRng::seed_from_u64(724);
        let key = general::GeneralKey::new(6, 8);
        let witness = (0..64).map(Fr::from).collect::<Vec<_>>();
        let mut committed = key.commit(&witness, &mut rng);
        let point = vec![Fr::from(2); 6];
        let opening = key.open(&witness, &committed, &point, &mut rng);
        assert!(key.0.verifier_transcripts.lock().unwrap().entries.is_empty());

        let (valid, cold) = key.0.verify_hidden_synthetic_profiled(&committed.0, &point, &opening.proof);
        assert!(valid);
        assert!(cold.transcript_s > 0.0);
        assert!(cold.transcript_s + cold.msm_s <= cold.total_s);
        assert_eq!(key.0.verifier_transcripts.lock().unwrap().entries.len(), 1);
        assert!(key.0.verify_hidden(&committed.0, &point, &opening.proof));
        let mut changed_point = point.clone();
        changed_point[0] += Fr::from(1);
        assert!(!key.0.verify_hidden(&committed.0, &changed_point, &opening.proof));
        let mut changed_proof = opening.proof.clone();
        changed_proof[0].z[0] += Fr::from(1);
        assert!(!key.0.verify_hidden(&committed.0, &point, &changed_proof));

        // Replace a commitment at the same address: pointer-keyed caches would
        // incorrectly reuse the old transcript prefix here.
        let mut changed_rows = committed.0.commitment().row_coms.clone();
        changed_rows[0] = synthetic_point(&mut rng);
        committed.0 = LabeledCommitment::new("changed".into(),
            HyraxCommitment { row_coms: changed_rows }, Some(1));
        assert_eq!(challenge(key.0.single_transcript(&committed.0, &point)),
                   challenge(key.0.verifier_transcript(&committed.0, &point)));
        assert!(!key.0.verify_hidden(&committed.0, &point, &opening.proof));
        assert_eq!(key.0.verifier_transcripts.lock().unwrap().entries.len(), 2);

        let other_key = Key::new(6, 8);
        assert!(other_key.verifier_transcripts.lock().unwrap().entries.is_empty());
        assert_eq!(challenge(other_key.single_transcript(&committed.0, &point)),
                   challenge(other_key.verifier_transcript(&committed.0, &point)));
    }

    #[test]
    fn parallel_verifiers_share_one_prefix_and_eviction_preserves_transcripts() {
        let mut rng = StdRng::seed_from_u64(725);
        let key = Key::new(6, 8);
        let first = key.synthetic_commitment(&mut rng);
        let point = vec![Fr::from(2); 6];
        let expected = challenge(key.single_transcript(&first.0, &point));
        rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap().install(|| {
            let outputs = (0..12).into_par_iter()
                .map(|_| challenge(key.verifier_transcript(&first.0, &point)))
                .collect::<Vec<_>>();
            assert!(outputs.iter().all(|output| output == &expected));
        });
        assert_eq!(key.verifier_transcripts.lock().unwrap().entries.len(), 1);
        for _ in 0..32 {
            let commitment = key.synthetic_commitment(&mut rng);
            assert_eq!(challenge(key.single_transcript(&commitment.0, &point)),
                       challenge(key.verifier_transcript(&commitment.0, &point)));
        }
        {
            let cache = key.verifier_transcripts.lock().unwrap();
            assert_eq!(cache.entries.len(), 32);
            assert!(!cache.entries.contains_key(first.0.commitment().row_coms.as_slice()));
        }
        assert_eq!(challenge(key.verifier_transcript(&first.0, &point)), expected);
        assert_eq!(key.verifier_transcripts.lock().unwrap().entries.len(), 32);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    pub(crate) num_vars: usize,
    pub(crate) row_vars: usize,
    pub(crate) col_vars: usize,
}

impl Layout {
    pub(crate) fn rectangular(num_vars: usize, rows: usize) -> Self {
        assert!(num_vars < usize::BITS as usize && rows.is_power_of_two());
        let row_vars = rows.ilog2() as usize;
        assert!(row_vars <= num_vars, "more rows than vector entries");
        Self {
            num_vars,
            row_vars,
            col_vars: num_vars - row_vars,
        }
    }

    pub(crate) fn rows(self) -> usize {
        1 << self.row_vars
    }
    pub(crate) fn cols(self) -> usize {
        1 << self.col_vars
    }
}

pub(crate) struct Key {
    pub(crate) key: HyraxUniversalParams<G1Affine>,
    pub(crate) sponge: PoseidonSponge<Fr>,
    pub(crate) layout: Layout,
    // The prover never fills this cache: a verifier pays for each prefix at
    // least once. Full row contents, rather than addresses or a digest alone,
    // bind every entry to the exact immutable snapshot that was absorbed.
    verifier_transcripts: Mutex<VerifierTranscripts>,
}

#[derive(Default)]
struct VerifierTranscripts {
    entries: HashMap<Vec<G1Affine>, CachedTranscript>,
    clock: u64,
}

struct CachedTranscript {
    prefix: Arc<OnceLock<PoseidonSponge<Fr>>>,
    used: u64,
}

impl VerifierTranscripts {
    fn prefix(&mut self, rows: &[G1Affine]) -> Arc<OnceLock<PoseidonSponge<Fr>>> {
        self.clock += 1;
        if let Some(cached) = self.entries.get_mut(rows) {
            cached.used = self.clock;
            return Arc::clone(&cached.prefix);
        }
        // A long interpreter run may encounter many commitments with one key.
        // Eviction changes only performance; existing workers retain their Arc.
        // Bound row snapshots to 32 entries per key instead of retaining every
        // commitment encountered for the whole lifetime of the interpreter.
        if self.entries.len() == 32 {
            let oldest = self.entries.values().map(|entry| entry.used).min().unwrap();
            self.entries.retain(|_, entry| entry.used != oldest);
        }
        let prefix = Arc::new(OnceLock::new());
        self.entries.insert(rows.to_vec(), CachedTranscript {
            prefix: Arc::clone(&prefix), used: self.clock,
        });
        prefix
    }
}

/// Nested wall-clock measurements for one synthetic opening verification.
/// Transcript and MSM equation time are subsets of total_s, not extra phases.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SyntheticVerificationTiming {
    pub(crate) total_s: f64,
    pub(crate) transcript_s: f64,
    pub(crate) msm_s: f64,
}

impl Key {
    /// Shape-correct public rows without generating or committing a witness.
    pub(crate) fn synthetic_commitment(&self, rng: &mut impl RngCore) -> (Commitment, State) {
        (LabeledCommitment::new("synthetic".into(), HyraxCommitment {
            row_coms: (0..self.layout.rows()).map(|_| synthetic_point(rng)).collect(),
        }, Some(1)), State { randomness: vec![Fr::zero(); self.layout.rows()] })
    }

    /// Shape-correct fake wire messages. They are deliberately not valid proofs.
    pub(crate) fn synthetic_opening(&self, rng: &mut impl RngCore) -> Opening {
        Opening {
            proof: vec![HyraxProof {
                com_eval: synthetic_point(rng),
                com_d: synthetic_point(rng),
                com_b: synthetic_point(rng),
                z: (0..self.layout.cols()).map(|_| Fr::rand(&mut *rng)).collect(),
                z_d: Fr::rand(&mut *rng),
                z_b: Fr::rand(&mut *rng),
            }],
            evaluation_blinding: Fr::rand(&mut *rng),
            evaluation_value: Fr::rand(&mut *rng),
        }
    }

    /// Generators are hashed to the curve by arkworks, so every party derives
    /// the same transparent key; no randomness or trusted setup is involved.
    pub(crate) fn new(num_vars: usize, rows: usize) -> Self {
        let _timing = scope(Side::Setup, "hyrax_setup");
        let layout = Layout::rectangular(num_vars, rows);
        // arkworks supplies column generators; custom routines handle rectangular layouts.
        let generators = scope(Side::Setup, "hyrax_setup_generators");
        let mut key = HyraxPCS::setup(0, Some(2 * layout.col_vars), &mut ark_std::test_rng()).unwrap();
        // arkworks chooses h immediately after the column bases. That collides
        // with a value base in a wider layout; use one separate hiding domain.
        key.h = *BLINDING_BASE;
        drop(generators);
        // Every opening transcript starts by absorbing the key; do that once.
        let _transcript = scope(Side::Setup, "hyrax_setup_transcript");
        let mut sponge = PoseidonSponge::new(&POSEIDON);
        sponge.absorb(&serialize_to_vec!(key).unwrap());
        Self {
            key,
            sponge,
            layout,
            verifier_transcripts: Mutex::new(VerifierTranscripts::default()),
        }
    }

    pub(crate) fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let mut bytes = Vec::new();
        (self.layout.num_vars as u64)
            .serialize_compressed(&mut bytes)
            .map_err(|e| e.to_string())?;
        (self.layout.rows() as u64)
            .serialize_compressed(&mut bytes)
            .map_err(|e| e.to_string())?;
        self.key
            .serialize_compressed(&mut bytes)
            .map_err(|e| e.to_string())?;
        self.sponge
            .parameters
            .serialize_compressed(&mut bytes)
            .map_err(|e| e.to_string())?;
        Ok(bytes)
    }

    /// Imported keys must equal the transparent key for their layout, so a
    /// setup file cannot substitute generators or transcript parameters.
    pub(crate) fn from_bytes(mut bytes: &[u8]) -> Result<Self, String> {
        let encoded = bytes;
        let num_vars = u64::deserialize_compressed(&mut bytes).map_err(|e| e.to_string())?;
        let rows = u64::deserialize_compressed(&mut bytes).map_err(|e| e.to_string())?;
        let num_vars = usize::try_from(num_vars).map_err(|_| "setup dimension overflow")?;
        let rows = usize::try_from(rows).map_err(|_| "setup row count overflow")?;
        if num_vars >= usize::BITS as usize
            || !rows.is_power_of_two()
            || rows.ilog2() as usize > num_vars
        {
            return Err("invalid setup dimensions".into());
        }
        let key = Self::new(num_vars, rows);
        if key.to_bytes()? != encoded {
            return Err("setup key differs from the transparent generators and sponge".into());
        }
        Ok(key)
    }

    pub(crate) fn state(&self, rng: &mut impl RngCore) -> State {
        let _timing = scope(Side::Prover, "hyrax_commit_randomness");
        State {
            randomness: (0..self.layout.rows())
                .map(|_| Fr::rand(&mut *rng))
                .collect(),
        }
    }

    pub(crate) fn point(&self, point: &[Fr]) -> Vec<Fr> {
        assert_eq!(point.len(), self.layout.num_vars);
        point.iter().rev().copied().collect()
    }

    pub(crate) fn tensors(&self, ark_point: &[Fr]) -> (Vec<Fr>, Vec<Fr>) {
        let msb: Vec<_> = ark_point.iter().rev().copied().collect();
        let (upper, lower) = msb.split_at(self.layout.col_vars);
        (bookeeping(lower), bookeeping(upper))
    }

    pub(crate) fn prove_fold(
        &self,
        lt: &[Fr],
        blind: Fr,
        r: &[Fr],
        mut sponge: PoseidonSponge<Fr>,
        rng: &mut impl RngCore,
    ) -> Opening {
        let _response = scope(Side::Prover, "hyrax_opening_response");
        let dim = self.key.com_key.len();
        let evaluation = scope(Side::Prover, "hyrax_evaluation_commitment");
        let evaluation_blinding = Fr::rand(rng);
        let evaluation_value = dot(lt, r);
        let com_eval =
            (self.key.com_key[0] * evaluation_value + self.key.h * evaluation_blinding).into_affine();
        drop(evaluation);
        let masks = scope(Side::Prover, "hyrax_opening_mask");
        let d: Vec<_> = (0..dim).map(|_| Fr::rand(rng)).collect();
        let r_d = Fr::rand(rng);
        // Opening masks are arbitrary field elements, so the standard Hyrax
        // opening still uses an MSM. The binary commitment above never does.
        let com_d =
            (G1Projective::msm(&self.key.com_key, &d).unwrap() + self.key.h * r_d).into_affine();
        let r_b = Fr::rand(rng);
        let com_b = (self.key.com_key[0] * dot(r, &d) + self.key.h * r_b).into_affine();
        drop(masks);
        let c = {
            let _transcript = scope(Side::Prover, "hyrax_opening_transcript");
            proof_challenge(&mut sponge, com_eval, com_d, com_b)
        };
        let proof = HyraxProof {
            com_eval,
            com_d,
            com_b,
            z: d.iter().zip(lt).map(|(d, t)| *d + c * t).collect(),
            z_d: c * blind + r_d,
            z_b: c * evaluation_blinding + r_b,
        };
        Opening {
            proof: vec![proof],
            evaluation_blinding,
            evaluation_value,
        }
    }

    fn verify_opening(
        &self,
        messages: &Proof,
        expected: Option<G1Affine>,
        r: &[Fr],
        mut sponge: PoseidonSponge<Fr>,
        row_bases: &[G1Affine],
        mut row_scalars: Vec<Fr>,
        check_all: bool,
        mut timing: Option<&mut SyntheticVerificationTiming>,
    ) -> bool {
        let _check = scope(Side::Verifier, "hyrax_opening_scalar_check");
        let proof = &messages[0];
        let mut valid = true;
        if let Some(expected) = expected {
            if expected != proof.com_eval {
                if !check_all { return false; }
                valid = false;
            }
        }
        let started = timing.as_ref().map(|_| Instant::now());
        let c = {
            let _transcript = scope(Side::Verifier, "hyrax_opening_transcript");
            proof_challenge(&mut sponge, proof.com_eval, proof.com_d, proof.com_b)
        };
        if let Some(started) = started {
            timing.as_mut().unwrap().transcript_s += started.elapsed().as_secs_f64();
        }
        if self.key.com_key[0] * dot(r, &proof.z) + self.key.h * proof.z_b
            != proof.com_eval * c + proof.com_b
        {
            if !check_all { return false; }
            valid = false;
        }
        row_scalars.iter_mut().for_each(|s| *s *= c);
        let started = timing.as_ref().map(|_| Instant::now());
        let final_valid = {
            let _msm = scope(Side::Verifier, "hyrax_opening_msm_check");
            G1Projective::msm(&self.key.com_key, &proof.z).unwrap() + self.key.h * proof.z_d
                == G1Projective::msm(row_bases, &row_scalars).unwrap() + proof.com_d
        };
        if let Some(started) = started {
            timing.as_mut().unwrap().msm_s += started.elapsed().as_secs_f64();
        }
        valid & final_valid
    }

    /// Shared opening tail: `fold` combines each column's rows with weights `l`.
    pub(crate) fn open_with(
        &self,
        committed: &(Commitment, State),
        point: &[Fr],
        fold: impl FnOnce(&[Fr]) -> Vec<Fr>,
        rng: &mut impl RngCore,
    ) -> Opening {
        let _opening = scope(Side::Prover, "hyrax_opening_prepare");
        assert_eq!(committed.1.randomness.len(), self.layout.rows());
        let basis = scope(Side::Prover, "hyrax_opening_basis");
        let point = self.point(point);
        let (l, r) = self.tensors(&point);
        drop(basis);
        let folding = scope(Side::Prover, "hyrax_opening_fold");
        let folded = fold(&l);
        let folded_blind = dot(&l, &committed.1.randomness);
        drop(folding);
        self.prove_fold(
            &folded,
            folded_blind,
            &r,
            self.single_transcript(&committed.0, &point),
            rng,
        )
    }

    pub(crate) fn single_transcript(
        &self,
        commitment: &Commitment,
        point: &[Fr],
    ) -> PoseidonSponge<Fr> {
        let _timing = scope(Side::Prover, "hyrax_opening_transcript");
        // Retain arkworks-compatible transcripts for the original square layout.
        // The serialized key/commitment lengths also bind columns/rows.
        let mut sponge = self.sponge.clone();
        sponge.absorb(&serialize_to_vec!(commitment.commitment().row_coms).unwrap());
        sponge.absorb(&point.to_vec());
        sponge
    }

    /// Keep exactly the original transcript, but absorb a commitment's rows
    /// only once per verifier cache entry. The first verifier call pays for
    /// lookup, snapshot allocation, serialization, and Poseidon absorption.
    /// No prover operation can populate this cache.
    fn verifier_transcript(&self, commitment: &Commitment, point: &[Fr]) -> PoseidonSponge<Fr> {
        let _timing = scope(Side::Verifier, "hyrax_opening_transcript");
        let rows = &commitment.commitment().row_coms;
        let prefix = self.verifier_transcripts.lock().unwrap().prefix(rows);
        // Do not hold the map lock while hashing. Different commitments can
        // prepare concurrently; the same commitment is prepared only once.
        let mut sponge = prefix.get_or_init(|| {
            let mut sponge = self.sponge.clone();
            sponge.absorb(&serialize_to_vec!(*rows).unwrap());
            sponge
        }).clone();
        sponge.absorb(&point.to_vec());
        sponge
    }

    pub(crate) fn verify(&self, commitment: &Commitment, claim: &Claim, opening: &Opening) -> bool {
        let _opening = scope(Side::Verifier, "hyrax_opening_check");
        let dim = self.key.com_key.len();
        if claim.point.len() != self.layout.num_vars
            || commitment.commitment().row_coms.len() != self.layout.rows()
            || opening.proof.len() != 1
            || opening.proof[0].z.len() != dim
        {
            return false;
        }
        let basis = scope(Side::Verifier, "hyrax_opening_basis");
        let point = self.point(&claim.point);
        let (l, r) = self.tensors(&point);
        drop(basis);
        self.verify_opening(
            &opening.proof,
            Some((self.key.com_key[0] * claim.value + self.key.h * opening.evaluation_blinding).into_affine()),
            &r,
            self.verifier_transcript(commitment, &point),
            &commitment.commitment().row_coms,
            l,
            false,
            None,
        )
    }

    pub(crate) fn verify_hidden(&self, commitment: &Commitment, point: &[Fr], messages: &Proof) -> bool {
        self.verify_hidden_with_mode(commitment, point, messages, false, None)
    }

    /// Benchmark-only: evaluate every equation even after an invalid equation.
    /// Shape validation is still enforced and the actual acceptance is returned.
    pub(crate) fn verify_hidden_synthetic(&self, commitment: &Commitment, point: &[Fr], messages: &Proof) -> bool {
        self.verify_hidden_with_mode(commitment, point, messages, true, None)
    }

    /// Profile the complete check, including serial transcript absorption and
    /// the two large MSMs, without timing fake data or key construction.
    pub(crate) fn verify_hidden_synthetic_profiled(
        &self, commitment: &Commitment, point: &[Fr], messages: &Proof,
    ) -> (bool, SyntheticVerificationTiming) {
        let started = Instant::now();
        let mut timing = SyntheticVerificationTiming::default();
        let valid = self.verify_hidden_with_mode(commitment, point, messages, true, Some(&mut timing));
        timing.total_s = started.elapsed().as_secs_f64();
        (valid, timing)
    }

    fn verify_hidden_with_mode(&self, commitment: &Commitment, point: &[Fr], messages: &Proof,
                               check_all: bool, mut timing: Option<&mut SyntheticVerificationTiming>) -> bool {
        let _opening = scope(Side::Verifier, "hyrax_opening_check");
        if point.len() != self.layout.num_vars
            || commitment.commitment().row_coms.len() != self.layout.rows()
            || messages.len() != 1
            || messages[0].z.len() != self.key.com_key.len() {
            return false;
        }
        let basis = scope(Side::Verifier, "hyrax_opening_basis");
        let point = self.point(point);
        let (l, r) = self.tensors(&point);
        drop(basis);
        let started = timing.as_ref().map(|_| Instant::now());
        let sponge = self.verifier_transcript(commitment, &point);
        if let Some(started) = started {
            timing.as_mut().unwrap().transcript_s += started.elapsed().as_secs_f64();
        }
        self.verify_opening(messages, None, &r, sponge,
            &commitment.commitment().row_coms, l, check_all, timing)
    }
}

static BLINDING_BASE: LazyLock<G1Affine> = LazyLock::new(|| {
    for nonce in 0u64.. {
        let bytes = Blake2s256::digest([b"zk_graphs.hyrax.h.v1".as_slice(), &nonce.to_le_bytes()].concat());
        if let Some(point) = G1Affine::from_random_bytes(&bytes) {
            let point = point.mul_by_cofactor_to_group();
            if !point.is_zero() {
                return point.into_affine();
            }
        }
    }
    unreachable!()
});

/// Pippenger over the occupied low bits of small unsigned scalars, for many
/// rows sharing one base vector. arkworks always scans all 254 bits, which
/// dominates for integer witnesses. Each column adds its base into one bucket
/// per (row, window), so a column is a conflict-free batch of affine additions
/// sharing a single inversion.
pub(crate) fn msm_small_rows(bases: &[G1Affine], rows: &[Vec<u64>]) -> Vec<G1Projective> {
    let occupied = rows.iter().flatten().fold(0, |a, &s| a | s);
    let bits = (u64::BITS - occupied.leading_zeros()) as usize;
    if bits == 0 {
        return vec![G1Projective::zero(); rows.len()];
    }
    // Per window: one batched affine addition per base, then about 2^(c+1)
    // projective additions (roughly twice as costly) to aggregate buckets.
    let n = bases.len();
    let c = (1..=bits.min(16))
        .min_by_key(|&c| bits.div_ceil(c) * (n + (4 << c)))
        .unwrap();
    let (windows, buckets) = (bits.div_ceil(c), (1usize << c) - 1);
    let mask = (1 << c) - 1;
    let mut sums = vec![G1Affine::zero(); rows.len() * windows * buckets];
    let (mut adds, mut scratch) = (Vec::with_capacity(rows.len() * windows), Vec::new());
    for (column, base) in bases.iter().enumerate() {
        adds.clear();
        for (row, scalars) in rows.iter().enumerate() {
            let scalar = scalars[column];
            for window in 0..windows {
                let digit = (scalar >> (window * c)) as usize & mask;
                if digit != 0 {
                    adds.push(((row * windows + window) * buckets + digit - 1, *base));
                }
            }
        }
        batch_add(&mut sums, &adds, &mut scratch);
    }
    sums.chunks_exact(windows * buckets)
        .map(|row| {
            let mut total = G1Projective::zero();
            for window in row.chunks_exact(buckets).rev() {
                for _ in 0..c {
                    total.double_in_place();
                }
                let mut running = G1Projective::zero();
                for bucket in window.iter().rev() {
                    running += bucket;
                    total += running;
                }
            }
            total
        })
        .collect()
}

pub(crate) fn msm_small(bases: &[G1Affine], scalars: &[u64]) -> G1Projective {
    msm_small_rows(bases, &[scalars.to_vec()])[0]
}

pub(crate) struct Addition {
    index: usize,
    x: Fq,
    numerator: Fq,
    denominator: Fq,
    product: Fq,
}

/// Add each point into its accumulator in affine form, sharing one inversion.
/// Indices must be distinct within a batch.
pub(crate) fn batch_add(
    sums: &mut [G1Affine],
    adds: &[(usize, G1Affine)],
    pending: &mut Vec<Addition>,
) {
    pending.clear();
    for &(index, q) in adds {
        let p = &mut sums[index];
        if q.is_zero() {
            continue;
        }
        if p.is_zero() {
            *p = q;
            continue;
        }
        let (numerator, denominator) = if p.x == q.x {
            if p.y != q.y || p.y.is_zero() {
                *p = G1Affine::zero();
                continue;
            }
            // Doubling, with a = 0 for BN254.
            let x2 = p.x.square();
            (x2 + x2 + x2, p.y + p.y)
        } else {
            (q.y - p.y, q.x - p.x)
        };
        // Only nonzero denominators enter the product.
        let product = pending
            .last()
            .map_or(denominator, |last| last.product * denominator);
        pending.push(Addition {
            index,
            x: q.x,
            numerator,
            denominator,
            product,
        });
    }
    let Some(last) = pending.last() else { return };
    let mut inverse = last.product.inverse().unwrap();
    // k denominators: one inversion and exactly 3(k-1) multiplications.
    for i in (0..pending.len()).rev() {
        let entry = &pending[i];
        let denominator_inverse = if i == 0 {
            inverse
        } else {
            let value = pending[i - 1].product * inverse;
            inverse *= entry.denominator;
            value
        };
        let p = &mut sums[entry.index];
        let slope = entry.numerator * denominator_inverse;
        let x = slope.square() - p.x - entry.x;
        let y = slope * (p.x - x) - p.y;
        *p = G1Affine::new_unchecked(x, y);
    }
}

pub(crate) fn dot(a: &[Fr], b: &[Fr]) -> Fr {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| *a * b).sum()
}

fn proof_challenge(
    sponge: &mut PoseidonSponge<Fr>,
    eval: G1Affine,
    d: G1Affine,
    b: G1Affine,
) -> Fr {
    sponge.absorb(&serialize_to_vec!(eval).unwrap());
    sponge.absorb(&serialize_to_vec!(d).unwrap());
    sponge.absorb(&serialize_to_vec!(b).unwrap());
    sponge.squeeze_field_elements(1)[0]
}

/// Poseidon over BN254 with x^5 S-boxes, 8 full and 57 partial rounds at
/// width 3 (rate 2), and round constants/MDS from the reference Grain LFSR.
static POSEIDON: LazyLock<PoseidonConfig<Fr>> = LazyLock::new(|| {
    let (full_rounds, partial_rounds) = (8, 57);
    let (ark, mds) = find_poseidon_ark_and_mds::<Fr>(
        Fr::MODULUS_BIT_SIZE as u64,
        2,
        full_rounds,
        partial_rounds,
        0,
    );
    PoseidonConfig::new(
        full_rounds as usize,
        partial_rounds as usize,
        5,
        mds,
        ark,
        2,
        1,
    )
});
