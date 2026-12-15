//! General field-valued Hyrax: parallel row MSMs and shared opening proofs.
use super::{Commitment, Hyrax, Key, Opening, State, dot};
use crate::sumcheck::Claim;
use crate::profiling::{scope, Side};
use ark_bn254::{Fr, G1Projective};
use ark_ec::{CurveGroup, VariableBaseMSM};
use ark_poly_commit::{LabeledCommitment, hyrax::HyraxCommitment};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::{One, Zero};
use rand::RngCore;
use rayon::prelude::*;

pub struct GeneralKey(pub(crate) Key);

impl GeneralKey {
    pub fn new(num_vars: usize, rows: usize) -> Self {
        Self(Key::new(num_vars, rows))
    }

    pub fn num_vars(&self) -> usize {
        self.0.layout.num_vars
    }

    pub fn rows(&self) -> usize {
        self.0.layout.rows()
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        self.0.to_bytes()
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        Key::from_bytes(bytes).map(Self)
    }

    pub fn commitment_bytes(commitment: &Commitment) -> Result<Vec<u8>, String> {
        let mut bytes = Vec::new();
        commitment
            .commitment()
            .serialize_compressed(&mut bytes)
            .map_err(|e| e.to_string())?;
        Ok(bytes)
    }

    pub fn public_state_from_bytes(&self, mut bytes: &[u8]) -> Result<(Commitment, State), String> {
        let commitment = HyraxCommitment::<ark_bn254::G1Affine>::deserialize_compressed(&mut bytes)
            .map_err(|e| e.to_string())?;
        if !bytes.is_empty() || commitment.row_coms.len() != self.rows() {
            return Err("public commitment has an invalid row count or trailing data".into());
        }
        Ok((
            LabeledCommitment::new("public".into(), commitment, Some(1)),
            State {
                randomness: vec![Fr::zero(); self.rows()],
            },
        ))
    }

    fn dense_points(&self, values: &[Fr]) -> Vec<G1Projective> {
        let _timing = scope(Side::Prover, "hyrax_row_msm");
        let key = &self.0;
        assert_eq!(values.len(), 1 << key.layout.num_vars);
        (0..key.layout.rows())
            .into_par_iter()
            .map(|row| {
                let scalars: Vec<_> = (0..key.layout.cols())
                    .map(|col| values[col * key.layout.rows() + row])
                    .collect();
                G1Projective::msm(&key.key.com_key, &scalars).unwrap()
            })
            .collect()
    }

    fn commit_points(&self, mut sums: Vec<G1Projective>, state: State) -> (Commitment, State) {
        let hiding = scope(Side::Prover, "hyrax_row_blinding");
        sums.par_iter_mut()
            .zip(&state.randomness)
            .for_each(|(sum, &blind)| {
                if !blind.is_zero() {
                    *sum += self.0.key.h * blind;
                }
            });
        drop(hiding);
        let _normalization = scope(Side::Prover, "hyrax_row_normalization");
        (
            LabeledCommitment::new(
                "field".into(),
                HyraxCommitment {
                    row_coms: G1Projective::normalize_batch(&sums),
                },
                Some(1),
            ),
            state,
        )
    }

    /// A public setup table needs no row blinding; generate it once and reuse it.
    pub fn commit_unblinded(&self, values: &[Fr]) -> (Commitment, State) {
        self.commit_points(
            self.dense_points(values),
            State {
                randomness: vec![Fr::zero(); self.rows()],
            },
        )
    }

    /// Small unsigned entries use a bit-limited MSM and are never widened to a
    /// stored field table.
    pub fn commit_small<T: Copy + Into<u64> + Sync>(
        &self,
        values: &[T],
        rng: &mut impl RngCore,
    ) -> (Commitment, State) {
        self.commit_points(self.small_points(values), self.0.state(rng))
    }

    pub(crate) fn commit_small_unblinded<T: Copy + Into<u64> + Sync>(
        &self, values: &[T],
    ) -> (Commitment, State) {
        self.commit_points(self.small_points(values), State { randomness: vec![Fr::zero(); self.rows()] })
    }

    fn small_points<T: Copy + Into<u64> + Sync>(&self, values: &[T]) -> Vec<G1Projective> {
        let _timing = scope(Side::Prover, "hyrax_row_msm");
        let key = &self.0;
        assert_eq!(values.len(), 1 << key.layout.num_vars);
        let rows = key.layout.rows();
        // Enough row chunks for every worker; each chunk shares its inversions.
        let chunk = rows.div_ceil(2 * rayon::current_num_threads()).clamp(1, 64);
        (0..rows)
            .collect::<Vec<_>>()
            .par_chunks(chunk)
            .flat_map_iter(|chunk| {
                let scalars: Vec<Vec<u64>> = chunk
                    .iter()
                    .map(|&row| {
                        (0..key.layout.cols())
                            .map(|col| values[col * rows + row].into())
                            .collect()
                    })
                    .collect();
                super::msm_small_rows(&key.key.com_key, &scalars)
            })
            .collect()
    }

    pub fn open_small<T: Copy + Into<u64> + Sync>(
        &self,
        values: &[T],
        committed: &(Commitment, State),
        point: &[Fr],
        rng: &mut impl RngCore,
    ) -> Opening {
        assert_eq!(values.len(), 1 << self.0.layout.num_vars);
        let fold = |l: &[Fr]| {
            values
                .par_chunks_exact(l.len())
                .map(|column| {
                    column
                        .iter()
                        .zip(l)
                        .map(|(&v, &l)| l * Fr::from(v.into()))
                        .sum()
                })
                .collect()
        };
        self.0.open_with(committed, point, fold, rng)
    }

    /// Public constant vectors need no blinding or MSM: every row is identical.
    pub(crate) fn commit_constant(&self, value: Fr) -> (Commitment, State) {
        let _timing = scope(Side::Verifier, "hyrax_public_constant");
        let row: G1Projective = self
            .0
            .key
            .com_key
            .iter()
            .map(|&g| G1Projective::from(g))
            .sum();
        let row = (row * value).into_affine();
        (
            LabeledCommitment::new(
                "public".into(),
                HyraxCommitment {
                    row_coms: vec![row; self.0.layout.rows()],
                },
                Some(1),
            ),
            State {
                randomness: vec![Fr::zero(); self.0.layout.rows()],
            },
        )
    }

    /// Public commitment algebra and the matching private row-blinding algebra.
    pub(crate) fn combine(&self, terms: &[(&(Commitment, State), Fr)]) -> (Commitment, State) {
        let _timing = scope(Side::Verifier, "hyrax_homomorphic_combination");
        let rows = self.0.layout.rows();
        for (committed, _) in terms {
            assert_eq!(committed.0.commitment().row_coms.len(), rows);
            assert_eq!(committed.1.randomness.len(), rows);
        }
        let (points, randomness): (Vec<_>, Vec<_>) = (0..rows)
            .into_par_iter()
            .map(|row| {
                let mut point = G1Projective::zero();
                let mut blind = Fr::zero();
                for (committed, coefficient) in terms {
                    let base = committed.0.commitment().row_coms[row];
                    if coefficient.is_one() {
                        point += base;
                    } else if (-*coefficient).is_one() {
                        point -= base;
                    } else {
                        point += base * coefficient;
                    }
                    blind += committed.1.randomness[row] * coefficient;
                }
                (point, blind)
            })
            .unzip();
        (
            LabeledCommitment::new(
                "derived".into(),
                HyraxCommitment {
                    row_coms: G1Projective::normalize_batch(&points),
                },
                Some(1),
            ),
            State { randomness },
        )
    }
}

impl Hyrax for GeneralKey {
    type Witness = [Fr];

    /// Standard row MSMs, parallel across rows; setup is separate.
    fn commit(&self, values: &[Fr], rng: &mut impl RngCore) -> (Commitment, State) {
        self.commit_points(self.dense_points(values), self.0.state(rng))
    }

    fn open(
        &self,
        values: &[Fr],
        committed: &(Commitment, State),
        point: &[Fr],
        rng: &mut impl RngCore,
    ) -> Opening {
        assert_eq!(values.len(), 1 << self.0.layout.num_vars);
        self.0.open_with(
            committed,
            point,
            |l| {
                values
                    .par_chunks_exact(l.len())
                    .map(|column| dot(column, l))
                    .collect()
            },
            rng,
        )
    }

    fn verify(&self, commitment: &Commitment, claim: &Claim, opening: &Opening) -> bool {
        self.0.verify(commitment, claim, opening)
    }
}
