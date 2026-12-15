//! Packed binary Hyrax: commit by adding generators at the one positions.
use super::batch_add;
use super::{Commitment, Hyrax, Key, Layout, Opening, State};
use crate::sumcheck::Claim;
use crate::profiling::{scope, Side};
use ark_bn254::{Fr, G1Affine, G1Projective};
use ark_ec::{AffineRepr, CurveGroup};
use ark_poly_commit::{LabeledCommitment, hyrax::HyraxCommitment};
use ark_std::Zero;
use rand::RngCore;
use rayon::prelude::*;

/// Column-major Hyrax matrix, with each row stored as packed bits.
pub struct BinaryPolynomial {
    pub(crate) layout: Layout,
    pub(crate) rows: Vec<Vec<u64>>,
}

impl BinaryPolynomial {
    /// Dense packed input, least-significant bit first within each word.
    pub fn from_packed_with_rows(len: usize, bits: &[u64], rows: usize) -> Self {
        let _timing = scope(Side::Prover, "hyrax_binary_layout");
        assert!(len.is_power_of_two());
        assert_eq!(bits.len(), len.div_ceil(64));
        if len % 64 != 0 {
            assert_eq!(
                bits.last().unwrap() >> (len % 64),
                0,
                "nonzero binary padding"
            );
        }
        let layout = Layout::rectangular(len.ilog2() as usize, rows);
        let mut rows = vec![vec![0u64; layout.cols().div_ceil(64)]; layout.rows()];
        for index in ones(bits) {
            let (row, col) = (index % layout.rows(), index / layout.rows());
            rows[row][col / 64] |= 1 << (col % 64);
        }
        Self { layout, rows }
    }
}

/// Iterates only set bits; never expands a row into field elements.
pub(crate) fn ones(row: &[u64]) -> impl Iterator<Item = usize> + '_ {
    row.iter().enumerate().flat_map(|(i, &word)| {
        let mut word = word;
        std::iter::from_fn(move || {
            if word == 0 {
                return None;
            }
            let col = i * 64 + word.trailing_zeros() as usize;
            word &= word - 1;
            Some(col)
        })
    })
}

pub struct BinaryKey(pub(crate) Key);

impl BinaryKey {
    pub fn with_rows(num_vars: usize, rows: usize) -> Self {
        Self(Key::new(num_vars, rows))
    }

    fn fold(&self, poly: &BinaryPolynomial, l: &[Fr]) -> Vec<Fr> {
        let dim = self.0.key.com_key.len();
        // L * matrix uses additions at the one positions, with O(columns) field
        // scratch per worker instead of an O(vector length) field matrix.
        poly.rows
            .par_iter()
            // Each leaf allocates a full column accumulator. Bound the number
            // of leaves, especially when several openings run concurrently.
            .with_min_len(
                poly.rows
                    .len()
                    .div_ceil(2 * rayon::current_num_threads())
                    .max(1),
            )
            .zip(l)
            .fold(
                || vec![Fr::zero(); dim],
                |mut acc, (row, &weight)| {
                    for col in ones(row) {
                        acc[col] += weight;
                    }
                    acc
                },
            )
            .reduce(
                || vec![Fr::zero(); dim],
                |mut a, b| {
                    a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                    a
                },
            )
    }
}

impl Hyrax for BinaryKey {
    type Witness = BinaryPolynomial;

    fn commit(&self, poly: &BinaryPolynomial, rng: &mut impl RngCore) -> (Commitment, State) {
        assert_eq!(poly.layout, self.0.layout, "witness layout mismatch");
        let state = self.0.state(rng);
        // Amortize inversions while supplying enough batches for all workers.
        let batch_size = self
            .0
            .layout
            .rows()
            .div_ceil(rayon::current_num_threads())
            .clamp(32, 256);
        let packed: Vec<_> = poly.rows.iter().map(Vec::as_slice).collect();
        let row_msm = scope(Side::Prover, "hyrax_row_msm");
        let mut sums: Vec<_> = packed
            .par_chunks(batch_size)
            .flat_map_iter(|rows| sum_rows(rows, &self.0.key.com_key))
            .collect();
        drop(row_msm);
        let row_blinding = scope(Side::Prover, "hyrax_row_blinding");
        sums.par_iter_mut()
            .zip(&state.randomness)
            .for_each(|(sum, &blind)| *sum += self.0.key.h * blind);
        drop(row_blinding);
        let _normalization = scope(Side::Prover, "hyrax_row_normalization");
        let commitment = LabeledCommitment::new(
            "binary".into(),
            HyraxCommitment {
                row_coms: G1Projective::normalize_batch(&sums),
            },
            Some(1),
        );
        (commitment, state)
    }

    fn open(
        &self,
        poly: &BinaryPolynomial,
        committed: &(Commitment, State),
        point: &[Fr],
        rng: &mut impl RngCore,
    ) -> Opening {
        assert_eq!(poly.layout, self.0.layout);
        self.0
            .open_with(committed, point, |l| self.fold(poly, l), rng)
    }

    fn verify(&self, commitment: &Commitment, claim: &Claim, opening: &Opening) -> bool {
        self.0.verify(commitment, claim, opening)
    }
}

/// Affine row sums share one Montgomery inversion per batch and round.
pub(crate) fn sum_rows(rows: &[&[u64]], bases: &[G1Affine]) -> Vec<G1Projective> {
    let mut sums = vec![G1Affine::zero(); rows.len()];
    let mut active: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(i, row)| (i, ones(row)))
        .collect();
    let (mut adds, mut scratch) = (Vec::with_capacity(rows.len()), Vec::new());
    while !active.is_empty() {
        // Inversions amortize poorly across very few rows. Also avoids a long,
        // inversion-heavy tail when one row is much denser than its neighbors.
        if active.len() < 32 {
            let mut result: Vec<G1Projective> = sums.into_iter().map(Into::into).collect();
            for (row, bits) in active {
                for col in bits {
                    result[row] += bases[col];
                }
            }
            return result;
        }
        adds.clear();
        active.retain_mut(|(row, bits)| {
            let Some(col) = bits.next() else { return false };
            adds.push((*row, bases[col]));
            true
        });
        batch_add(&mut sums, &adds, &mut scratch);
    }
    sums.into_iter().map(Into::into).collect()
}
