use std::sync::{Arc, OnceLock};

use super::{SparseVector, Vector, join_index, validate_axes};

/// A packed binary vector with optional indexes for coordinate-group slices.
#[derive(Clone, Debug)]
pub struct DenseVector {
    axes: Vec<usize>,
    words: Arc<Vec<u64>>,
    index: Arc<OnceLock<Option<SparseVector>>>,
}

impl DenseVector {
    pub fn from_packed(axes: Vec<usize>, words: Vec<u64>) -> Result<Self, String> {
        let len = 1usize << validate_axes(&axes)?;
        if words.len() != len.div_ceil(64) {
            return Err("packed vector has an incorrect word count".into());
        }
        if len < 64 && words[0] >> len != 0 {
            return Err("packed vector has nonzero unused bits".into());
        }
        Ok(Self {
            axes,
            words: Arc::new(words),
            index: Arc::new(OnceLock::new()),
        })
    }

    pub fn from_packed_with_sparse(
        axes: Vec<usize>,
        words: Vec<u64>,
        sparse: Option<SparseVector>,
    ) -> Result<Self, String> {
        let mut vector = Self::from_packed(axes, words)?;
        if let Some(index) = &sparse {
            if index.axes() != vector.axes() {
                return Err("sparse index dimensions do not match the packed vector".into());
            }
            if index.num_ones() != vector.num_ones() {
                return Err("sparse index entry count does not match the packed vector".into());
            }
            for fixed in 0..vector.axis_len(0) {
                for &complement in index.slice(0, fixed) {
                    if !vector.bit(join_index(vector.axes(), 0, fixed, complement as usize)) {
                        return Err("sparse index entries do not match the packed vector".into());
                    }
                }
            }
        }
        let cache = OnceLock::new();
        cache.set(sparse).expect("fresh vector cache");
        vector.index = Arc::new(cache);
        Ok(vector)
    }

    pub fn packed(&self) -> &[u64] {
        &self.words
    }
    pub fn bit(&self, index: usize) -> bool {
        assert!(index < self.len());
        self.words[index / 64] >> (index % 64) & 1 != 0
    }
    pub fn num_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }
    pub fn visit_ones(&self, visit: &mut dyn FnMut(usize)) {
        for (word_index, &word) in self.words.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                visit(word_index * 64 + bits.trailing_zeros() as usize);
                bits &= bits - 1;
            }
        }
    }

    /// Sparse indexes retain u32 complement indices; larger vectors use packed slices.
    pub fn sparse(&self) -> Option<&SparseVector> {
        self.index
            .get_or_init(|| {
                let _timing = crate::profiling::scope_current("binary_index");
                (!self.axes.is_empty()
                    && self.num_ones() <= self.len() / 64
                    && self.axes.iter().all(|&n| self.num_vars() - n <= 32))
                .then(|| SparseVector::new(self))
            })
            .as_ref()
    }
}

impl Vector for DenseVector {
    fn axes(&self) -> &[usize] {
        &self.axes
    }
    fn bit(&self, index: usize) -> bool {
        self.bit(index)
    }
    fn visit_slice(&self, axis: usize, fixed: usize, visit: &mut dyn FnMut(usize)) {
        assert!(fixed < self.axis_len(axis));
        if let Some(sparse) = self.sparse() {
            sparse.visit_slice(axis, fixed, visit);
        } else if axis == 0 {
            let len = 1 << (self.num_vars() - self.axes[0]);
            let start = fixed * len;
            for word in 0..len.div_ceil(64) {
                let mut bits = if len >= 64 {
                    self.words[start / 64 + word]
                } else {
                    (self.words[start / 64] >> (start % 64)) & ((1u64 << len) - 1)
                };
                while bits != 0 {
                    visit(word * 64 + bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                }
            }
        } else {
            let suffix = self.axes[axis + 1..].iter().sum::<usize>();
            let shift = suffix + self.axes[axis];
            let mask = (1usize << suffix) - 1;
            let fixed = fixed << suffix;
            for complement in 0..(1 << (self.num_vars() - self.axes[axis])) {
                let index = ((complement >> suffix) << shift) | fixed | (complement & mask);
                if self.words[index / 64] >> (index % 64) & 1 != 0 {
                    visit(complement);
                }
            }
        }
    }
}
