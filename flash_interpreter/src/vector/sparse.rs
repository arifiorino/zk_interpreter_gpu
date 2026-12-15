use super::{DenseVector, Vector, join_index, split_index, validate_axes};

/// One slice index per coordinate group, all describing the same binary vector.
#[derive(Debug)]
pub struct SparseVector {
    axes: Vec<usize>,
    offsets: Vec<Vec<usize>>,
    indices: Vec<Vec<u32>>,
}

impl SparseVector {
    pub fn from_parts(
        axes: Vec<usize>,
        offsets: Vec<Vec<usize>>,
        indices: Vec<Vec<u32>>,
    ) -> Result<Self, String> {
        let variables = validate_axes(&axes)?;
        if axes.is_empty()
            || offsets.len() != axes.len()
            || indices.len() != axes.len()
            || axes.iter().any(|&n| variables - n > 32)
        {
            return Err("sparse vector dimensions exceed the supported index range".into());
        }
        let ones = indices[0].len();
        for (axis, &width) in axes.iter().enumerate() {
            let count = 1usize << width;
            let starts = &offsets[axis];
            let entries = &indices[axis];
            if entries.len() != ones
                || starts.len() != count + 1
                || starts.first() != Some(&0)
                || starts.last() != Some(&ones)
                || starts.windows(2).any(|pair| pair[0] > pair[1])
            {
                return Err("invalid sparse vector offsets".into());
            }
            let complement_len = 1usize << (variables - width);
            for fixed in 0..count {
                let slice = &entries[starts[fixed]..starts[fixed + 1]];
                if slice.iter().any(|&index| index as usize >= complement_len)
                    || slice.windows(2).any(|pair| pair[0] >= pair[1])
                {
                    return Err("sparse slices must have sorted distinct in-range indices".into());
                }
            }
        }
        // Replay the first index to check each other group without expanding the vector.
        let mut cursors: Vec<_> = offsets
            .iter()
            .skip(1)
            .map(|starts| starts[..starts.len() - 1].to_vec())
            .collect();
        for fixed in 0..(1 << axes[0]) {
            for &complement in &indices[0][offsets[0][fixed]..offsets[0][fixed + 1]] {
                let index = join_index(&axes, 0, fixed, complement as usize);
                for axis in 1..axes.len() {
                    let (fixed, complement) = split_index(&axes, axis, index);
                    let position = cursors[axis - 1][fixed];
                    if position >= offsets[axis][fixed + 1]
                        || indices[axis][position] as usize != complement
                    {
                        return Err("sparse coordinate-group indexes disagree".into());
                    }
                    cursors[axis - 1][fixed] += 1;
                }
            }
        }
        Ok(Self {
            axes,
            offsets,
            indices,
        })
    }

    pub fn new(vector: &DenseVector) -> Self {
        let axes = vector.axes().to_vec();
        assert!(!axes.is_empty());
        assert!(axes.iter().all(|&n| vector.num_vars() - n <= 32));
        let mut offsets: Vec<_> = axes.iter().map(|&n| vec![0; (1 << n) + 1]).collect();
        vector.visit_ones(&mut |index| {
            for (axis, starts) in offsets.iter_mut().enumerate() {
                starts[split_index(&axes, axis, index).0 + 1] += 1;
            }
        });
        for starts in &mut offsets {
            for i in 1..starts.len() {
                starts[i] += starts[i - 1];
            }
        }
        let mut cursors: Vec<_> = offsets
            .iter()
            .map(|starts| starts[..starts.len() - 1].to_vec())
            .collect();
        let mut indices = vec![vec![0; vector.num_ones()]; axes.len()];
        vector.visit_ones(&mut |index| {
            for axis in 0..axes.len() {
                let (fixed, complement) = split_index(&axes, axis, index);
                indices[axis][cursors[axis][fixed]] = complement as u32;
                cursors[axis][fixed] += 1;
            }
        });
        Self {
            axes,
            offsets,
            indices,
        }
    }

    pub fn axes(&self) -> &[usize] {
        &self.axes
    }
    pub fn num_ones(&self) -> usize {
        self.indices[0].len()
    }
    pub fn slice(&self, axis: usize, fixed: usize) -> &[u32] {
        &self.indices[axis][self.offsets[axis][fixed]..self.offsets[axis][fixed + 1]]
    }
}

impl Vector for SparseVector {
    fn axes(&self) -> &[usize] {
        self.axes()
    }
    fn bit(&self, index: usize) -> bool {
        assert!(index < self.len());
        let (fixed, complement) = split_index(self.axes(), 0, index);
        self.slice(0, fixed)
            .binary_search(&(complement as u32))
            .is_ok()
    }
    fn visit_slice(&self, axis: usize, fixed: usize, visit: &mut dyn FnMut(usize)) {
        for &index in self.slice(axis, fixed) {
            visit(index as usize);
        }
    }
}
