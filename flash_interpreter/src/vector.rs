pub mod dense;
pub mod sparse;

pub use dense::DenseVector;
pub use sparse::SparseVector;

/// Binary entries indexed by concatenated groups of Boolean coordinates.
pub trait Vector: Sync {
    fn axes(&self) -> &[usize];
    fn num_vars(&self) -> usize {
        self.axes().iter().sum()
    }
    fn len(&self) -> usize {
        1 << self.num_vars()
    }
    fn axis_len(&self, axis: usize) -> usize {
        1 << self.axes()[axis]
    }
    fn bit(&self, index: usize) -> bool;
    /// Visit ones with one coordinate group fixed, returning the remaining index.
    fn visit_slice(&self, axis: usize, fixed: usize, visit: &mut dyn FnMut(usize));
}

/// Entries in a vector with these coordinate groups.
pub(crate) fn domain_len(axes: &[usize]) -> Result<usize, String> {
    Ok(1 << validate_axes(axes)?)
}

fn validate_axes(axes: &[usize]) -> Result<usize, String> {
    let variables = axes
        .iter()
        .try_fold(0usize, |sum, &n| sum.checked_add(n))
        .ok_or("vector dimension overflow")?;
    if variables >= usize::BITS as usize {
        return Err("vector dimensions exceed the supported index range".into());
    }
    Ok(variables)
}

fn suffix_bits(axes: &[usize], axis: usize) -> usize {
    axes[axis + 1..].iter().sum()
}

fn split_index(axes: &[usize], axis: usize, index: usize) -> (usize, usize) {
    let suffix = suffix_bits(axes, axis);
    let width = axes[axis];
    let fixed = (index >> suffix) & ((1 << width) - 1);
    let complement = ((index >> (suffix + width)) << suffix) | (index & ((1 << suffix) - 1));
    (fixed, complement)
}

fn join_index(axes: &[usize], axis: usize, fixed: usize, complement: usize) -> usize {
    let suffix = suffix_bits(axes, axis);
    ((complement >> suffix) << (suffix + axes[axis]))
        | (fixed << suffix)
        | (complement & ((1 << suffix) - 1))
}
