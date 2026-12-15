/// Errors that can occur in Dory PCS operations
// Local packaging patch: replace thiserror's derive with equivalent explicit
// implementations so the vendored dependency builds with the cached toolchain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DoryError {
    /// The proof verification failed
    InvalidProof,
    /// Polynomial size is invalid for the given parameters
    InvalidSize {
        /// Expected size
        expected: usize,
        /// Actual size
        actual: usize,
    },
    /// Evaluation point has wrong dimension
    InvalidPointDimension {
        /// Expected dimension
        expected: usize,
        /// Actual dimension
        actual: usize,
    },
    /// Invalid input parameters
    InvalidInput(String),
    /// Setup file not found or corrupted
    InvalidURS(String),
}

impl std::fmt::Display for DoryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidProof => write!(f, "Invalid proof"),
            Self::InvalidSize { expected, actual } => write!(
                f,
                "Invalid polynomial size: expected {expected}, got {actual}"
            ),
            Self::InvalidPointDimension { expected, actual } => write!(
                f,
                "Invalid evaluation point dimension: expected {expected}, got {actual}"
            ),
            Self::InvalidInput(message) => write!(f, "Invalid input: {message}"),
            Self::InvalidURS(message) => write!(f, "Invalid or missing URS file: {message}"),
        }
    }
}

impl std::error::Error for DoryError {}
