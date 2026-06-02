//! Error type for the crate.

use std::fmt;

/// Errors returned by `hurst`.
#[derive(Debug, Clone, PartialEq)]
pub enum HurstError {
    /// A Hurst exponent outside the open interval `(0, 1)` was requested.
    InvalidHurst(f64),
    /// Too few samples / lags to fit a scaling law.
    TooFewSamples { got: usize, need: usize },
    /// A matrix that should have been symmetric positive-definite was not.
    NotPositiveDefinite,
    /// A dimension mismatch between arguments.
    DimensionMismatch { a: usize, b: usize },
}

impl fmt::Display for HurstError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HurstError::InvalidHurst(h) => {
                write!(f, "Hurst exponent {h} is not in the open interval (0, 1)")
            }
            HurstError::TooFewSamples { got, need } => {
                write!(f, "too few samples: got {got}, need at least {need}")
            }
            HurstError::NotPositiveDefinite => write!(f, "matrix is not positive-definite"),
            HurstError::DimensionMismatch { a, b } => {
                write!(f, "dimension mismatch: {a} vs {b}")
            }
        }
    }
}

impl std::error::Error for HurstError {}
