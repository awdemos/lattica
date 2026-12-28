use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid bits-per-weight value {0}")]
    InvalidBpw(f32),
    #[error("invalid bits-per-weight text {0}")]
    InvalidBpwText(String),
    #[error("tensor shape {shape:?} expects {expected} elements, got {actual}")]
    InvalidShape {
        shape: Vec<usize>,
        expected: usize,
        actual: usize,
    },
    #[error("invalid algorithm identifier {0}")]
    InvalidAlgorithm(String),
    #[error("piece integrity check failed: {0}")]
    Integrity(String),
    #[error("invalid unit specification: {0}")]
    InvalidUnit(String),
    #[error("serialization failed: {0}")]
    Serialization(String),
}
