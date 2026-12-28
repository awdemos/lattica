use lattica_core::CoreError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum QuantError {
    #[error("invalid tensor shape {shape:?}: {message}")]
    InvalidShape { shape: Vec<usize>, message: String },

    #[error("non-finite value in input tensor: {0}")]
    NonFinite(String),

    #[error("matrix is not positive definite even after ridge regularization")]
    NotPositiveDefinite,

    #[error("codebook id {0:#018x} does not match width {1}")]
    InvalidCodebook(u64, f32),

    #[error("code {code} outside codebook range (exclusive max {max})")]
    CodeOutOfRange { code: u32, max: u32 },

    #[error("tensor has no elements")]
    Empty,

    #[error("invalid chunk length {0}")]
    InvalidChunkLen(usize),

    #[error("piece error: {0}")]
    Piece(#[from] CoreError),
}

impl QuantError {
    pub(crate) fn invalid_shape(shape: &[usize], message: impl Into<String>) -> Self {
        Self::InvalidShape {
            shape: shape.to_vec(),
            message: message.into(),
        }
    }

    pub(crate) fn require_finite(name: &str, data: &[f32]) -> Result<(), Self> {
        if data.iter().any(|v| !v.is_finite()) {
            return Err(Self::NonFinite(name.to_owned()));
        }
        Ok(())
    }
}
