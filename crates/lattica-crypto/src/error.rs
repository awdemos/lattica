use lattica_core::AlgorithmId;

/// Errors produced by the Lattica crypto layer.
///
/// Every fallible entry point in this crate returns this type; nothing
/// panics on malformed key material, signatures, or ciphertexts.
#[derive(Debug, thiserror::Error)]
pub enum CryptoError {
    #[error("unsupported algorithm: {0}")]
    UnsupportedAlgorithm(AlgorithmId),

    #[error("invalid {context}: expected {expected} bytes, got {actual}")]
    InvalidLength {
        context: &'static str,
        expected: usize,
        actual: usize,
    },

    #[error("invalid {context}: {reason}")]
    InvalidEncoding {
        context: &'static str,
        reason: String,
    },

    #[error("signing failed: {0}")]
    Signing(String),

    #[error("verification failed: {0}")]
    Verification(String),

    #[error("algorithm disabled: {0}")]
    AlgorithmDisabled(AlgorithmId),

    #[error("algorithm not allowed: {0}")]
    AlgorithmNotAllowed(AlgorithmId),

    #[error("AEAD failure: {0}")]
    Aead(String),

    #[error("KEM failure: {0}")]
    Kem(String),

    #[error("TLS failure: {0}")]
    Tls(String),

    #[error("random failure: {0}")]
    Random(String),
}

impl CryptoError {
    pub(crate) fn invalid_len(context: &'static str, expected: usize, actual: usize) -> Self {
        Self::InvalidLength {
            context,
            expected,
            actual,
        }
    }

    pub(crate) fn bad_encoding(context: &'static str, reason: impl Into<String>) -> Self {
        Self::InvalidEncoding {
            context,
            reason: reason.into(),
        }
    }
}
