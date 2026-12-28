use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProtoError {
    #[error("http transport error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("core error: {0}")]
    Core(#[from] lattica_core::CoreError),
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
    #[error("api error {status}: {message}")]
    Api { status: u16, message: String },
    #[error("invalid base url {0}")]
    InvalidBaseUrl(String),
    #[error("invalid byte range {0}")]
    InvalidRange(String),
}
