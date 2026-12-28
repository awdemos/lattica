//! Deterministic QTIP-style trellis quantization for the Lattica pipeline.
//!
//! The crate provides Hessian calibration accumulation, Cholesky and LDL
//! factorization with ridge regularization, a Viterbi trellis encoder with
//! 1-tap LDLQ-style feedback plus its exact reference decoder, the Hessian
//! proxy error used for server-side statistical verification, and row-wise
//! KL / perplexity / top-1 audit metrics. Everything is deterministic: fixed
//! iteration order, f64 accumulation, and codebooks derived only from
//! `codebook_id` and `bpw`.

mod codebook;
mod error;
mod hessian;
mod metrics;
mod trellis;

pub use codebook::{MAX_CHUNK_LEN, TrellisConfig, levels_for_bpw};
pub use error::QuantError;
pub use hessian::{cholesky, hessian_accum, ldl_decompose};
pub use metrics::{KlReport, kl_report, proxy_error, proxy_error_cholesky};
pub use trellis::{decode_codes, decode_piece, max_code_for, trellis_encode};
