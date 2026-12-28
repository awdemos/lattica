//! Lattica distributed quantization worker.
//!
//! The worker registers with a Lattica coordinator over the typed
//! [`lattica_proto::Client`], leases quantization units, downloads BF16
//! weight slices and f32 Cholesky Hessian blobs, encodes them with a
//! [`lattica_compute::Backend`], signs each [`lattica_core::Piece`] with its
//! ML-DSA-65 identity, and uploads pieces back with heartbeats running
//! concurrently.
//!
//! Security policy:
//! - Plain HTTP coordinators are only accepted for loopback hosts and only
//!   when [`WorkerConfig::allow_insecure_loopback`] is set.
//! - HTTPS coordinators are preflighted with a real `tokio-rustls` handshake
//!   using the hybrid X25519MLKEM768-pinned client config from
//!   [`lattica_crypto::hybrid_tls_client_config`]; the negotiated key
//!   exchange group must be the hybrid group unless
//!   [`WorkerConfig::allow_non_hybrid_tls`] is set (debug-only override).
//! - The server signing key is fetched from `/api/server-key` and every
//!   revocation list and lease signature is verified with it before use.

mod config;
mod identity;
mod runner;
mod tls;

pub use config::{WorkerConfig, WorkerError, WorkerRunSummary, effective_unit_concurrency};
pub use identity::WorkerIdentity;
pub use runner::{run_until_shutdown, run_worker};
pub use tls::{build_http_client, preflight_tls_policy};
