//! Worker configuration, run summary, and error type.

use std::path::PathBuf;
use std::time::Duration;

use lattica_compute::BackendKind;
use lattica_core::Bpw;
use serde::{Deserialize, Serialize};

/// Runtime configuration for [`crate::run_worker`].
#[derive(Clone, Debug)]
pub struct WorkerConfig {
    /// Coordinator base URL, e.g. `http://127.0.0.1:8080`.
    pub coordinator_url: String,
    /// ML-DSA-65 identity key file (created on first run, mode 0600).
    pub key_file: PathBuf,
    /// Human-readable label advertised at registration.
    pub label: String,
    /// Compute backend selection.
    pub backend: BackendKind,
    /// Maximum number of units requested per lease.
    pub max_batch_units: u32,
    /// Delay between lease polls when no units are available.
    pub lease_poll_interval: Duration,
    /// Interval between heartbeat posts while a lease is active.
    pub heartbeat_interval: Duration,
    /// Upper bound on piece bit-width requested in leases.
    pub max_bpw: Option<Bpw>,
    /// Allow plain HTTP coordinators, loopback hosts only.
    pub allow_insecure_loopback: bool,
    /// Debug-only override allowing non-hybrid TLS key exchange.
    pub allow_non_hybrid_tls: bool,
    /// Extra root certificate in DER form for local test PKI.
    pub ca_cert_der: Option<Vec<u8>>,
    /// When set, the coordinator public key must match these bytes exactly.
    pub pinned_server_public_key: Option<Vec<u8>>,
    /// Stop after this many completed leases (None means run forever).
    pub max_leases: Option<usize>,
    /// Stop after this many consecutive empty lease polls.
    pub max_empty_polls: Option<usize>,
    /// Fault injection: corrupt `piece.codes[0]` before signing.
    pub poison_pieces: bool,
    /// Pause briefly before leasing when Linux thermal zones exceed this temperature in C.
    pub thermal_limit_celsius: Option<f32>,
    /// Maximum concurrent units processed inside one lease. 0 means auto
    /// (available CPU parallelism clamped to 2..=16), 1 is sequential.
    pub unit_concurrency: usize,
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self {
            coordinator_url: "http://127.0.0.1:8080".to_owned(),
            key_file: PathBuf::from("./lattica-worker-key.json"),
            label: "worker".to_owned(),
            backend: BackendKind::Auto,
            max_batch_units: 4,
            lease_poll_interval: Duration::from_secs(2),
            heartbeat_interval: Duration::from_secs(5),
            max_bpw: None,
            allow_insecure_loopback: false,
            allow_non_hybrid_tls: false,
            ca_cert_der: None,
            pinned_server_public_key: None,
            max_leases: None,
            max_empty_polls: None,
            poison_pieces: false,
            thermal_limit_celsius: Some(90.0),
            unit_concurrency: 0,
        }
    }
}

/// Result summary of a worker run, printed by the CLI binary.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct WorkerRunSummary {
    pub worker_id: String,
    pub leases_completed: u64,
    pub pieces_uploaded: u64,
    pub pieces_accepted: u64,
    pub bytes_downloaded: u64,
    /// Hex BLAKE3 Merkle roots over each lease's piece BLAKE3 digests, also
    /// signed with the worker key during the run.
    pub batch_merkle_roots: Vec<String>,
}

/// Every failure the worker runtime can produce.
#[derive(Debug, thiserror::Error)]
pub enum WorkerError {
    #[error("crypto error: {0}")]
    Crypto(#[from] lattica_crypto::CryptoError),

    #[error("core error: {0}")]
    Core(#[from] lattica_core::CoreError),

    #[error("quantization error: {0}")]
    Quant(#[from] lattica_quant::QuantError),

    #[error("compute error: {0}")]
    Compute(#[from] lattica_compute::ComputeError),

    #[error("protocol client error: {0}")]
    Proto(#[from] lattica_proto::ProtoError),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("http error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("tls policy violation: {0}")]
    TlsPolicy(String),

    #[error("protocol violation: {0}")]
    Protocol(String),
}

/// Resolve `unit_concurrency` (0 = auto) into a concrete worker pool bound.
pub fn effective_unit_concurrency(requested: usize) -> usize {
    if requested > 0 {
        return requested.clamp(1, 64);
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .clamp(2, 16)
}
