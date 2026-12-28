//! Request/response DTOs shared by the Lattica coordinator, workers, and CLI.
//!
//! All signing helpers use canonical postcard (canonical field order,
//! little-endian scalars) matching `lattica_core::Piece::signing_bytes`.

use serde::{Deserialize, Serialize};

use lattica_core::{
    AlgorithmId, Bpw, Job, JobId, JobStatus, LeaseId, Manifest, Unit, UnitId, WorkerId,
};

fn canonical_encode<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>, postcard::Error> {
    postcard::to_allocvec(value)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct WorkerCaps {
    pub backend: String,
    pub memory_bytes: u64,
    #[schema(value_type = f32)]
    pub max_bpw: Bpw,
    #[serde(default)]
    pub features: Vec<String>,
}

impl Default for WorkerCaps {
    fn default() -> Self {
        Self {
            backend: "cpu".to_owned(),
            memory_bytes: 0,
            max_bpw: Bpw::new(4.0).expect("constant width"),
            features: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct RegisterWorkerRequest {
    pub public_key: Vec<u8>,
    #[schema(value_type = String)]
    pub sig_alg: AlgorithmId,
    #[serde(default)]
    pub label: Option<String>,
    pub caps: WorkerCaps,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct RegisterWorkerResponse {
    #[schema(value_type = String)]
    pub worker_id: WorkerId,
    pub challenge_id: String,
    pub challenge: Vec<u8>,
    pub expires_in_secs: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct VerifyChallengeRequest {
    #[schema(value_type = String)]
    pub worker_id: WorkerId,
    pub challenge_id: String,
    pub signature: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct SessionResponse {
    #[schema(value_type = String)]
    pub worker_id: WorkerId,
    pub session_token: String,
    pub key_id: String,
    pub reputation_tier: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct JobConfigFields {
    pub repo: String,
    pub revision: String,
    pub calibration_hash: String,
    #[schema(value_type = Vec<f32>)]
    pub widths: Vec<Bpw>,
    #[serde(default)]
    pub redundancy_percent: u8,
    #[serde(default)]
    pub canary_percent: u8,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct CreateUnitSpec {
    #[schema(value_type = Object)]
    pub unit: Unit,
    pub weights_blob: String,
    pub hessian_blob: String,
    pub weights_bytes: u64,
    pub hessian_bytes: u64,
    pub input_dim: usize,
    #[serde(default)]
    pub baseline_proxy_error: Option<f64>,
    #[serde(default)]
    pub known_codes_sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct CreateJobRequest {
    pub job: JobConfigFields,
    pub units: Vec<CreateUnitSpec>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct CreateJobResponse {
    #[schema(value_type = Object)]
    pub job: Job,
    pub unit_count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct LeaseRequest {
    #[schema(value_type = String)]
    pub worker_id: WorkerId,
    pub session_token: String,
    pub max_units: u32,
    #[schema(value_type = f32)]
    pub max_bpw: Bpw,
    pub caps: WorkerCaps,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct SignedLease {
    #[schema(value_type = String)]
    pub lease_id: LeaseId,
    #[schema(value_type = String)]
    pub job_id: JobId,
    #[schema(value_type = String)]
    pub worker_id: WorkerId,
    #[schema(value_type = Vec<String>)]
    pub unit_ids: Vec<UnitId>,
    pub issued_at_unix: i64,
    pub expires_at_unix: i64,
    pub batch_nonce: String,
    pub key_id: String,
    pub signature: Vec<u8>,
}

impl SignedLease {
    /// Canonical bytes covered by the server lease signature. The `signature`
    /// field itself is excluded.
    pub fn signing_bytes(&self) -> Vec<u8> {
        canonical_encode(&(
            &self.lease_id,
            &self.job_id,
            &self.worker_id,
            &self.unit_ids,
            self.issued_at_unix,
            self.expires_at_unix,
            &self.batch_nonce,
            &self.key_id,
        ))
        .expect("signed lease fields are serializable")
    }

    /// Full canonical serialization including the signature.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        canonical_encode(self).expect("signed lease is serializable")
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct LeaseUnit {
    #[schema(value_type = Object)]
    pub unit: Unit,
    pub weights_url: String,
    pub hessian_url: String,
    #[serde(default)]
    pub is_redundant: bool,
    #[serde(default)]
    pub is_canary: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct LeaseResponse {
    pub lease: SignedLease,
    pub units: Vec<LeaseUnit>,
    pub revocation_url: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct HeartbeatRequest {
    #[schema(value_type = String)]
    pub worker_id: WorkerId,
    pub session_token: String,
    #[serde(default)]
    pub progress: f32,
    #[serde(default)]
    pub processed_units: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct HeartbeatResponse {
    #[schema(value_type = String)]
    pub lease_id: LeaseId,
    pub expires_at_unix: i64,
    #[serde(default)]
    pub revoked_key_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct PieceUploadResponse {
    #[schema(value_type = String)]
    pub unit_id: UnitId,
    pub accepted: bool,
    pub status: String,
    #[serde(default)]
    pub message: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct LeaderboardEntry {
    #[schema(value_type = String)]
    pub worker_id: WorkerId,
    pub label: String,
    pub tier: String,
    pub reputation_score: f64,
    pub completed_units: u64,
    pub verified_units: u64,
    pub mismatches: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct JobProgressResponse {
    #[schema(value_type = String)]
    pub job_id: JobId,
    #[schema(value_type = String)]
    pub status: JobStatus,
    pub total_units: usize,
    pub completed_units: usize,
    pub verified_units: usize,
    pub pending_units: usize,
    pub active_leases: usize,
    pub progress_percent: f64,
    #[serde(default)]
    pub leaderboard: Vec<LeaderboardEntry>,
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    pub manifest: Option<Manifest>,
    #[serde(default)]
    pub release: Option<ReleaseInfo>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct AuditSummary {
    pub mean_kl: f64,
    pub p99_kl: f64,
    pub perplexity_ref: f64,
    pub perplexity_quant: f64,
    pub top1_agreement: f64,
}

/// Release attestation produced by the coordinator.
///
/// Signature coverage:
/// - The offline SLH-DSA root signs `certificate_message(...)`, binding the
///   ML-DSA release public key (and its key id) to the manifest Merkle root.
///   Its signature is `root_certificate_signature`.
/// - The ML-DSA release key signs `attestation_message(...)`, which includes
///   the certificate message bytes and the audit summary, so the release
///   signature transitively binds the root certificate and audit as well.
///   Its signature is `release_signature`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct ReleaseAttestation {
    pub manifest_sha256: Vec<u8>,
    #[schema(value_type = Vec<u8>)]
    pub merkle_root: [u8; 32],
    /// SHA-256 over the exact `receipts.json` bytes shipped with the
    /// release. Binds the per-piece worker signatures (kept out of the
    /// reproducible shard bytes) into the attestation signature coverage.
    #[serde(default)]
    #[schema(value_type = Vec<u8>)]
    pub receipts_sha256: [u8; 32],
    #[schema(value_type = String)]
    pub release_alg: AlgorithmId,
    pub release_public_key: Vec<u8>,
    pub release_key_id: String,
    pub release_signature: Vec<u8>,
    #[schema(value_type = String)]
    pub root_alg: AlgorithmId,
    pub root_public_key: Vec<u8>,
    pub root_key_id: String,
    pub root_certificate_signature: Vec<u8>,
    #[serde(default)]
    pub audit: Option<AuditSummary>,
}

impl ReleaseAttestation {
    /// Full canonical serialization including all signatures.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        canonical_encode(self).expect("release attestation is serializable")
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct ReleaseInfo {
    #[schema(value_type = Object)]
    pub manifest: Manifest,
    pub attestation: ReleaseAttestation,
}

/// Domain-separated message signed by the offline SLH-DSA root to certify the
/// release key. The root SLH-DSA signature covers exactly these bytes.
pub fn certificate_message(
    release_alg: AlgorithmId,
    release_public_key: &[u8],
    release_key_id: &str,
    manifest_merkle_root: &[u8; 32],
) -> Vec<u8> {
    canonical_encode(&(
        "lattica/release-key-cert/v1",
        release_alg,
        release_public_key,
        release_key_id,
        manifest_merkle_root,
    ))
    .expect("certificate message fields are serializable")
}

/// Canonical message signed by the ML-DSA release key. It binds the manifest
/// digest, the receipts digest, the release certificate message, and the
/// audit summary, so a valid `release_signature` transitively covers the root
/// certificate as well.
pub fn attestation_message(attestation: &ReleaseAttestation) -> Vec<u8> {
    let cert = certificate_message(
        attestation.release_alg,
        &attestation.release_public_key,
        &attestation.release_key_id,
        &attestation.merkle_root,
    );
    canonical_encode(&(
        &attestation.manifest_sha256,
        &attestation.merkle_root,
        &attestation.receipts_sha256,
        attestation.release_alg,
        &attestation.release_public_key,
        &attestation.release_key_id,
        attestation.root_alg,
        &attestation.root_public_key,
        &attestation.root_key_id,
        &cert,
        &attestation.audit,
    ))
    .expect("attestation message fields are serializable")
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct RevocationList {
    pub sequence: u64,
    #[serde(default)]
    pub revoked_key_ids: Vec<String>,
    pub expires_at_unix: i64,
    pub key_id: String,
    pub signature: Vec<u8>,
}

impl RevocationList {
    /// Canonical bytes covered by the server revocation-list signature. The
    /// `signature` field itself is excluded.
    pub fn signing_bytes(&self) -> Vec<u8> {
        canonical_encode(&(
            self.sequence,
            &self.revoked_key_ids,
            self.expires_at_unix,
            &self.key_id,
        ))
        .expect("revocation list fields are serializable")
    }

    /// Full canonical serialization including the signature.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        canonical_encode(self).expect("revocation list is serializable")
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct ErrorResponse {
    pub error: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_lease(signature: Vec<u8>) -> SignedLease {
        SignedLease {
            lease_id: LeaseId::from("lease-1"),
            job_id: JobId::from("job-1"),
            worker_id: WorkerId::from("worker-1"),
            unit_ids: vec![UnitId::from("unit-1"), UnitId::from("unit-2")],
            issued_at_unix: 100,
            expires_at_unix: 200,
            batch_nonce: "nonce".to_owned(),
            key_id: "key-1".to_owned(),
            signature,
        }
    }

    fn sample_unit(id: &str) -> Unit {
        Unit {
            id: UnitId::from(id),
            layer: 3,
            tensor_name: "model.layers.3.mlp.gate_proj".to_owned(),
            rows: lattica_core::SliceRange { start: 0, end: 64 },
            cols: 128,
            projection: lattica_core::ProjectionKind::Gate,
            expert: None,
            width: Bpw::new(2.0).expect("constant width"),
            calibration_hash: "calib".to_owned(),
            seed: 7,
            canary: false,
        }
    }

    fn sample_attestation() -> ReleaseAttestation {
        ReleaseAttestation {
            manifest_sha256: vec![0xAA; 32],
            merkle_root: [0xBB; 32],
            receipts_sha256: [0xCC; 32],
            release_alg: AlgorithmId::MlDsa87,
            release_public_key: vec![1, 2, 3],
            release_key_id: "release-key".to_owned(),
            release_signature: vec![9; 64],
            root_alg: AlgorithmId::SlhDsaShake128f,
            root_public_key: vec![4, 5, 6],
            root_key_id: "root-key".to_owned(),
            root_certificate_signature: vec![8; 128],
            audit: Some(AuditSummary {
                mean_kl: 0.01,
                p99_kl: 0.05,
                perplexity_ref: 5.5,
                perplexity_quant: 5.7,
                top1_agreement: 0.99,
            }),
        }
    }

    #[test]
    fn signed_lease_serde_roundtrip() {
        let lease = sample_lease(vec![1, 2, 3]);
        let json = serde_json::to_string(&lease).expect("serialize");
        let back: SignedLease = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(lease, back);
    }

    #[test]
    fn signed_lease_signing_bytes_exclude_signature() {
        let a = sample_lease(vec![1]);
        let b = sample_lease(vec![2, 3, 4, 5]);
        assert_eq!(a.signing_bytes(), b.signing_bytes());

        let mut c = sample_lease(vec![1]);
        c.batch_nonce = "other".to_owned();
        assert_ne!(a.signing_bytes(), c.signing_bytes());

        let mut d = sample_lease(vec![1]);
        d.unit_ids.push(UnitId::from("unit-3"));
        assert_ne!(a.signing_bytes(), d.signing_bytes());
    }

    #[test]
    fn revocation_list_signing_bytes_exclude_signature() {
        let a = RevocationList {
            sequence: 4,
            revoked_key_ids: vec!["k1".to_owned()],
            expires_at_unix: 900,
            key_id: "server-key".to_owned(),
            signature: vec![7],
        };
        let mut b = a.clone();
        b.signature = vec![8, 9];
        assert_eq!(a.signing_bytes(), b.signing_bytes());

        let mut c = a.clone();
        c.sequence = 5;
        assert_ne!(a.signing_bytes(), c.signing_bytes());
    }

    #[test]
    fn dto_serde_roundtrips() {
        let caps = WorkerCaps {
            backend: "cuda".to_owned(),
            memory_bytes: 16 << 30,
            max_bpw: Bpw::new(3.0).expect("constant width"),
            features: vec!["cuda".to_owned()],
        };
        let register = RegisterWorkerRequest {
            public_key: vec![9; 64],
            sig_alg: AlgorithmId::MlDsa65,
            label: Some("gpu-box".to_owned()),
            caps: caps.clone(),
        };
        let reg_json = serde_json::to_string(&register).expect("serialize");
        let reg_back: RegisterWorkerRequest = serde_json::from_str(&reg_json).expect("deserialize");
        assert_eq!(register, reg_back);

        let session = SessionResponse {
            worker_id: WorkerId::from("w-1"),
            session_token: "tok".to_owned(),
            key_id: "kid".to_owned(),
            reputation_tier: "trusted".to_owned(),
        };
        let ses_json = serde_json::to_string(&session).expect("serialize");
        let ses_back: SessionResponse = serde_json::from_str(&ses_json).expect("deserialize");
        assert_eq!(session, ses_back);

        let create = CreateJobRequest {
            job: JobConfigFields {
                repo: "org/model".to_owned(),
                revision: "deadbeef".to_owned(),
                calibration_hash: "calib".to_owned(),
                widths: vec![
                    Bpw::new(2.0).expect("constant width"),
                    Bpw::new(4.0).expect("constant width"),
                ],
                redundancy_percent: 2,
                canary_percent: 1,
            },
            units: vec![CreateUnitSpec {
                unit: sample_unit("unit-1"),
                weights_blob: "ab".repeat(32),
                hessian_blob: "cd".repeat(32),
                weights_bytes: 1024,
                hessian_bytes: 2048,
                input_dim: 128,
                baseline_proxy_error: Some(0.02),
                known_codes_sha256: None,
            }],
        };
        let create_json = serde_json::to_string(&create).expect("serialize");
        let create_back: CreateJobRequest =
            serde_json::from_str(&create_json).expect("deserialize");
        assert_eq!(create, create_back);

        let heartbeat = HeartbeatRequest {
            worker_id: WorkerId::from("w-1"),
            session_token: "tok".to_owned(),
            progress: 0.5,
            processed_units: 3,
        };
        let hb_json = serde_json::to_string(&heartbeat).expect("serialize");
        let hb_back: HeartbeatRequest = serde_json::from_str(&hb_json).expect("deserialize");
        assert_eq!(heartbeat, hb_back);

        let attestation = sample_attestation();
        let att_json = serde_json::to_string(&attestation).expect("serialize");
        let att_back: ReleaseAttestation = serde_json::from_str(&att_json).expect("deserialize");
        assert_eq!(attestation, att_back);
    }

    #[test]
    fn attestation_messages_are_deterministic_and_key_bound() {
        let a = sample_attestation();
        assert_eq!(
            attestation_message(&a),
            attestation_message(&sample_attestation())
        );

        let cert =
            certificate_message(AlgorithmId::MlDsa87, &[1, 2, 3], "release-key", &[0xBB; 32]);
        assert!(!cert.is_empty());

        let mut b = sample_attestation();
        b.release_public_key = vec![9; 32];
        assert_ne!(attestation_message(&a), attestation_message(&b));

        let mut c = sample_attestation();
        c.audit = None;
        assert_ne!(attestation_message(&a), attestation_message(&c));
    }

    #[test]
    fn error_response_roundtrip() {
        let err = ErrorResponse {
            error: "lease expired".to_owned(),
        };
        let json = serde_json::to_string(&err).expect("serialize");
        assert_eq!(json, r#"{"error":"lease expired"}"#);
        let back: ErrorResponse = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(err, back);
    }
}
