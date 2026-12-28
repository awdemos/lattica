//! Integration tests for `lattica-worker` against an in-process mock
//! coordinator built with axum. No dependency on `lattica-server`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Json};
use axum::routing::{get, post, put};
use axum::{Router, body::Bytes};
use lattica_compute::BackendKind;
use lattica_core::{
    AlgorithmId, Bpw, JobId, LeaseId, ProjectionKind, SliceRange, Tensor, Unit, UnitId, UnitLike,
    WorkerId,
};
use lattica_proto::{
    ErrorResponse, HeartbeatRequest, HeartbeatResponse, LeaseRequest, LeaseResponse, LeaseUnit,
    PieceUploadResponse, RegisterWorkerRequest, RegisterWorkerResponse, RevocationList,
    SessionResponse, SignedLease, VerifyChallengeRequest,
};
use lattica_worker::{
    WorkerConfig, WorkerError, WorkerIdentity, build_http_client, preflight_tls_policy, run_worker,
};
use serde_json::json;

fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_secs() as i64
}

fn tmp_key_path(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "lattica-worker-it-{}-{name}-{nanos}.json",
        std::process::id()
    ))
}

// ---------------------------------------------------------------------------
// Mock coordinator
// ---------------------------------------------------------------------------

struct MockState {
    server_secret: Vec<u8>,
    server_public: Vec<u8>,
    server_key_id: String,
    worker_public: Mutex<Option<Vec<u8>>>,
    challenge: Mutex<Vec<u8>>,
    units: Mutex<HashMap<String, Unit>>,
    heartbeat_count: AtomicU64,
    upload_count: AtomicU64,
    accepted_count: AtomicU64,
    lease_seq: AtomicU64,
    bad_lease_signature: bool,
    empty_leases: bool,
    units_per_lease: usize,
    upload_delay_ms: u64,
    active_uploads: AtomicU64,
    peak_uploads: AtomicU64,
    lease_429_remaining: AtomicU64,
    upload_429_remaining: AtomicU64,
}

struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> axum::response::Response {
        (self.0, Json(ErrorResponse { error: self.1 })).into_response()
    }
}

async fn server_key(State(st): State<Arc<MockState>>) -> impl IntoResponse {
    Json(json!({
        "alg": AlgorithmId::MlDsa65.to_string(),
        "public_key": st.server_public,
        "key_id": st.server_key_id,
    }))
}

async fn register(
    State(st): State<Arc<MockState>>,
    Json(req): Json<RegisterWorkerRequest>,
) -> Result<Json<RegisterWorkerResponse>, ApiError> {
    if req.sig_alg != AlgorithmId::MlDsa65 {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            format!("unexpected sig_alg {}", req.sig_alg),
        ));
    }
    *st.worker_public.lock().expect("lock") = Some(req.public_key);
    let challenge = b"mock-registration-challenge-bytes".to_vec();
    *st.challenge.lock().expect("lock") = challenge.clone();
    Ok(Json(RegisterWorkerResponse {
        worker_id: WorkerId::from("mock-worker-1"),
        challenge_id: "chal-1".to_owned(),
        challenge,
        expires_in_secs: 300,
    }))
}

async fn verify(
    State(st): State<Arc<MockState>>,
    Json(req): Json<VerifyChallengeRequest>,
) -> Result<Json<SessionResponse>, ApiError> {
    let public_key = st
        .worker_public
        .lock()
        .expect("lock")
        .clone()
        .ok_or_else(|| ApiError(StatusCode::UNAUTHORIZED, "not registered".to_owned()))?;
    let challenge = st.challenge.lock().expect("lock").clone();
    lattica_crypto::verify(
        AlgorithmId::MlDsa65,
        &public_key,
        &challenge,
        &req.signature,
    )
    .map_err(|_| {
        ApiError(
            StatusCode::UNAUTHORIZED,
            "bad challenge signature".to_owned(),
        )
    })?;
    Ok(Json(SessionResponse {
        worker_id: req.worker_id,
        session_token: "mock-session-token".to_owned(),
        key_id: lattica_crypto::key_id(AlgorithmId::MlDsa65, &public_key),
        reputation_tier: "standard".to_owned(),
    }))
}

async fn revocations(State(st): State<Arc<MockState>>) -> Result<Json<RevocationList>, ApiError> {
    let mut list = RevocationList {
        sequence: 1,
        revoked_key_ids: Vec::new(),
        expires_at_unix: unix_now() + 3600,
        key_id: st.server_key_id.clone(),
        signature: Vec::new(),
    };
    list.signature = lattica_crypto::sign(
        AlgorithmId::MlDsa65,
        &st.server_secret,
        &list.signing_bytes(),
    )
    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(list))
}

fn sample_unit(id: &str, seed: u64) -> Unit {
    Unit {
        id: UnitId::from(id),
        layer: 1,
        tensor_name: "model.layers.1.mlp.gate_proj".to_owned(),
        rows: SliceRange { start: 0, end: 8 },
        cols: 16,
        projection: ProjectionKind::Gate,
        expert: None,
        width: Bpw::new(2.0).expect("constant width"),
        calibration_hash: "mock-calibration".to_owned(),
        seed,
        canary: false,
    }
}

async fn lease(
    State(st): State<Arc<MockState>>,
    Json(req): Json<LeaseRequest>,
) -> Result<Json<LeaseResponse>, ApiError> {
    if st.lease_429_remaining.load(Ordering::SeqCst) > 0 {
        st.lease_429_remaining.fetch_sub(1, Ordering::SeqCst);
        return Err(ApiError(
            StatusCode::TOO_MANY_REQUESTS,
            "mock lease rate limit".to_owned(),
        ));
    }
    let seq = st.lease_seq.fetch_add(1, Ordering::SeqCst) + 1;
    let now = unix_now();
    let mut units = Vec::new();
    if !st.empty_leases {
        let count = st.units_per_lease.min(req.max_units.max(1) as usize);
        for i in 0..count {
            let unit = sample_unit(&format!("mock-unit-{seq}-{i}"), (i as u64) + seq);
            st.units
                .lock()
                .expect("lock")
                .insert(unit.id.to_string(), unit.clone());
            units.push(unit);
        }
    }
    let mut lease = SignedLease {
        lease_id: LeaseId::from(format!("mock-lease-{seq}")),
        job_id: JobId::from("mock-job"),
        worker_id: req.worker_id,
        unit_ids: units.iter().map(|u| u.id.clone()).collect(),
        issued_at_unix: now,
        expires_at_unix: now + 600,
        batch_nonce: format!("nonce-{seq}"),
        key_id: st.server_key_id.clone(),
        signature: Vec::new(),
    };
    lease.signature = if st.bad_lease_signature {
        vec![0xAA; 64]
    } else {
        lattica_crypto::sign(
            AlgorithmId::MlDsa65,
            &st.server_secret,
            &lease.signing_bytes(),
        )
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    };
    let lease_units = units
        .iter()
        .map(|u| LeaseUnit {
            unit: u.clone(),
            weights_url: format!("/api/blobs/weights-{}", u.id),
            hessian_url: format!("/api/blobs/hess-{}", u.id),
            is_redundant: false,
            is_canary: false,
        })
        .collect();
    Ok(Json(LeaseResponse {
        lease,
        units: lease_units,
        revocation_url: "/api/revocations".to_owned(),
    }))
}

async fn heartbeat(
    State(st): State<Arc<MockState>>,
    Path(lease_id): Path<String>,
    Json(_req): Json<HeartbeatRequest>,
) -> impl IntoResponse {
    st.heartbeat_count.fetch_add(1, Ordering::SeqCst);
    Json(HeartbeatResponse {
        lease_id: LeaseId::from(lease_id),
        expires_at_unix: unix_now() + 600,
        revoked_key_ids: Vec::new(),
    })
}

async fn upload_piece(
    State(st): State<Arc<MockState>>,
    Path(unit_id): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<impl IntoResponse, ApiError> {
    if st.upload_429_remaining.load(Ordering::SeqCst) > 0 {
        st.upload_429_remaining.fetch_sub(1, Ordering::SeqCst);
        return Err(ApiError(
            StatusCode::TOO_MANY_REQUESTS,
            "mock upload rate limit".to_owned(),
        ));
    }
    if headers
        .get("x-lattica-lease-id")
        .and_then(|v| v.to_str().ok())
        .is_none()
    {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "missing x-lattica-lease-id header".to_owned(),
        ));
    }
    let piece = lattica_core::Piece::from_bytes(&body)
        .map_err(|e| ApiError(StatusCode::BAD_REQUEST, e.to_string()))?;
    piece
        .verify_digests()
        .map_err(|e| ApiError(StatusCode::BAD_REQUEST, e.to_string()))?;
    let public_key = st
        .worker_public
        .lock()
        .expect("lock")
        .clone()
        .ok_or_else(|| ApiError(StatusCode::UNAUTHORIZED, "not registered".to_owned()))?;
    lattica_crypto::verify(
        AlgorithmId::MlDsa65,
        &public_key,
        &piece.signing_bytes(),
        &piece.signature,
    )
    .map_err(|_| ApiError(StatusCode::UNAUTHORIZED, "bad piece signature".to_owned()))?;
    let unit = st
        .units
        .lock()
        .expect("lock")
        .get(&unit_id)
        .cloned()
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "unknown unit".to_owned()))?;
    let shape = unit.shape();
    let expected = UnitLike {
        id: &unit.id,
        shape: &shape,
        width: unit.width,
        max_code: None,
    };
    piece
        .verify_structure(&expected)
        .map_err(|e| ApiError(StatusCode::BAD_REQUEST, e.to_string()))?;
    let active = st.active_uploads.fetch_add(1, Ordering::SeqCst) + 1;
    st.peak_uploads.fetch_max(active, Ordering::SeqCst);
    if st.upload_delay_ms > 0 {
        tokio::time::sleep(Duration::from_millis(st.upload_delay_ms)).await;
    }
    st.active_uploads.fetch_sub(1, Ordering::SeqCst);
    st.upload_count.fetch_add(1, Ordering::SeqCst);
    st.accepted_count.fetch_add(1, Ordering::SeqCst);
    Ok(Json(PieceUploadResponse {
        unit_id: unit.id,
        accepted: true,
        status: "accepted".to_owned(),
        message: None,
    }))
}

fn deterministic_f32(seed: u64, index: usize) -> f32 {
    let mut x = seed ^ (index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 30;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 27;
    (x >> 11) as f32 / 8_388_608.0 - 1.0
}

fn weights_blob(unit: &Unit) -> Vec<u8> {
    let rows = unit.rows.len();
    let cols = unit.cols;
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| deterministic_f32(unit.seed, i))
        .collect();
    Tensor::new(vec![rows, cols], data)
        .expect("tensor")
        .to_bf16_bytes()
}

fn hessian_blob(unit: &Unit) -> Vec<u8> {
    let n = unit.cols;
    let mut data = vec![0.0f32; n * n];
    for i in 0..n {
        data[i * n + i] = 1.0;
        for j in 0..i {
            data[i * n + j] = 0.05 * (((i + j) % 3) as f32);
        }
    }
    let mut out = Vec::with_capacity(data.len() * 4);
    for v in &data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

async fn blob(
    State(st): State<Arc<MockState>>,
    Path(name): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    let (kind, unit_id) = name
        .split_once('-')
        .ok_or_else(|| ApiError(StatusCode::BAD_REQUEST, "bad blob name".to_owned()))?;
    let unit = st
        .units
        .lock()
        .expect("lock")
        .get(unit_id)
        .cloned()
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "unknown unit".to_owned()))?;
    let body = match kind {
        "weights" => weights_blob(&unit),
        "hess" => hessian_blob(&unit),
        _ => {
            return Err(ApiError(
                StatusCode::BAD_REQUEST,
                "bad blob kind".to_owned(),
            ));
        }
    };
    Ok(([("content-type", "application/octet-stream")], body))
}

async fn spawn_mock(bad_lease_signature: bool, empty_leases: bool) -> (String, Arc<MockState>) {
    spawn_mock_with_load(bad_lease_signature, empty_leases, 2, 0).await
}

async fn close_lease(
    State(_st): State<Arc<MockState>>,
    Path(lease_id): Path<String>,
) -> impl IntoResponse {
    Json(HeartbeatResponse {
        lease_id: LeaseId::from(lease_id),
        expires_at_unix: unix_now(),
        revoked_key_ids: Vec::new(),
    })
}

async fn spawn_mock_with_load(
    bad_lease_signature: bool,
    empty_leases: bool,
    units_per_lease: usize,
    upload_delay_ms: u64,
) -> (String, Arc<MockState>) {
    let keypair = lattica_crypto::generate_keypair(AlgorithmId::MlDsa65).expect("server keypair");
    let state = Arc::new(MockState {
        server_secret: keypair.secret_key,
        server_public: keypair.public_key.clone(),
        server_key_id: lattica_crypto::key_id(AlgorithmId::MlDsa65, &keypair.public_key),
        worker_public: Mutex::new(None),
        challenge: Mutex::new(Vec::new()),
        units: Mutex::new(HashMap::new()),
        heartbeat_count: AtomicU64::new(0),
        upload_count: AtomicU64::new(0),
        accepted_count: AtomicU64::new(0),
        lease_seq: AtomicU64::new(0),
        bad_lease_signature,
        empty_leases,
        units_per_lease,
        upload_delay_ms,
        active_uploads: AtomicU64::new(0),
        peak_uploads: AtomicU64::new(0),
        lease_429_remaining: AtomicU64::new(0),
        upload_429_remaining: AtomicU64::new(0),
    });
    let app = Router::new()
        .route("/api/server-key", get(server_key))
        .route("/api/workers", post(register))
        .route("/api/workers/verify", post(verify))
        .route("/api/revocations", get(revocations))
        .route("/api/leases", post(lease))
        .route("/api/leases/{lease_id}/heartbeat", post(heartbeat))
        .route("/api/leases/{lease_id}/close", post(close_lease))
        .route("/api/pieces/{unit_id}", put(upload_piece))
        .route("/api/blobs/{name}", get(blob))
        .with_state(Arc::clone(&state));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });
    (format!("http://{addr}"), state)
}

fn test_config(coordinator_url: String, key_file: PathBuf) -> WorkerConfig {
    WorkerConfig {
        coordinator_url,
        key_file,
        label: "test-worker".to_owned(),
        backend: BackendKind::Cpu,
        max_batch_units: 4,
        lease_poll_interval: Duration::from_millis(10),
        heartbeat_interval: Duration::from_millis(1),
        allow_insecure_loopback: true,
        max_leases: Some(1),
        ..WorkerConfig::default()
    }
}

// ---------------------------------------------------------------------------
// Identity tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn identity_roundtrip_redacts_secret_and_uses_0600() {
    let path = tmp_key_path("identity");
    let identity = WorkerIdentity::load_or_create(&path).expect("create identity");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&path)
            .expect("metadata")
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600, "key file mode was {mode:o}");
    }

    let reloaded = WorkerIdentity::load_or_create(&path).expect("reload identity");
    assert_eq!(reloaded.public_key(), identity.public_key());
    assert_eq!(reloaded.secret_key(), identity.secret_key());
    assert_eq!(reloaded.key_id(), identity.key_id());

    let debug = format!("{identity:?}");
    assert!(debug.contains("<redacted>"), "debug output was {debug}");
    assert!(
        !debug.contains(&hex::encode(identity.secret_key())),
        "secret leaked into debug output"
    );

    let sig = identity.sign(b"lattica").expect("sign");
    lattica_crypto::verify(
        AlgorithmId::MlDsa65,
        &identity.public_key(),
        b"lattica",
        &sig,
    )
    .expect("signature verifies");

    std::fs::remove_file(&path).ok();
}

#[tokio::test]
async fn corrupt_key_file_returns_error() {
    let path = tmp_key_path("corrupt");
    std::fs::write(&path, b"{ not json").expect("write");
    let err = WorkerIdentity::load_or_create(&path).expect_err("garbage must fail");
    assert!(
        matches!(err, WorkerError::Json(_) | WorkerError::Protocol(_)),
        "{err:?}"
    );

    std::fs::write(
        &path,
        br#"{"alg":"ml-dsa-87","secret_key":[1,2,3],"public_key":[4]}"#,
    )
    .expect("write");
    let err = WorkerIdentity::load_or_create(&path).expect_err("wrong alg must fail");
    assert!(matches!(err, WorkerError::Protocol(_)), "{err:?}");

    std::fs::write(
        &path,
        br#"{"alg":"ml-dsa-65","secret_key":[9],"public_key":[4]}"#,
    )
    .expect("write");
    assert!(WorkerIdentity::load_or_create(&path).is_err());

    std::fs::remove_file(&path).ok();
}

// ---------------------------------------------------------------------------
// TLS policy tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn plain_http_policy() {
    let remote = WorkerConfig {
        coordinator_url: "http://example.com:8080".to_owned(),
        ..WorkerConfig::default()
    };
    let err = preflight_tls_policy(&remote)
        .await
        .expect_err("must reject");
    assert!(matches!(err, WorkerError::TlsPolicy(_)), "{err:?}");

    let remote_allowed = WorkerConfig {
        allow_insecure_loopback: true,
        ..remote
    };
    let err = preflight_tls_policy(&remote_allowed)
        .await
        .expect_err("non-loopback must reject");
    assert!(matches!(err, WorkerError::TlsPolicy(_)), "{err:?}");

    let loopback = WorkerConfig {
        coordinator_url: "http://127.0.0.1:9".to_owned(),
        ..WorkerConfig::default()
    };
    let err = preflight_tls_policy(&loopback)
        .await
        .expect_err("must reject");
    assert!(matches!(err, WorkerError::TlsPolicy(_)), "{err:?}");

    let loopback_allowed = WorkerConfig {
        allow_insecure_loopback: true,
        ..loopback
    };
    preflight_tls_policy(&loopback_allowed)
        .await
        .expect("loopback http allowed");

    let bad_scheme = WorkerConfig {
        coordinator_url: "ftp://127.0.0.1".to_owned(),
        allow_insecure_loopback: true,
        ..WorkerConfig::default()
    };
    let err = preflight_tls_policy(&bad_scheme)
        .await
        .expect_err("bad scheme");
    assert!(matches!(err, WorkerError::TlsPolicy(_)), "{err:?}");

    let garbage = WorkerConfig {
        coordinator_url: "not a url".to_owned(),
        ..WorkerConfig::default()
    };
    assert!(preflight_tls_policy(&garbage).await.is_err());
}

#[tokio::test]
async fn https_unreachable_rejected_on_preflight() {
    let config = WorkerConfig {
        coordinator_url: "https://127.0.0.1:1".to_owned(),
        ..WorkerConfig::default()
    };
    let err = preflight_tls_policy(&config)
        .await
        .expect_err("must reject");
    assert!(matches!(err, WorkerError::TlsPolicy(_)), "{err:?}");
}

#[tokio::test]
async fn loopback_http_client_builds() {
    let loopback_allowed = WorkerConfig {
        coordinator_url: "http://127.0.0.1:8080".to_owned(),
        allow_insecure_loopback: true,
        ..WorkerConfig::default()
    };
    let client = build_http_client(&loopback_allowed)
        .await
        .expect("client builds");
    drop(client);

    let strict = WorkerConfig {
        coordinator_url: "http://127.0.0.1:8080".to_owned(),
        ..WorkerConfig::default()
    };
    assert!(build_http_client(&strict).await.is_err());
}

#[tokio::test]
async fn run_worker_rejects_http_before_network() {
    let key_file = tmp_key_path("reject");
    // 192.0.2.0/24 is TEST-NET-1: unroutable, so any network attempt would
    // hang. The TLS policy check must reject it before connecting.
    let config = WorkerConfig {
        allow_insecure_loopback: false,
        max_empty_polls: Some(1),
        ..test_config("http://192.0.2.1:9".to_owned(), key_file.clone())
    };
    let err = tokio::time::timeout(Duration::from_secs(5), run_worker(config))
        .await
        .expect("must not hang on network")
        .expect_err("must reject");
    assert!(matches!(err, WorkerError::TlsPolicy(_)), "{err:?}");
    std::fs::remove_file(&key_file).ok();
}

// ---------------------------------------------------------------------------
// Mock coordinator integration tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn happy_path_single_lease() {
    let (base, state) = spawn_mock(false, false).await;
    let key_file = tmp_key_path("happy");
    let config = test_config(base, key_file.clone());

    let summary = run_worker(config).await.expect("happy path run");

    assert_eq!(summary.worker_id, "mock-worker-1");
    assert_eq!(summary.leases_completed, 1);
    assert!(summary.pieces_uploaded >= 1, "{summary:?}");
    assert_eq!(summary.pieces_accepted, summary.pieces_uploaded);
    assert_eq!(summary.pieces_uploaded, 2, "two units per lease");
    assert!(summary.bytes_downloaded > 0);
    assert_eq!(summary.batch_merkle_roots.len(), 1);
    assert_eq!(summary.batch_merkle_roots[0].len(), 64);
    assert!(
        state.heartbeat_count.load(Ordering::SeqCst) >= 1,
        "heartbeat never called"
    );
    // The mock's upload handler ran Piece::from_bytes, verify_digests,
    // signature verification against the registered worker key, and
    // verify_structure against the exact unit shape, so a passing run proves
    // the weights slice shape matched the unit.
    assert_eq!(state.upload_count.load(Ordering::SeqCst), 2);
    assert_eq!(state.accepted_count.load(Ordering::SeqCst), 2);

    std::fs::remove_file(&key_file).ok();
}

#[tokio::test]
async fn rejects_bad_lease_signature() {
    let (base, state) = spawn_mock(true, false).await;

    let key_file = tmp_key_path("bad-sig");
    let mut config = test_config(base, key_file.clone());
    config.max_leases = None;
    config.lease_poll_interval = Duration::from_millis(5);

    let err = run_worker(config).await.expect_err("bad lease must fail");
    assert!(
        matches!(err, WorkerError::Protocol(_)),
        "unexpected error {err:?}"
    );
    assert_eq!(state.upload_count.load(Ordering::SeqCst), 0);

    std::fs::remove_file(&key_file).ok();
}

#[tokio::test]
async fn stops_after_max_empty_polls() {
    let (base, state) = spawn_mock(false, true).await;
    let key_file = tmp_key_path("empty");
    let mut config = test_config(base, key_file.clone());
    config.max_leases = None;
    config.max_empty_polls = Some(2);
    config.lease_poll_interval = Duration::from_millis(5);

    let summary = run_worker(config).await.expect("empty poll run");
    assert_eq!(summary.leases_completed, 0);
    assert_eq!(summary.pieces_uploaded, 0);
    assert!(summary.batch_merkle_roots.is_empty());
    assert!(state.lease_seq.load(Ordering::SeqCst) >= 2);

    std::fs::remove_file(&key_file).ok();
}

#[test]
fn effective_unit_concurrency_bounds_requests() {
    assert_eq!(lattica_worker::effective_unit_concurrency(1), 1);
    assert_eq!(lattica_worker::effective_unit_concurrency(4), 4);
    assert_eq!(lattica_worker::effective_unit_concurrency(1000), 64);
    assert!((2..=16).contains(&lattica_worker::effective_unit_concurrency(0)));
}

#[tokio::test]
async fn parallel_units_overlap_and_match_sequential_merkle_root() {
    let shared_key = tmp_key_path("parallel-shared-key");
    let (base_seq, st_seq) = spawn_mock_with_load(false, false, 6, 30).await;
    let mut seq_cfg = test_config(base_seq, shared_key.clone());
    seq_cfg.max_batch_units = 6;
    seq_cfg.unit_concurrency = 1;
    let seq_summary = run_worker(seq_cfg).await.expect("sequential run");
    assert_eq!(
        st_seq.peak_uploads.load(Ordering::SeqCst),
        1,
        "sequential peak must be 1"
    );

    let (base_par, st_par) = spawn_mock_with_load(false, false, 6, 30).await;
    let mut par_cfg = test_config(base_par, shared_key.clone());
    par_cfg.max_batch_units = 6;
    par_cfg.unit_concurrency = 4;
    let par_summary = run_worker(par_cfg).await.expect("parallel run");
    let peak_par = st_par.peak_uploads.load(Ordering::SeqCst);
    assert!(
        peak_par >= 2,
        "expected overlapping uploads, got peak {peak_par}"
    );
    assert!(
        peak_par <= 4,
        "unit_concurrency=4 must cap in-flight work at 4, got {peak_par}"
    );

    assert_eq!(seq_summary.pieces_uploaded, par_summary.pieces_uploaded);
    assert_eq!(seq_summary.pieces_accepted, par_summary.pieces_accepted);
    assert_eq!(
        seq_summary.batch_merkle_roots, par_summary.batch_merkle_roots,
        "batch Merkle roots must be deterministic regardless of completion order"
    );
    let _ = std::fs::remove_file(&shared_key);
}

#[tokio::test]
async fn worker_backs_off_on_lease_429_and_recovers() {
    let (base, state) = spawn_mock(false, false).await;
    state.lease_429_remaining.store(2, Ordering::SeqCst);
    let key_file = tmp_key_path("lease-429");
    let mut cfg = test_config(base, key_file.clone());
    cfg.lease_poll_interval = Duration::from_millis(5);
    let summary = run_worker(cfg)
        .await
        .expect("worker must survive transient lease 429s");
    assert_eq!(summary.leases_completed, 1, "{summary:?}");
    assert_eq!(summary.pieces_accepted, 2, "{summary:?}");
    let _ = std::fs::remove_file(&key_file);
}

#[tokio::test]
async fn worker_retries_upload_429_without_spurious_failed_batches() {
    let (base, state) = spawn_mock(false, false).await;
    state.upload_429_remaining.store(1, Ordering::SeqCst);
    let key_file = tmp_key_path("upload-429");
    let mut cfg = test_config(base, key_file.clone());
    cfg.max_leases = Some(1);
    let summary = run_worker(cfg).await.expect("worker run with upload 429");
    assert_eq!(
        summary.leases_completed, 1,
        "first lease should succeed after inline 429 retry: {summary:?}"
    );
    assert_eq!(
        summary.pieces_uploaded, 2,
        "only 2 pieces should be processed once: {summary:?}"
    );
    assert_eq!(summary.pieces_accepted, 2, "{summary:?}");
    let _ = std::fs::remove_file(&key_file);
}
