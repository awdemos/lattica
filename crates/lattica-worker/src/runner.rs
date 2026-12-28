//! The worker runtime loop: registration, lease processing, heartbeats,
//! piece encoding/signing/upload, and per-lease Merkle root bookkeeping.

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use lattica_compute::{Backend, select_backend};
use lattica_core::{AlgorithmId, Bpw, LeaseId, Piece, Tensor, WorkerId, merkle_root_blake3};
use lattica_proto::{
    Client, HeartbeatRequest, LeaseRequest, LeaseUnit, PieceUploadResponse, ProtoError,
    RegisterWorkerRequest, RevocationList, SessionResponse, VerifyChallengeRequest, WorkerCaps,
};
use serde::Deserialize;
use tokio::sync::oneshot;

use crate::config::{WorkerConfig, WorkerError, WorkerRunSummary, effective_unit_concurrency};
use crate::identity::WorkerIdentity;
use crate::tls::{build_http_client, preflight_tls_policy};

/// Number of upload attempts before giving up on a unit.
const UPLOAD_ATTEMPTS: u32 = 5;
/// Consecutive lease signature failures before the run is abandoned.
const MAX_CONSECUTIVE_LEASE_ERRORS: u32 = 5;
/// Consecutive heartbeat failures before the heartbeat task gives up.
const MAX_CONSECUTIVE_HEARTBEAT_ERRORS: u32 = 5;

#[derive(Debug, Deserialize)]
struct ServerKeyInfo {
    // Accept both the serde form ("ml-dsa65") and the doc form ("ml-dsa-65").
    alg: String,
    public_key: Vec<u8>,
    key_id: String,
}

impl ServerKeyInfo {
    fn alg(&self) -> Option<AlgorithmId> {
        let normalized: String = self.alg.chars().filter(|c| *c != '-').collect();
        match normalized.to_ascii_lowercase().as_str() {
            "mldsa65" => Some(AlgorithmId::MlDsa65),
            "mldsa87" => Some(AlgorithmId::MlDsa87),
            "slhdsashake128f" => Some(AlgorithmId::SlhDsaShake128f),
            "ed25519" => Some(AlgorithmId::Ed25519),
            "compositeed25519mldsa65" => Some(AlgorithmId::CompositeEd25519MlDsa65),
            "mlkem768" => Some(AlgorithmId::MlKem768),
            _ => None,
        }
    }
}

/// Run the worker until `max_leases` or `max_empty_polls` is reached if set;
/// with both unset this runs as a daemon until an unrecoverable error.
pub async fn run_worker(config: WorkerConfig) -> Result<WorkerRunSummary, WorkerError> {
    run_until_shutdown(config, std::future::pending()).await
}

/// Run the worker until the `shutdown` future completes or a stop condition
/// in [`WorkerConfig`] is reached. On shutdown the partial summary is
/// returned as `Ok`.
pub async fn run_until_shutdown<F>(
    config: WorkerConfig,
    shutdown: F,
) -> Result<WorkerRunSummary, WorkerError>
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    let summary = Arc::new(Mutex::new(WorkerRunSummary::default()));
    let mut shutdown = std::pin::pin!(shutdown);
    tokio::select! {
        result = run_forever(Arc::new(config), Arc::clone(&summary)) => result,
        _ = &mut shutdown => {
            tracing::info!("shutdown requested; returning partial summary");
            Ok(summary.lock().expect("summary mutex poisoned").clone())
        }
    }
}

async fn run_forever(
    config: Arc<WorkerConfig>,
    summary: Arc<Mutex<WorkerRunSummary>>,
) -> Result<WorkerRunSummary, WorkerError> {
    preflight_tls_policy(&config).await?;
    let http = build_http_client(&config).await?;
    let base = config.coordinator_url.trim_end_matches('/').to_owned();
    let client = Client::with_http_client(&base, http.clone())?;

    let server_public_key = fetch_server_public_key(&http, &base).await?;
    if let Some(pinned) = &config.pinned_server_public_key
        && pinned != &server_public_key
    {
        return Err(WorkerError::Protocol(
            "coordinator public key does not match pinned_server_public_key".to_owned(),
        ));
    }

    let backend = select_backend(config.backend)?;
    let caps = backend.caps();
    let max_bpw = config
        .max_bpw
        .unwrap_or_else(|| Bpw::new(4.0).expect("constant bpw"));
    let worker_caps = WorkerCaps {
        backend: caps.backend,
        memory_bytes: caps.memory_bytes,
        max_bpw,
        features: vec![caps.device],
    };

    let identity = WorkerIdentity::load_or_create(&config.key_file)?;
    let registration = client
        .register_worker(&RegisterWorkerRequest {
            public_key: identity.public_key(),
            sig_alg: AlgorithmId::MlDsa65,
            label: Some(config.label.clone()),
            caps: worker_caps.clone(),
        })
        .await?;
    let challenge_signature = identity.sign(&registration.challenge)?;
    let session = client
        .verify_challenge(&VerifyChallengeRequest {
            worker_id: registration.worker_id.clone(),
            challenge_id: registration.challenge_id.clone(),
            signature: challenge_signature,
        })
        .await?;
    if session.key_id != identity.key_id() {
        return Err(WorkerError::Protocol(format!(
            "session key_id {} does not match worker key_id {}",
            session.key_id,
            identity.key_id()
        )));
    }
    summary.lock().expect("summary mutex poisoned").worker_id = session.worker_id.to_string();
    tracing::info!(worker_id = %session.worker_id, "registered with coordinator");
    let client = Arc::new(client);
    let identity = Arc::new(identity);
    let backend: Arc<dyn Backend> = Arc::from(backend);

    let mut current_batch = config.max_batch_units.max(1);
    let mut empty_polls = 0usize;
    let mut consecutive_lease_errors = 0u32;
    let mut consecutive_failed_batches = 0u32;
    let mut last_batch_error: Option<String> = None;
    let mut leases_completed = 0u64;

    loop {
        thermal_throttle_pause(config.thermal_limit_celsius).await;
        let revocations = client.revocations().await?;
        verify_revocation_list(&server_public_key, &revocations)?;
        if revocations
            .revoked_key_ids
            .iter()
            .any(|id| id == &identity.key_id())
        {
            return Err(WorkerError::Protocol("worker key is revoked".to_owned()));
        }

        let lease_result = client
            .lease_units(&LeaseRequest {
                worker_id: session.worker_id.clone(),
                session_token: session.session_token.clone(),
                max_units: current_batch,
                max_bpw,
                caps: worker_caps.clone(),
            })
            .await;
        let lease_response = match lease_result {
            Ok(response) => response,
            Err(lattica_proto::ProtoError::Api { status, .. })
                if status == 429 || status == 408 =>
            {
                tracing::warn!(
                    status,
                    "lease request rate limited or timed out; backing off"
                );
                tokio::time::sleep(config.lease_poll_interval.max(Duration::from_millis(200)))
                    .await;
                continue;
            }
            Err(lattica_proto::ProtoError::Api { status: 409, .. }) => {
                lattica_proto::LeaseResponse {
                    lease: lattica_proto::SignedLease {
                        lease_id: lattica_core::LeaseId::nil(),
                        job_id: lattica_core::JobId::nil(),
                        worker_id: session.worker_id.clone(),
                        unit_ids: Vec::new(),
                        issued_at_unix: 0,
                        expires_at_unix: 0,
                        batch_nonce: String::new(),
                        key_id: String::new(),
                        signature: Vec::new(),
                    },
                    units: Vec::new(),
                    revocation_url: String::new(),
                }
            }
            Err(err) => return Err(WorkerError::from(err)),
        };

        if lease_response.units.is_empty() {
            empty_polls += 1;
            if let Some(limit) = config.max_empty_polls
                && empty_polls >= limit
            {
                tracing::info!("reached max_empty_polls {limit}");
                break;
            }
            tokio::time::sleep(config.lease_poll_interval).await;
            continue;
        }
        empty_polls = 0;

        let lease = &lease_response.lease;
        let lease_invalid = lattica_crypto::verify(
            AlgorithmId::MlDsa65,
            &server_public_key,
            &lease.signing_bytes(),
            &lease.signature,
        )
        .is_err()
            || lease.expires_at_unix <= unix_now();
        if lease_invalid {
            consecutive_lease_errors += 1;
            tracing::warn!(
                lease_id = %lease.lease_id,
                consecutive = consecutive_lease_errors,
                "lease signature or expiry check failed"
            );
            if consecutive_lease_errors >= MAX_CONSECUTIVE_LEASE_ERRORS {
                return Err(WorkerError::Protocol(
                    "coordinator lease signatures failed verification repeatedly".to_owned(),
                ));
            }
            tokio::time::sleep(config.lease_poll_interval).await;
            continue;
        }

        let lease_id = lease.lease_id.clone();
        let units: Vec<LeaseUnit> = lease_response.units;
        let total = units.len();
        let processed = Arc::new(AtomicU64::new(0));
        let (stop_tx, stop_rx) = oneshot::channel();
        let heartbeat = {
            let hb_client = Client::with_http_client(&base, http.clone())?;
            tokio::spawn(heartbeat_loop(
                hb_client,
                lease_id.clone(),
                session.worker_id.clone(),
                session.session_token.clone(),
                total as f32,
                Arc::clone(&processed),
                config.heartbeat_interval,
                stop_rx,
            ))
        };

        let batch_unit_count = units.len();
        let outcome = process_lease(
            &config, &client, &identity, &backend, &session, &lease_id, units, &processed, &summary,
        )
        .await;

        drop(stop_tx);
        let _ = heartbeat.await;
        if let Err(err) = client.close_lease(&lease_id, &session.session_token).await {
            tracing::warn!(lease_id = %lease_id, error = %err, "failed to close lease cleanly");
        }

        let (uploaded, failures, first_error) = match outcome {
            Ok(summary_tuple) => summary_tuple,
            Err(err) => {
                tracing::warn!(error = %err, "lease processing returned error; applying batch backoff");
                (0, batch_unit_count.max(1), Some(format!("{err}")))
            }
        };
        if uploaded > 0 || failures == 0 {
            consecutive_failed_batches = 0;
        } else {
            consecutive_failed_batches += 1;
            last_batch_error = first_error;
        }
        consecutive_lease_errors = 0;
        if failures > 0 {
            current_batch = (current_batch / 2).max(1);
            if uploaded == 0 {
                if consecutive_failed_batches >= MAX_CONSECUTIVE_LEASE_ERRORS {
                    return Err(WorkerError::Protocol(format!(
                        "{consecutive_failed_batches} consecutive leases failed every unit; last lease {lease_id}; last error: {}",
                        last_batch_error.as_deref().unwrap_or("unknown")
                    )));
                }
                tokio::time::sleep(config.lease_poll_interval).await;
                continue;
            }
        } else {
            current_batch = (current_batch.saturating_mul(2)).min(config.max_batch_units.max(1));
        }

        leases_completed += 1;
        summary
            .lock()
            .expect("summary mutex poisoned")
            .leases_completed = leases_completed;
        if let Some(limit) = config.max_leases
            && leases_completed >= limit as u64
        {
            tracing::info!("reached max_leases {limit}");
            break;
        }
        tokio::time::sleep(config.lease_poll_interval).await;
    }

    Ok(summary.lock().expect("summary mutex poisoned").clone())
}

/// Process one lease's units. Returns `(pieces_uploaded, unit_failures)` for
/// this lease; the batch Merkle root is signed and appended to the summary
/// when at least one piece was produced.
#[allow(clippy::too_many_arguments)]
async fn process_lease(
    config: &Arc<WorkerConfig>,
    client: &Arc<Client>,
    identity: &Arc<WorkerIdentity>,
    backend: &Arc<dyn Backend>,
    session: &SessionResponse,
    lease_id: &LeaseId,
    units: Vec<LeaseUnit>,
    processed: &AtomicU64,
    summary: &Arc<Mutex<WorkerRunSummary>>,
) -> Result<(u64, usize, Option<String>), WorkerError> {
    let concurrency = effective_unit_concurrency(config.unit_concurrency);
    let total_units = units.len();
    let mut task_panics: Vec<String> = Vec::new();
    let mut results: Vec<Option<Result<Piece, WorkerError>>> = Vec::with_capacity(total_units);
    results.resize_with(total_units, || None);

    // Process bounded chunks concurrently via JoinSet, then fold results in
    // original unit order so leaves and Merkle roots never depend on task
    // completion order. Concurrent I/O and encoding run in bounded chunks.
    let mut chunk_start = 0usize;
    while chunk_start < total_units {
        let chunk_end = (chunk_start + concurrency).min(total_units);
        let mut join_set = tokio::task::JoinSet::new();
        for (offset, lease_unit) in units[chunk_start..chunk_end].iter().enumerate() {
            let idx = chunk_start + offset;
            let cfg = Arc::clone(config);
            let cl = Arc::clone(client);
            let id = Arc::clone(identity);
            let be = Arc::clone(backend);
            let sess = session.clone();
            let lid = lease_id.clone();
            let lu = lease_unit.clone();
            let sum = Arc::clone(summary);
            join_set.spawn(async move {
                let res = process_unit(&cfg, &cl, &id, be.as_ref(), &sess, &lid, &lu, &sum).await;
                (idx, res)
            });
        }
        while let Some(joined) = join_set.join_next().await {
            match joined {
                Ok((idx, res)) => results[idx] = Some(res),
                Err(join_err) => {
                    task_panics.push(join_err.to_string());
                }
            }
        }
        chunk_start = chunk_end;
    }

    let mut leaves: Vec<[u8; 32]> = Vec::new();
    let mut uploaded = 0u64;
    let mut failures = 0usize;
    let mut first_error: Option<String> = None;
    for (idx, res) in results.into_iter().enumerate() {
        match res {
            Some(Ok(piece)) => {
                uploaded += 1;
                leaves.push(piece.header.blake3);
            }
            Some(Err(err)) => {
                failures += 1;
                if first_error.is_none() {
                    first_error = Some(format!(
                        "{} in lease {}: {err}",
                        units[idx].unit.id, lease_id
                    ));
                }
                tracing::warn!(
                    unit_id = %units[idx].unit.id,
                    lease_id = %lease_id,
                    error = %err,
                    "unit processing failed"
                );
            }
            None => {
                failures += 1;
                if first_error.is_none() {
                    first_error = Some(format!(
                        "{} in lease {}: task missing",
                        units[idx].unit.id, lease_id
                    ));
                }
            }
        }
        processed.fetch_add(1, Ordering::Relaxed);
    }

    if !leaves.is_empty() {
        let root = merkle_root_blake3(&leaves);
        let signature = identity.sign(&root)?;
        lattica_crypto::verify(
            AlgorithmId::MlDsa65,
            &identity.public_key(),
            &root,
            &signature,
        )
        .map_err(|e| {
            WorkerError::Protocol(format!("batch Merkle root self-signature failed: {e}"))
        })?;
        summary
            .lock()
            .expect("summary mutex poisoned")
            .batch_merkle_roots
            .push(hex::encode(root));
    }
    Ok((uploaded, failures, first_error))
}

/// Download, decode, encode, sign, and upload one unit. Returns the signed
/// piece when the upload got a successful HTTP response (accepted or not).
#[allow(clippy::too_many_arguments)]
async fn process_unit(
    config: &WorkerConfig,
    client: &Client,
    identity: &WorkerIdentity,
    backend: &dyn Backend,
    session: &SessionResponse,
    lease_id: &LeaseId,
    lease_unit: &LeaseUnit,
    summary: &Mutex<WorkerRunSummary>,
) -> Result<Piece, WorkerError> {
    let unit = &lease_unit.unit;
    let weights_bytes = client.download_blob(&lease_unit.weights_url).await?;
    let hessian_bytes = client.download_blob(&lease_unit.hessian_url).await?;
    bump_bytes_downloaded(summary, (weights_bytes.len() + hessian_bytes.len()) as u64);

    let weights = Tensor::from_bf16_bytes(unit.shape(), &weights_bytes)?;
    let hessian = decode_cholesky(unit.cols, &hessian_bytes)?;

    let mut piece = backend.encode_unit(unit, &weights, &hessian)?;
    piece.header.key_id = session.key_id.clone();
    piece.header.sig_alg = AlgorithmId::MlDsa65;
    if config.poison_pieces && !piece.codes.is_empty() {
        piece.codes[0] = piece.codes[0].wrapping_add(1);
    }
    piece.recompute_digests();
    piece.signature = identity.sign(&piece.signing_bytes())?;

    let response = upload_with_retry(client, lease_unit, session, lease_id, &piece).await?;
    bump_pieces_uploaded(summary);
    if response.accepted {
        bump_pieces_accepted(summary);
    } else {
        tracing::warn!(
            unit_id = %unit.id,
            status = %response.status,
            message = ?response.message,
            "coordinator rejected uploaded piece"
        );
    }
    Ok(piece)
}

async fn upload_with_retry(
    client: &Client,
    lease_unit: &LeaseUnit,
    session: &SessionResponse,
    lease_id: &LeaseId,
    piece: &Piece,
) -> Result<PieceUploadResponse, ProtoError> {
    let mut delay = Duration::from_millis(200);
    let mut attempt = 0;
    loop {
        attempt += 1;
        match client
            .upload_piece(&lease_unit.unit.id, &session.session_token, lease_id, piece)
            .await
        {
            Ok(resp) => return Ok(resp),
            Err(err) => {
                let transient = match &err {
                    ProtoError::Http(_) => true,
                    ProtoError::Api { status, .. } => {
                        *status == 429 || *status == 408 || !matches!(status, 400..=499)
                    }
                    _ => false,
                };
                if !transient || attempt >= UPLOAD_ATTEMPTS {
                    return Err(err);
                }
                tracing::warn!(
                    unit_id = %lease_unit.unit.id,
                    attempt,
                    error = %err,
                    "upload failed; retrying"
                );
                tokio::time::sleep(delay).await;
                delay *= 2;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn heartbeat_loop(
    client: Client,
    lease_id: LeaseId,
    worker_id: WorkerId,
    session_token: String,
    total_units: f32,
    processed: Arc<AtomicU64>,
    interval: Duration,
    mut stop: oneshot::Receiver<()>,
) {
    let mut consecutive_failures = 0u32;
    loop {
        // Always send at least one heartbeat immediately so a short lease
        // still reports progress.
        let done = processed.load(Ordering::Relaxed);
        let request = HeartbeatRequest {
            worker_id: worker_id.clone(),
            session_token: session_token.clone(),
            progress: if total_units > 0.0 {
                ((done as f64) / f64::from(total_units)).min(1.0) as f32
            } else {
                0.0
            },
            processed_units: done,
        };
        match client.heartbeat(&lease_id, &request).await {
            Ok(_) => consecutive_failures = 0,
            Err(ProtoError::Api { status: 409, .. }) => {
                // Lease closed or reclaimed on the server; main loop owns next steps.
                break;
            }
            Err(err) => {
                consecutive_failures += 1;
                tracing::warn!(
                    lease_id = %lease_id,
                    consecutive_failures,
                    error = %err,
                    "heartbeat failed"
                );
                if consecutive_failures >= MAX_CONSECUTIVE_HEARTBEAT_ERRORS {
                    break;
                }
            }
        }
        tokio::select! {
            _ = &mut stop => break,
            _ = tokio::time::sleep(interval) => {}
        }
    }
}

async fn fetch_server_public_key(
    http: &reqwest::Client,
    base: &str,
) -> Result<Vec<u8>, WorkerError> {
    let response = http.get(format!("{base}/api/server-key")).send().await?;
    if !response.status().is_success() {
        return Err(WorkerError::Protocol(format!(
            "server key endpoint returned HTTP {}",
            response.status()
        )));
    }
    let info: ServerKeyInfo = response.json().await?;
    if info.alg() != Some(AlgorithmId::MlDsa65) {
        return Err(WorkerError::Protocol(format!(
            "server signing key uses algorithm {:?}, expected ml-dsa-65",
            info.alg
        )));
    }
    let expected_key_id = lattica_crypto::key_id(AlgorithmId::MlDsa65, &info.public_key);
    if info.key_id != expected_key_id {
        return Err(WorkerError::Protocol(format!(
            "server key_id {} does not match key bytes ({expected_key_id})",
            info.key_id
        )));
    }
    Ok(info.public_key)
}

fn verify_revocation_list(
    server_public_key: &[u8],
    revocations: &RevocationList,
) -> Result<(), WorkerError> {
    lattica_crypto::verify(
        AlgorithmId::MlDsa65,
        server_public_key,
        &revocations.signing_bytes(),
        &revocations.signature,
    )
    .map_err(|e| {
        WorkerError::Protocol(format!(
            "revocation list signature verification failed: {e}"
        ))
    })?;
    if revocations.expires_at_unix + 60 < unix_now() {
        tracing::warn!(
            expires_at_unix = revocations.expires_at_unix,
            "revocation list appears stale"
        );
    }
    Ok(())
}

fn decode_cholesky(input_dim: usize, bytes: &[u8]) -> Result<Tensor, WorkerError> {
    let expected = input_dim
        .checked_mul(input_dim)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| WorkerError::Protocol("hessian dimension overflow".to_owned()))?;
    if bytes.len() != expected {
        return Err(WorkerError::Protocol(format!(
            "hessian blob is {} bytes, expected {expected} for a {input_dim}x{input_dim} f32 Cholesky factor",
            bytes.len()
        )));
    }
    let data = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    Ok(Tensor::new(vec![input_dim, input_dim], data)?)
}

fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn bump_bytes_downloaded(summary: &Mutex<WorkerRunSummary>, delta: u64) {
    let mut s = summary.lock().expect("summary mutex poisoned");
    s.bytes_downloaded = s.bytes_downloaded.saturating_add(delta);
}

fn bump_pieces_uploaded(summary: &Mutex<WorkerRunSummary>) {
    let mut s = summary.lock().expect("summary mutex poisoned");
    s.pieces_uploaded = s.pieces_uploaded.saturating_add(1);
}

fn bump_pieces_accepted(summary: &Mutex<WorkerRunSummary>) {
    let mut s = summary.lock().expect("summary mutex poisoned");
    s.pieces_accepted = s.pieces_accepted.saturating_add(1);
}

async fn thermal_throttle_pause(limit: Option<f32>) {
    let Some(limit_c) = limit else { return };
    let Ok(entries) = std::fs::read_dir("/sys/class/thermal") else {
        return;
    };
    let mut hottest: Option<f32> = None;
    for entry in entries.flatten() {
        if !entry
            .file_name()
            .to_string_lossy()
            .starts_with("thermal_zone")
        {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(entry.path().join("temp")) else {
            continue;
        };
        if let Ok(milli_c) = raw.trim().parse::<f32>() {
            let c = milli_c / 1000.0;
            hottest = Some(hottest.map_or(c, |prev| prev.max(c)));
        }
    }
    if let Some(temp) = hottest
        && temp >= limit_c
    {
        tracing::warn!(
            temp_c = temp,
            limit_c,
            "thermal limit reached; throttling before next lease"
        );
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_cholesky_roundtrip_and_validation() {
        let dim = 4;
        let mut bytes = Vec::new();
        for i in 0..dim * dim {
            bytes.extend_from_slice(&((i as f32) * 0.25).to_le_bytes());
        }
        let tensor = decode_cholesky(dim, &bytes).expect("decode");
        assert_eq!(tensor.shape, vec![dim, dim]);
        assert_eq!(tensor.data[3], 0.75);

        let err = decode_cholesky(dim, &bytes[..bytes.len() - 4]).expect_err("short blob");
        assert!(matches!(err, WorkerError::Protocol(_)));

        let err = decode_cholesky(0, &bytes).expect_err("zero dim with bytes");
        assert!(matches!(err, WorkerError::Protocol(_)));
    }

    #[test]
    fn server_key_info_parses_contract_shape() {
        let doc: ServerKeyInfo =
            serde_json::from_str(r#"{"alg":"ml-dsa-65","public_key":[1,2,3],"key_id":"abc"}"#)
                .expect("parse doc form");
        assert_eq!(doc.alg(), Some(AlgorithmId::MlDsa65));
        assert_eq!(doc.key_id, "abc");

        let serde_form = serde_json::from_str::<ServerKeyInfo>(
            r#"{"alg":"ml-dsa65","public_key":[1,2,3],"key_id":"abc"}"#,
        )
        .expect("parse serde form");
        assert_eq!(serde_form.alg(), Some(AlgorithmId::MlDsa65));

        let bad = serde_json::from_str::<ServerKeyInfo>(
            r#"{"alg":"rsa-4096","public_key":[1],"key_id":"abc"}"#,
        )
        .expect("parse");
        assert_eq!(bad.alg(), None);
    }
}
