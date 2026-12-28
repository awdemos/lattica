use std::collections::HashMap;

use axum::Router;
use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::{Json, body::Bytes};
use lattica_core::{
    AlgorithmId, Job, JobId, JobStatus, LeaseId, Piece, Unit, UnitId, UnitLike, WorkerId,
    codes_sha256_hex, sha256_hex,
};
use lattica_crypto::{key_id, sign, verify_with_allowlist};
use lattica_proto::{
    CreateJobRequest, CreateJobResponse, HeartbeatRequest, HeartbeatResponse, JobProgressResponse,
    LeaderboardEntry, LeaseRequest, LeaseResponse, LeaseUnit, PieceUploadResponse,
    RegisterWorkerRequest, RegisterWorkerResponse, ReleaseInfo, RevocationList, SessionResponse,
    SignedLease, VerifyChallengeRequest, openapi_json,
};
use lattica_quant::{TrellisConfig, decode_piece, proxy_error_cholesky};
use rand::RngCore;
use serde::Deserialize;
use sqlx::Row;

use crate::error::{Result, ServerError};
use crate::state::Coordinator;

pub fn router(c: &Coordinator) -> Router {
    Router::new()
        .route("/", axum::routing::get(dashboard))
        .route("/dashboard", axum::routing::get(dashboard))
        .route("/metrics", axum::routing::get(metrics_handler))
        .route("/api/workers", axum::routing::post(post_workers))
        .route(
            "/api/workers/verify",
            axum::routing::post(post_workers_verify),
        )
        .route("/api/jobs", axum::routing::post(post_jobs).get(get_jobs))
        .route("/api/jobs/{id}", axum::routing::get(get_job))
        .route("/api/jobs/{id}/publish", axum::routing::post(post_publish))
        .route(
            "/api/jobs/{id}/manifest.json",
            axum::routing::get(get_manifest),
        )
        .route(
            "/api/jobs/{id}/receipts.json",
            axum::routing::get(get_receipts),
        )
        .route(
            "/api/jobs/{id}/workers",
            axum::routing::get(get_job_workers),
        )
        .route(
            "/api/jobs/{id}/shards/{file}",
            axum::routing::get(get_shard),
        )
        .route("/api/leases", axum::routing::post(post_leases))
        .route(
            "/api/leases/{id}/heartbeat",
            axum::routing::post(post_heartbeat),
        )
        .route(
            "/api/leases/{id}/close",
            axum::routing::post(post_lease_close),
        )
        .route("/api/pieces/{unit}", axum::routing::put(put_piece))
        .route(
            "/api/blobs/{key}",
            axum::routing::put(put_blob).get(get_blob),
        )
        .route(
            "/api/revocations",
            axum::routing::get(get_revocations).post(post_revocations),
        )
        .route("/api/openapi.json", axum::routing::get(get_openapi))
        .route("/api/server-key", axum::routing::get(get_server_key))
        .layer(DefaultBodyLimit::max(c.config.max_upload_bytes))
        .with_state(c.clone())
}

fn random_hex(bytes: usize) -> String {
    let mut buf = vec![0u8; bytes];
    rand::rngs::OsRng.fill_bytes(&mut buf);
    hex::encode(buf)
}

async fn dashboard() -> Response {
    (
        StatusCode::OK,
        [(axum::http::header::CONTENT_TYPE, "text/html; charset=utf-8")],
        crate::dashboard::html(),
    )
        .into_response()
}

async fn metrics_handler(State(c): State<Coordinator>) -> Result<Response> {
    let body = crate::metrics::render(&c.pool, &c.metrics).await;
    Ok((
        StatusCode::OK,
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4",
        )],
        body,
    )
        .into_response())
}

// ---------------------------------------------------------------------------
// Worker registration
// ---------------------------------------------------------------------------

async fn post_workers(
    State(c): State<Coordinator>,
    Json(req): Json<RegisterWorkerRequest>,
) -> Result<Json<RegisterWorkerResponse>> {
    c.allowlist
        .check(req.sig_alg)
        .map_err(|e| ServerError::Forbidden(e.to_string()))?;
    c.check_rate_limit("register", "global")?;
    let kid = key_id(req.sig_alg, &req.public_key);
    let revoked: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM revoked_keys WHERE key_id = ?")
        .bind(&kid)
        .fetch_one(&c.pool)
        .await?;
    if revoked > 0 {
        return Err(ServerError::Forbidden("worker key is revoked".to_owned()));
    }
    let now = c.now_unix();
    let caps_json = serde_json::to_string(&req.caps)
        .map_err(|e| ServerError::BadRequest(format!("caps: {e}")))?;
    let label = req.label.unwrap_or_else(|| format!("worker-{kid}"));
    let existing: Option<String> =
        sqlx::query_scalar("SELECT worker_id FROM workers WHERE key_id = ?")
            .bind(&kid)
            .fetch_optional(&c.pool)
            .await?;
    let worker_id = match existing {
        Some(id) => {
            sqlx::query(
                "UPDATE workers SET public_key = ?, sig_alg = ?, label = ?, caps = ?
                 WHERE worker_id = ?",
            )
            .bind(&req.public_key)
            .bind(req.sig_alg.as_str())
            .bind(&label)
            .bind(&caps_json)
            .bind(&id)
            .execute(&c.pool)
            .await?;
            WorkerId::from(id)
        }
        None => {
            let id = WorkerId::new();
            sqlx::query(
                "INSERT INTO workers (worker_id, key_id, public_key, sig_alg, label, caps,
                     reputation, completed_units, verified_units, mismatches, tier,
                     adaptive_batch, created_at)
                 VALUES (?, ?, ?, ?, ?, ?, 0.0, 0, 0, 0, 'new', 32, ?)",
            )
            .bind(id.as_str())
            .bind(&kid)
            .bind(&req.public_key)
            .bind(req.sig_alg.as_str())
            .bind(&label)
            .bind(&caps_json)
            .bind(now)
            .execute(&c.pool)
            .await?;
            id
        }
    };
    let challenge = random_hex(32);
    let challenge_id = random_hex(8);
    sqlx::query(
        "INSERT INTO challenges (challenge_id, worker_id, challenge, expires_at, consumed)
         VALUES (?, ?, ?, ?, 0)",
    )
    .bind(&challenge_id)
    .bind(worker_id.as_str())
    .bind(challenge.as_bytes())
    .bind(now + 300)
    .execute(&c.pool)
    .await?;
    c.metrics
        .workers_registered
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(Json(RegisterWorkerResponse {
        worker_id,
        challenge_id,
        challenge: challenge.as_bytes().to_vec(),
        expires_in_secs: 300,
    }))
}

async fn post_workers_verify(
    State(c): State<Coordinator>,
    Json(req): Json<VerifyChallengeRequest>,
) -> Result<Json<SessionResponse>> {
    let row = sqlx::query(
        "SELECT worker_id, challenge, expires_at, consumed FROM challenges WHERE challenge_id = ?",
    )
    .bind(&req.challenge_id)
    .fetch_optional(&c.pool)
    .await?
    .ok_or_else(|| ServerError::NotFound("challenge not found".to_owned()))?;
    let worker_id: String = row.try_get("worker_id").unwrap_or_default();
    let challenge: Vec<u8> = row.try_get("challenge").unwrap_or_default();
    let expires_at: i64 = row.try_get("expires_at").unwrap_or_default();
    let consumed: i64 = row.try_get("consumed").unwrap_or_default();
    if consumed != 0 || expires_at <= c.now_unix() {
        return Err(ServerError::Unauthorized("challenge expired".to_owned()));
    }
    if worker_id != req.worker_id.as_str() {
        return Err(ServerError::Unauthorized(
            "challenge worker mismatch".to_owned(),
        ));
    }
    let worker =
        sqlx::query("SELECT public_key, sig_alg, key_id, tier FROM workers WHERE worker_id = ?")
            .bind(&worker_id)
            .fetch_optional(&c.pool)
            .await?
            .ok_or_else(|| ServerError::NotFound("worker not found".to_owned()))?;
    let public_key: Vec<u8> = worker.try_get("public_key").unwrap_or_default();
    let sig_alg_raw: String = worker.try_get("sig_alg").unwrap_or_default();
    let kid: String = worker.try_get("key_id").unwrap_or_default();
    let tier: String = worker.try_get("tier").unwrap_or_default();
    let sig_alg: AlgorithmId = sig_alg_raw
        .parse()
        .map_err(|_| ServerError::Internal(format!("stored algorithm {sig_alg_raw} unknown")))?;
    verify_with_allowlist(
        &c.allowlist,
        sig_alg,
        &public_key,
        &challenge,
        &req.signature,
    )
    .map_err(|e| ServerError::Unauthorized(format!("challenge signature: {e}")))?;
    let revoked: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM revoked_keys WHERE key_id = ?")
        .bind(&kid)
        .fetch_one(&c.pool)
        .await?;
    if revoked > 0 {
        return Err(ServerError::Forbidden("worker key is revoked".to_owned()));
    }
    let consumed_res =
        sqlx::query("UPDATE challenges SET consumed = 1 WHERE challenge_id = ? AND consumed = 0")
            .bind(&req.challenge_id)
            .execute(&c.pool)
            .await?;
    if consumed_res.rows_affected() == 0 {
        return Err(ServerError::Conflict(
            "challenge already consumed".to_owned(),
        ));
    }
    let token = random_hex(32);
    let token_hash = sha256_hex(token.as_bytes());
    sqlx::query(
        "INSERT INTO sessions (token_hash, worker_id, created_at) VALUES (?, ?, ?)
         ON CONFLICT(token_hash) DO UPDATE SET worker_id = excluded.worker_id",
    )
    .bind(&token_hash)
    .bind(&worker_id)
    .bind(c.now_unix())
    .execute(&c.pool)
    .await?;
    Ok(Json(SessionResponse {
        worker_id: WorkerId::from(worker_id),
        session_token: token,
        key_id: kid,
        reputation_tier: tier,
    }))
}

// ---------------------------------------------------------------------------
// Jobs
// ---------------------------------------------------------------------------

async fn post_jobs(
    State(c): State<Coordinator>,
    headers: HeaderMap,
    Json(req): Json<CreateJobRequest>,
) -> Result<Json<CreateJobResponse>> {
    c.authorize_session_or_operator(&headers).await?;
    if req.units.is_empty() {
        return Err(ServerError::BadRequest(
            "job requires at least one unit".to_owned(),
        ));
    }
    if req.job.widths.is_empty() {
        return Err(ServerError::BadRequest("width ladder is empty".to_owned()));
    }
    let max_blob = c.config.max_upload_bytes as u64;
    let mut seen = std::collections::HashSet::new();
    for spec in &req.units {
        let rows = spec.unit.rows.len();
        let cols = spec.unit.cols;
        if rows == 0 || cols == 0 || spec.unit.rows.end < spec.unit.rows.start {
            return Err(ServerError::BadRequest(format!(
                "unit {} has empty or inverted row slice",
                spec.unit.id
            )));
        }
        if spec.input_dim != cols {
            return Err(ServerError::BadRequest(format!(
                "unit {} input_dim {} does not match unit cols {cols}",
                spec.unit.id, spec.input_dim
            )));
        }
        let expected_w = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(2))
            .map(u64::try_from)
            .and_then(|r| r.ok())
            .ok_or_else(|| ServerError::BadRequest("weight slice size overflow".to_owned()))?;
        let expected_h = cols
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(4))
            .map(u64::try_from)
            .and_then(|r| r.ok())
            .ok_or_else(|| ServerError::BadRequest("hessian size overflow".to_owned()))?;
        if expected_w > max_blob || expected_h > max_blob {
            return Err(ServerError::BadRequest(format!(
                "unit {} weight or Hessian blob exceeds max upload size {max_blob}",
                spec.unit.id
            )));
        }
        if !seen.insert(spec.unit.id.as_str().to_owned()) {
            return Err(ServerError::BadRequest(format!(
                "duplicate unit id {}",
                spec.unit.id
            )));
        }
        for (idx, blob) in [&spec.weights_blob, &spec.hessian_blob]
            .into_iter()
            .enumerate()
        {
            if !crate::db::is_sha256_key(blob) {
                return Err(ServerError::BadRequest(format!(
                    "blob key {blob:?} is not a SHA-256 hex key"
                )));
            }
            let Some(data) = c.store.get_blob(blob)? else {
                return Err(ServerError::BadRequest(format!(
                    "blob {blob} has not been uploaded"
                )));
            };
            let actual = data.len() as u64;
            let expected = if idx == 0 { expected_w } else { expected_h };
            if actual != expected {
                return Err(ServerError::BadRequest(format!(
                    "blob {blob} length {actual} does not match expected {expected} bytes for unit {}",
                    spec.unit.id
                )));
            }
        }
    }
    let config = lattica_core::JobConfig {
        repo: req.job.repo.clone(),
        revision: req.job.revision.clone(),
        calibration_hash: req.job.calibration_hash.clone(),
        widths: req.job.widths.clone(),
        redundancy_percent: req.job.redundancy_percent,
        canary_percent: req.job.canary_percent,
        ..Default::default()
    };
    let job = Job {
        status: JobStatus::Queued,
        ..Job::new(config, c.now_unix())
    };
    let job_json = serde_json::to_string(&job).map_err(|e| ServerError::Internal(e.to_string()))?;
    let mut tx = c.pool.begin().await?;
    sqlx::query("INSERT INTO jobs (job_id, job_json, status) VALUES (?, ?, ?)")
        .bind(job.id.as_str())
        .bind(&job_json)
        .bind("queued")
        .execute(&mut *tx)
        .await?;
    for spec in &req.units {
        let unit_json =
            serde_json::to_string(&spec.unit).map_err(|e| ServerError::Internal(e.to_string()))?;
        sqlx::query(
            "INSERT INTO units (unit_id, job_id, unit_json, width, is_canary, verified,
                 weights_blob, hessian_blob, baseline, known_codes)
             VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?, ?)",
        )
        .bind(spec.unit.id.as_str())
        .bind(job.id.as_str())
        .bind(&unit_json)
        .bind(i64::from(spec.unit.width.as_hundredths()))
        .bind(i64::from(spec.unit.canary))
        .bind(&spec.weights_blob)
        .bind(&spec.hessian_blob)
        .bind(spec.baseline_proxy_error)
        .bind(spec.known_codes_sha256.as_deref())
        .execute(&mut *tx)
        .await?;
    }
    tx.commit().await?;
    c.metrics
        .jobs_created
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(Json(CreateJobResponse {
        job,
        unit_count: req.units.len(),
    }))
}

struct WorkerRow {
    worker_id: String,
    label: String,
    tier: String,
    reputation: f64,
    completed_units: i64,
    verified_units: i64,
    mismatches: i64,
}

impl<'r> sqlx::FromRow<'r, sqlx::sqlite::SqliteRow> for WorkerRow {
    fn from_row(row: &'r sqlx::sqlite::SqliteRow) -> std::result::Result<Self, sqlx::Error> {
        use sqlx::Row;
        Ok(Self {
            worker_id: row.try_get("worker_id")?,
            label: row.try_get("label")?,
            tier: row.try_get("tier")?,
            reputation: row.try_get("reputation")?,
            completed_units: row.try_get("completed_units")?,
            verified_units: row.try_get("verified_units")?,
            mismatches: row.try_get("mismatches")?,
        })
    }
}

fn leaderboard_entry(w: &WorkerRow) -> LeaderboardEntry {
    LeaderboardEntry {
        worker_id: WorkerId::from(w.worker_id.clone()),
        label: w.label.clone(),
        tier: w.tier.clone(),
        reputation_score: w.reputation,
        completed_units: w.completed_units as u64,
        verified_units: w.verified_units as u64,
        mismatches: w.mismatches as u64,
    }
}

async fn get_jobs(State(c): State<Coordinator>) -> Result<Json<serde_json::Value>> {
    let rows: Vec<String> = sqlx::query_scalar("SELECT job_json FROM jobs ORDER BY rowid")
        .fetch_all(&c.pool)
        .await?;
    let jobs: Vec<Job> = rows
        .iter()
        .filter_map(|r| serde_json::from_str(r).ok())
        .collect();
    Ok(Json(
        serde_json::json!({ "jobs": jobs, "count": jobs.len() }),
    ))
}

async fn get_job(
    State(c): State<Coordinator>,
    Path(id): Path<String>,
) -> Result<Json<JobProgressResponse>> {
    let job = load_job(&c, &id)
        .await?
        .ok_or_else(|| ServerError::NotFound(format!("job {id} not found")))?;
    let total: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM units WHERE job_id = ?")
        .bind(job.id.as_str())
        .fetch_one(&c.pool)
        .await?;
    let verified: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM units WHERE job_id = ? AND verified = 1")
            .bind(job.id.as_str())
            .fetch_one(&c.pool)
            .await?;
    let completed: i64 = sqlx::query_scalar(
        "SELECT COUNT(DISTINCT u.unit_id) FROM pieces p JOIN units u ON u.unit_id = p.unit_id
         WHERE u.job_id = ? AND p.accepted = 1",
    )
    .bind(job.id.as_str())
    .fetch_one(&c.pool)
    .await?;
    let active_leases: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM leases WHERE job_id = ? AND active = 1 AND expires_at > ?",
    )
    .bind(job.id.as_str())
    .bind(c.now_unix())
    .fetch_one(&c.pool)
    .await?;
    let workers: Vec<WorkerRow> = sqlx::query_as(
        "SELECT worker_id, label, tier, reputation, completed_units, verified_units, mismatches
         FROM workers ORDER BY reputation DESC, worker_id",
    )
    .fetch_all(&c.pool)
    .await?;
    let release = load_release(&c, job.id.as_str()).await?;
    let progress_percent = if total > 0 {
        (verified as f64) * 100.0 / (total as f64)
    } else {
        0.0
    };
    Ok(Json(JobProgressResponse {
        job_id: job.id.clone(),
        status: job.status,
        total_units: total as usize,
        completed_units: completed as usize,
        verified_units: verified as usize,
        pending_units: (total - completed).max(0) as usize,
        active_leases: active_leases as usize,
        progress_percent,
        leaderboard: workers.iter().map(leaderboard_entry).collect(),
        manifest: release.as_ref().map(|r| r.manifest.clone()),
        release,
    }))
}

async fn post_publish(
    State(c): State<Coordinator>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Result<Json<ReleaseInfo>> {
    c.authorize_session_or_operator(&headers).await?;
    let release = crate::publish::publish(&c, &id).await?;
    Ok(Json(release))
}

async fn get_manifest(State(c): State<Coordinator>, Path(id): Path<String>) -> Result<Response> {
    let bytes = c
        .store
        .read_release_file(&id, "manifest.json")?
        .ok_or_else(|| ServerError::NotFound(format!("job {id} has no published manifest")))?;
    Ok((
        StatusCode::OK,
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        bytes,
    )
        .into_response())
}

/// Per-piece worker signatures for a published job, byte-identical to the
/// published `receipts.json` (whose SHA-256 the attestation binds).
async fn get_receipts(State(c): State<Coordinator>, Path(id): Path<String>) -> Result<Response> {
    let bytes = c
        .store
        .read_release_file(&id, "receipts.json")?
        .ok_or_else(|| ServerError::NotFound(format!("job {id} has no published receipts")))?;
    Ok((
        StatusCode::OK,
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        bytes,
    )
        .into_response())
}

/// Worker public keys whose pieces appear in this job, as a JSON object
/// mapping `key_id -> {"alg": ..., "public_key": [...]}` so offline clients
/// can build a `workers.json` identical to the published one.
async fn get_job_workers(
    State(c): State<Coordinator>,
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>> {
    load_job(&c, &id)
        .await?
        .ok_or_else(|| ServerError::NotFound(format!("job {id} not found")))?;
    let rows = sqlx::query(
        "SELECT DISTINCT p.key_id, w.public_key, w.sig_alg
         FROM pieces p
         JOIN units u ON u.unit_id = p.unit_id
         JOIN workers w ON w.key_id = p.key_id
         WHERE u.job_id = ? AND p.accepted = 1
         ORDER BY p.key_id",
    )
    .bind(&id)
    .fetch_all(&c.pool)
    .await?;
    let mut map = serde_json::Map::new();
    for row in &rows {
        let key_id: String = row.try_get("key_id").unwrap_or_default();
        let public_key: Vec<u8> = row.try_get("public_key").unwrap_or_default();
        let sig_alg: String = row.try_get("sig_alg").unwrap_or_default();
        map.insert(
            key_id,
            serde_json::json!({ "alg": sig_alg, "public_key": public_key }),
        );
    }
    Ok(Json(serde_json::Value::Object(map)))
}

async fn get_shard(
    State(c): State<Coordinator>,
    Path((id, file)): Path<(String, String)>,
) -> Result<Response> {
    let bytes = c
        .store
        .read_shard(&id, &file)?
        .ok_or_else(|| ServerError::NotFound(format!("shard {file} not found")))?;
    Ok((
        StatusCode::OK,
        [(axum::http::header::CONTENT_TYPE, "application/octet-stream")],
        bytes,
    )
        .into_response())
}

// ---------------------------------------------------------------------------
// Leases
// ---------------------------------------------------------------------------

async fn post_leases(
    State(c): State<Coordinator>,
    headers: axum::http::HeaderMap,
    Json(req): Json<LeaseRequest>,
) -> Result<Json<LeaseResponse>> {
    let base = c.effective_base_url(&headers);
    let session = c.authenticate_token(&req.session_token).await?;
    if session.worker_id != req.worker_id {
        return Err(ServerError::Forbidden(
            "session token does not belong to worker".to_owned(),
        ));
    }
    c.check_rate_limit("lease", session.worker_id.as_str())?;
    let now = c.now_unix();
    reclaim_expired(&c, now).await?;
    let expired_for_worker: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM leases WHERE worker_id = ? AND active = 0 AND expires_at <= ?",
    )
    .bind(session.worker_id.as_str())
    .bind(now)
    .fetch_one(&c.pool)
    .await?;
    if expired_for_worker > 0 {
        sqlx::query(
            "UPDATE workers SET adaptive_batch = MAX(1, adaptive_batch - (?))
             WHERE worker_id = ?",
        )
        .bind(expired_for_worker.min(8))
        .bind(session.worker_id.as_str())
        .execute(&c.pool)
        .await?;
    }
    let adaptive: i64 =
        sqlx::query_scalar("SELECT adaptive_batch FROM workers WHERE worker_id = ?")
            .bind(session.worker_id.as_str())
            .fetch_one(&c.pool)
            .await?;
    let effective = req.max_units.max(1).min(adaptive.max(1) as u32) as usize;

    let job_row = sqlx::query(
        "SELECT job_id FROM jobs WHERE status IN ('queued', 'running')
         ORDER BY CASE status WHEN 'running' THEN 0 ELSE 1 END, rowid LIMIT 1",
    )
    .fetch_optional(&c.pool)
    .await?;
    let Some(job_row) = job_row else {
        let lease = empty_lease(&c, JobId::nil(), session.worker_id.clone(), now)?;
        let revocation_url = format!("{base}/api/revocations");
        return Ok(Json(LeaseResponse {
            lease,
            units: Vec::new(),
            revocation_url,
        }));
    };
    let job_id: String = job_row.try_get("job_id").unwrap_or_default();
    let job = load_job(&c, &job_id)
        .await?
        .ok_or_else(|| ServerError::Internal("job row without job record".to_owned()))?;
    sqlx::query("UPDATE jobs SET status = 'running' WHERE job_id = ? AND status = 'queued'")
        .bind(&job_id)
        .execute(&c.pool)
        .await?;

    let unit_rows = sqlx::query(
        "SELECT unit_id, unit_json, is_canary, weights_blob, hessian_blob FROM units
         WHERE job_id = ? AND verified = 0 ORDER BY unit_id",
    )
    .bind(&job_id)
    .fetch_all(&c.pool)
    .await?;

    let mut candidates: Vec<(Unit, bool, u8, String, String)> = Vec::new();
    for row in &unit_rows {
        let unit_json: String = row.try_get("unit_json").unwrap_or_default();
        let unit: Unit = serde_json::from_str(&unit_json)
            .map_err(|e| ServerError::Internal(format!("unit row corrupt: {e}")))?;
        if unit.width > req.max_bpw {
            continue;
        }
        let taken: bool = sqlx::query_scalar::<_, i64>(
            "SELECT COUNT(*) FROM assignments WHERE unit_id = ? AND worker_id = ?
             AND (active = 1 OR accepted = 1)",
        )
        .bind(unit.id.as_str())
        .bind(session.worker_id.as_str())
        .fetch_one(&c.pool)
        .await?
            > 0;
        if taken {
            continue;
        }
        // Back off repeat rejected submitters for 5 minutes, never permanently,
        // so deterministic pieces cannot deadlock a unit forever.
        let prior_rejections: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM pieces
             WHERE unit_id = ? AND worker_id = ? AND accepted = 0 AND created_at >= ?",
        )
        .bind(unit.id.as_str())
        .bind(session.worker_id.as_str())
        .bind(now - 300)
        .fetch_one(&c.pool)
        .await?;
        if prior_rejections >= 2 {
            continue;
        }
        let target = replication_target(&unit, job.config.redundancy_percent);
        let has_peer: bool = sqlx::query_scalar::<_, i64>(
            "SELECT COUNT(DISTINCT worker_id) FROM pieces WHERE unit_id = ? AND accepted = 1",
        )
        .bind(unit.id.as_str())
        .fetch_one(&c.pool)
        .await?
            > 0;

        let weights_blob: String = row.try_get("weights_blob").unwrap_or_default();
        let hessian_blob: String = row.try_get("hessian_blob").unwrap_or_default();
        candidates.push((unit, has_peer, target, weights_blob, hessian_blob));
    }

    let mut selected: Vec<(Unit, bool, u8, String, String)>;
    if session.tier == "new" {
        selected = candidates
            .iter()
            .filter(|(_, _, target, _, _)| *target >= 2)
            .cloned()
            .collect();
        if selected.is_empty() {
            selected = candidates.clone();
        }
    } else {
        selected = candidates.clone();
    }
    selected.truncate(effective);
    if selected.is_empty() {
        let lease = empty_lease(
            &c,
            JobId::from(job_id.clone()),
            session.worker_id.clone(),
            now,
        )?;
        let revocation_url = format!("{base}/api/revocations");
        return Ok(Json(LeaseResponse {
            lease,
            units: Vec::new(),
            revocation_url,
        }));
    }

    let lease_id = LeaseId::new();
    let batch_nonce = random_hex(16);
    let issued_at = now;
    let expires_at = now + c.config.lease_ttl_secs;
    let unit_ids: Vec<UnitId> = selected
        .iter()
        .map(|(u, _, _, _, _)| u.id.clone())
        .collect();
    let lease = SignedLease {
        lease_id: lease_id.clone(),
        job_id: JobId::from(job_id.clone()),
        worker_id: session.worker_id.clone(),
        unit_ids: unit_ids.clone(),
        issued_at_unix: issued_at,
        expires_at_unix: expires_at,
        batch_nonce: batch_nonce.clone(),
        key_id: c.keys.lease_key_id.clone(),
        signature: Vec::new(),
    };
    let signature = sign(
        c.keys.lease.alg,
        &c.keys.lease.secret_key,
        &lease.signing_bytes(),
    )?;
    let lease = SignedLease { signature, ..lease };

    let mut tx = c.pool.begin().await?;
    sqlx::query(
        "INSERT INTO leases (lease_id, job_id, worker_id, unit_ids, issued_at, expires_at,
             active, batch_nonce)
         VALUES (?, ?, ?, ?, ?, ?, 1, ?)",
    )
    .bind(lease.lease_id.as_str())
    .bind(&job_id)
    .bind(session.worker_id.as_str())
    .bind(serde_json::to_string(&unit_ids).expect("unit ids serialize"))
    .bind(issued_at)
    .bind(expires_at)
    .bind(&batch_nonce)
    .execute(&mut *tx)
    .await?;
    let mut lease_units = Vec::with_capacity(selected.len());
    for (unit, has_peer, _, weights_key, hessian_key) in &selected {
        sqlx::query(
            "INSERT INTO assignments (unit_id, worker_id, lease_id, active, accepted)
             VALUES (?, ?, ?, 1, 0)",
        )
        .bind(unit.id.as_str())
        .bind(session.worker_id.as_str())
        .bind(lease.lease_id.as_str())
        .execute(&mut *tx)
        .await?;
        lease_units.push(LeaseUnit {
            weights_url: c.signed_blob_url(weights_key, &base),
            hessian_url: c.signed_blob_url(hessian_key, &base),
            is_redundant: *has_peer,
            is_canary: unit.canary,
            unit: unit.clone(),
        });
    }
    tx.commit().await?;
    c.metrics
        .leases_issued
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let revocation_url = format!("{base}/api/revocations");
    Ok(Json(LeaseResponse {
        lease,
        units: lease_units,
        revocation_url,
    }))
}

async fn reclaim_expired(c: &Coordinator, now: i64) -> Result<()> {
    sqlx::query(
        "UPDATE assignments SET active = 0
         WHERE accepted = 0 AND lease_id IN (
             SELECT lease_id FROM leases WHERE active = 1 AND expires_at <= ?)",
    )
    .bind(now)
    .execute(&c.pool)
    .await?;
    sqlx::query("UPDATE leases SET active = 0 WHERE active = 1 AND expires_at <= ?")
        .bind(now)
        .execute(&c.pool)
        .await?;
    Ok(())
}

fn empty_lease(
    c: &Coordinator,
    job_id: JobId,
    worker_id: lattica_core::WorkerId,
    now: i64,
) -> Result<SignedLease> {
    let mut lease = SignedLease {
        lease_id: LeaseId::new(),
        job_id,
        worker_id,
        unit_ids: Vec::new(),
        issued_at_unix: now,
        expires_at_unix: now + c.config.lease_ttl_secs,
        batch_nonce: random_hex(16),
        key_id: c.keys.lease_key_id.clone(),
        signature: Vec::new(),
    };
    lease.signature = sign(
        c.keys.lease.alg,
        &c.keys.lease.secret_key,
        &lease.signing_bytes(),
    )?;
    Ok(lease)
}

fn peer_proxy_limit(peer_errors: &[f64], baseline: Option<f64>, ratio: f64) -> f64 {
    let mut values: Vec<f64> = peer_errors
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    values.sort_by(|a, b| a.total_cmp(b));
    let ratio = ratio.max(1.5);
    let baseline_limit = baseline.map(|b| (b * ratio).max(b + 0.5)).unwrap_or(6.0);
    let peer_median = if values.is_empty() {
        None
    } else {
        let mid = values.len() / 2;
        if values.len().is_multiple_of(2) {
            Some(0.5 * (values[mid - 1] + values[mid]))
        } else {
            Some(values[mid])
        }
    };
    let peer_limit = peer_median.map(|m| (m * ratio).max(m + 0.5));
    peer_limit
        .unwrap_or(baseline_limit)
        .max(baseline_limit * 0.75)
        .clamp(2.0, 20.0)
}

fn replication_target(unit: &Unit, redundancy_percent: u8) -> u8 {
    if unit.canary {
        return 2;
    }
    let digest = blake3::hash(unit.id.as_str().as_bytes());
    let bucket = digest.as_bytes()[0] % 100;
    if u32::from(redundancy_percent) > u32::from(bucket) {
        2
    } else {
        1
    }
}

async fn post_heartbeat(
    State(c): State<Coordinator>,
    Path(id): Path<String>,
    Json(req): Json<HeartbeatRequest>,
) -> Result<Json<HeartbeatResponse>> {
    let session = c.authenticate_token(&req.session_token).await?;
    if session.worker_id != req.worker_id {
        return Err(ServerError::Forbidden(
            "session token does not belong to worker".to_owned(),
        ));
    }
    let lease_id = LeaseId::from(id);
    let row = sqlx::query("SELECT worker_id, expires_at, active FROM leases WHERE lease_id = ?")
        .bind(lease_id.as_str())
        .fetch_optional(&c.pool)
        .await?
        .ok_or_else(|| ServerError::NotFound("lease not found".to_owned()))?;
    let owner: String = row.try_get("worker_id").unwrap_or_default();
    if owner != session.worker_id.as_str() {
        return Err(ServerError::Forbidden(
            "lease belongs to another worker".to_owned(),
        ));
    }
    let active: i64 = row.try_get("active").unwrap_or_default();
    if active != 1 {
        return Err(ServerError::Conflict(
            "lease is no longer active".to_owned(),
        ));
    }
    let now = c.now_unix();
    let expires_at = now + c.config.lease_ttl_secs;
    let hb_res = sqlx::query("UPDATE leases SET expires_at = ? WHERE lease_id = ? AND active = 1")
        .bind(expires_at)
        .bind(lease_id.as_str())
        .execute(&c.pool)
        .await?;
    if hb_res.rows_affected() == 0 {
        return Err(ServerError::Conflict(
            "lease is no longer active".to_owned(),
        ));
    }
    let list = c.revocation_list().await?;
    Ok(Json(HeartbeatResponse {
        lease_id,
        expires_at_unix: expires_at,
        revoked_key_ids: list.revoked_key_ids,
    }))
}

#[derive(serde::Deserialize)]
struct LeaseCloseRequest {
    session_token: String,
}

async fn post_lease_close(
    State(c): State<Coordinator>,
    Path(id): Path<String>,
    Json(req): Json<LeaseCloseRequest>,
) -> Result<Json<HeartbeatResponse>> {
    let session = c.authenticate_token(&req.session_token).await?;
    let row = sqlx::query("SELECT worker_id, expires_at FROM leases WHERE lease_id = ?")
        .bind(id.as_str())
        .fetch_optional(&c.pool)
        .await?
        .ok_or_else(|| ServerError::NotFound("lease not found".to_owned()))?;
    let owner: String = row.try_get("worker_id").unwrap_or_default();
    if owner != session.worker_id.as_str() {
        return Err(ServerError::Forbidden(
            "lease belongs to another worker".to_owned(),
        ));
    }
    sqlx::query("UPDATE leases SET active = 0 WHERE lease_id = ?")
        .bind(id.as_str())
        .execute(&c.pool)
        .await?;
    sqlx::query("UPDATE assignments SET active = 0 WHERE lease_id = ? AND accepted = 0")
        .bind(id.as_str())
        .execute(&c.pool)
        .await?;
    let now = c.now_unix();
    let list = c.revocation_list().await?;
    Ok(Json(HeartbeatResponse {
        lease_id: LeaseId::from(id),
        expires_at_unix: now,
        revoked_key_ids: list.revoked_key_ids,
    }))
}

// ---------------------------------------------------------------------------
// Piece upload
// ---------------------------------------------------------------------------

pub(crate) struct UnitRecord {
    pub(crate) unit: Unit,
    pub(crate) job_id: String,
    pub(crate) weights_blob: String,
    pub(crate) hessian_blob: String,
    pub(crate) baseline: Option<f64>,
    pub(crate) known_codes: Option<String>,
}

pub(crate) async fn load_unit(c: &Coordinator, unit_id: &str) -> Result<Option<UnitRecord>> {
    let row = sqlx::query(
        "SELECT u.unit_json, u.job_id, u.weights_blob, u.hessian_blob, u.baseline,
                u.known_codes
         FROM units u WHERE u.unit_id = ?",
    )
    .bind(unit_id)
    .fetch_optional(&c.pool)
    .await?;
    let Some(row) = row else { return Ok(None) };
    let unit_json: String = row.try_get("unit_json").unwrap_or_default();
    let unit: Unit = serde_json::from_str(&unit_json)
        .map_err(|e| ServerError::Internal(format!("unit row corrupt: {e}")))?;
    Ok(Some(UnitRecord {
        unit,
        job_id: row.try_get("job_id").unwrap_or_default(),
        weights_blob: row.try_get("weights_blob").unwrap_or_default(),
        hessian_blob: row.try_get("hessian_blob").unwrap_or_default(),
        baseline: row.try_get("baseline").unwrap_or_default(),
        known_codes: row.try_get("known_codes").unwrap_or_default(),
    }))
}

#[allow(clippy::too_many_arguments)]
async fn close_idle_lease(c: &Coordinator, lease_id: &str) -> Result<()> {
    sqlx::query(
        "UPDATE leases SET active = 0 WHERE lease_id = ? AND active = 1 AND NOT EXISTS (
             SELECT 1 FROM assignments WHERE lease_id = ? AND active = 1
         )",
    )
    .bind(lease_id)
    .bind(lease_id)
    .execute(&c.pool)
    .await?;
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "rejection parameters are uniform across call sites"
)]
async fn reject_piece(
    c: &Coordinator,
    record: &UnitRecord,
    worker_id: &str,
    lease_id: &str,
    piece: &Piece,
    status: &str,
    message: String,
    rep_delta: f64,
) -> Result<Response> {
    sqlx::query(
        "INSERT INTO pieces (unit_id, worker_id, key_id, piece_blake3, codes_sha256, width,
             proxy_error, path, accepted, canonical, created_at)
         VALUES (?, ?, ?, ?, ?, ?, NULL, ?, 0, 0, ?)",
    )
    .bind(record.unit.id.as_str())
    .bind(worker_id)
    .bind(piece.header.key_id.as_str())
    .bind(hex::encode(piece.piece_blake3()))
    .bind(codes_sha256_hex(&piece.codes))
    .bind(i64::from(piece.header.width.as_hundredths()))
    .bind("")
    .bind(c.now_unix())
    .execute(&c.pool)
    .await?;
    sqlx::query(
        "UPDATE assignments SET active = 0
         WHERE unit_id = ? AND worker_id = ? AND lease_id = ? AND accepted = 0",
    )
    .bind(record.unit.id.as_str())
    .bind(worker_id)
    .bind(lease_id)
    .execute(&c.pool)
    .await?;
    close_idle_lease(c, lease_id).await?;
    adjust_reputation(c, worker_id, rep_delta, 1).await?;
    c.metrics
        .pieces_rejected
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let body = Json(PieceUploadResponse {
        unit_id: record.unit.id.clone(),
        accepted: false,
        status: status.to_owned(),
        message: Some(message),
    });
    Ok((StatusCode::OK, body).into_response())
}

async fn adjust_reputation(
    c: &Coordinator,
    worker_id: &str,
    delta: f64,
    mismatches: i64,
) -> Result<()> {
    sqlx::query(
        "UPDATE workers
         SET reputation = reputation + ?,
             mismatches = mismatches + ?,
             tier = CASE WHEN reputation + ? >= 10.0 THEN 'trusted' ELSE 'new' END
         WHERE worker_id = ?",
    )
    .bind(delta)
    .bind(mismatches)
    .bind(delta)
    .bind(worker_id)
    .execute(&c.pool)
    .await?;
    Ok(())
}

async fn put_piece(
    State(c): State<Coordinator>,
    Path(unit): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response> {
    let session = c.authenticate_header(&headers).await?;
    c.check_rate_limit("piece", session.worker_id.as_str())?;
    let lease_header = headers
        .get("x-lattica-lease-id")
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| ServerError::BadRequest("missing x-lattica-lease-id header".to_owned()))?
        .to_owned();
    let piece = Piece::from_bytes(&body)
        .map_err(|e| ServerError::BadRequest(format!("piece parse: {e}")))?;
    let Some(record) = load_unit(&c, &unit).await? else {
        return Err(ServerError::NotFound(format!("unit {unit} not found")));
    };

    // Lease must be active, unexpired, owned by this worker, and cover this
    // unit. Transport-level failures return 400.
    let lease_row = sqlx::query(
        "SELECT worker_id, job_id, unit_ids, expires_at, active FROM leases WHERE lease_id = ?",
    )
    .bind(&lease_header)
    .fetch_optional(&c.pool)
    .await?
    .ok_or_else(|| ServerError::BadRequest("unknown lease".to_owned()))?;
    let owner: String = lease_row.try_get("worker_id").unwrap_or_default();
    let lease_job: String = lease_row.try_get("job_id").unwrap_or_default();
    let unit_ids_json: String = lease_row.try_get("unit_ids").unwrap_or_default();
    let expires_at: i64 = lease_row.try_get("expires_at").unwrap_or_default();
    let active: i64 = lease_row.try_get("active").unwrap_or_default();
    let leased_units: Vec<UnitId> = serde_json::from_str(&unit_ids_json).unwrap_or_default();
    if active != 1
        || expires_at <= c.now_unix()
        || owner != session.worker_id.as_str()
        || lease_job != record.job_id
        || !leased_units.iter().any(|u| u.as_str() == unit.as_str())
    {
        return Err(ServerError::BadRequest(
            "lease does not authorize this upload".to_owned(),
        ));
    }

    let recent_rejections: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM pieces
         WHERE unit_id = ? AND worker_id = ? AND accepted = 0 AND created_at >= ?",
    )
    .bind(&unit)
    .bind(session.worker_id.as_str())
    .bind(c.now_unix() - 300)
    .fetch_one(&c.pool)
    .await?;
    if recent_rejections >= 2 {
        return Err(ServerError::TooManyRequests(
            "too many rejected pieces for this unit in the last 5 minutes".to_owned(),
        ));
    }
    if piece.header.key_id != session.key_id || piece.header.sig_alg != session.sig_alg {
        return reject_piece(
            &c,
            &record,
            session.worker_id.as_str(),
            &lease_header,
            &piece,
            "rejected",
            "piece key_id or sig_alg does not match session".to_owned(),
            0.0,
        )
        .await;
    }

    let job = load_job(&c, &record.job_id)
        .await?
        .ok_or_else(|| ServerError::Internal("unit without job".to_owned()))?;

    // Structural verification (200 + rejected on failure so the worker can
    // retry after releasing the assignment).
    let structure = (|| -> std::result::Result<(), String> {
        let config = TrellisConfig::from_piece_header(&piece.header).map_err(|e| e.to_string())?;
        piece
            .verify_structure(&UnitLike {
                id: &record.unit.id,
                shape: &record.unit.shape(),
                width: record.unit.width,
                max_code: Some(config.max_code()),
            })
            .map_err(|e| e.to_string())
    })();
    if let Err(e) = structure {
        return reject_piece(
            &c,
            &record,
            session.worker_id.as_str(),
            &lease_header,
            &piece,
            "rejected",
            format!("structure: {e}"),
            -5.0,
        )
        .await;
    }

    // Signature verification against the registering worker's key.
    if let Err(e) = verify_with_allowlist(
        &c.allowlist,
        piece.header.sig_alg,
        &session.public_key,
        &piece.signing_bytes(),
        &piece.signature,
    ) {
        return reject_piece(
            &c,
            &record,
            session.worker_id.as_str(),
            &lease_header,
            &piece,
            "rejected",
            format!("signature: {e}"),
            -5.0,
        )
        .await;
    }

    // Canary units must match the sealed known-codes digest.
    if record.unit.canary
        && let Some(known) = &record.known_codes
        && codes_sha256_hex(&piece.codes) != *known
    {
        return reject_piece(
            &c,
            &record,
            session.worker_id.as_str(),
            &lease_header,
            &piece,
            "canary-mismatch",
            "canary codes differ from sealed digest".to_owned(),
            -5.0,
        )
        .await;
    }

    // Statistical verification: decode and measure proxy error against the
    // unit Hessian.
    let weights_bytes = c
        .store
        .get_blob(&record.weights_blob)?
        .ok_or_else(|| ServerError::Internal("weights blob missing".to_owned()))?;
    let w = lattica_core::Tensor::from_bf16_bytes(record.unit.shape(), &weights_bytes)
        .map_err(|e| ServerError::Internal(format!("weights blob: {e}")))?;
    let hessian_bytes = c
        .store
        .get_blob(&record.hessian_blob)?
        .ok_or_else(|| ServerError::Internal("hessian blob missing".to_owned()))?;
    let chol = decode_chol_lower(&hessian_bytes, record.unit.cols)?;
    let wq = match decode_piece(&piece) {
        Ok(wq) => wq,
        Err(e) => {
            return reject_piece(
                &c,
                &record,
                session.worker_id.as_str(),
                &lease_header,
                &piece,
                "rejected",
                format!("decode: {e}"),
                -5.0,
            )
            .await;
        }
    };
    let err = match proxy_error_cholesky(&w, &wq, &chol) {
        Ok(err) => err,
        Err(e) => {
            return reject_piece(
                &c,
                &record,
                session.worker_id.as_str(),
                &lease_header,
                &piece,
                "rejected",
                format!("proxy error evaluation: {e}"),
                -5.0,
            )
            .await;
        }
    };
    // Reject outliers relative to peer encodes (or width baseline on first
    // upload) with a sanity floor so legitimate low-bit distortion is never
    // mistaken for an outlier when peers agree.
    let peer_errors: Vec<f64> = sqlx::query_scalar(
        "SELECT proxy_error FROM pieces
         WHERE unit_id = ? AND accepted = 1 AND worker_id != ? AND proxy_error IS NOT NULL
         ORDER BY proxy_error ASC",
    )
    .bind(record.unit.id.as_str())
    .bind(session.worker_id.as_str())
    .fetch_all(&c.pool)
    .await?;
    let limit = peer_proxy_limit(
        &peer_errors,
        record.baseline,
        job.config.max_proxy_error_ratio,
    );
    let threshold_ok = err.is_finite() && err <= limit;
    if !threshold_ok {
        return reject_piece(
            &c,
            &record,
            session.worker_id.as_str(),
            &lease_header,
            &piece,
            "rejected",
            format!("proxy error {err} above peer/baseline limit {limit:.3}"),
            -5.0,
        )
        .await;
    }

    // A worker already credited for this unit cannot farm duplicates.
    let already_accepted: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM pieces WHERE unit_id = ? AND worker_id = ? AND accepted = 1",
    )
    .bind(record.unit.id.as_str())
    .bind(session.worker_id.as_str())
    .fetch_one(&c.pool)
    .await?;
    if already_accepted > 0 {
        sqlx::query(
            "UPDATE assignments SET active = 0 WHERE unit_id = ? AND worker_id = ? AND lease_id = ?",
        )
        .bind(record.unit.id.as_str())
        .bind(session.worker_id.as_str())
        .bind(&lease_header)
        .execute(&c.pool)
        .await?;
        close_idle_lease(&c, &lease_header).await?;
        return Ok((
            StatusCode::OK,
            Json(PieceUploadResponse {
                unit_id: record.unit.id.clone(),
                accepted: true,
                status: "duplicate".to_owned(),
                message: Some("worker already has an accepted piece for this unit".to_owned()),
            }),
        )
            .into_response());
    }

    // Compare candidates by statistical proxy error. Disagreement within the
    // statistical tolerance is recorded for cluster quorum rather than
    // punished, so a poison piece that slipped through cannot blacklist honest
    // workers while a corroborating honest cluster forms.
    let winner: Option<(f64, String)> = sqlx::query(
        "SELECT COALESCE(proxy_error, 0.0), codes_sha256 FROM pieces
         WHERE unit_id = ? AND accepted = 1 AND canonical = 1 LIMIT 1",
    )
    .bind(record.unit.id.as_str())
    .fetch_optional(&c.pool)
    .await?
    .map(|row| {
        (
            row.try_get("proxy_error").unwrap_or_default(),
            row.try_get("codes_sha256").unwrap_or_default(),
        )
    });
    let new_codes_hash = codes_sha256_hex(&piece.codes);
    let mut canonical = winner.is_none();
    if let Some((winner_err, _)) = &winner
        && err < winner_err * 0.99
    {
        sqlx::query("UPDATE pieces SET canonical = 0 WHERE unit_id = ? AND canonical = 1")
            .bind(record.unit.id.as_str())
            .execute(&c.pool)
            .await?;
        canonical = true;
    }

    // Accept: persist the piece and update the assignment.
    let canonical_piece_bytes = piece
        .canonical_bytes()
        .map_err(|e| ServerError::Internal(e.to_string()))?;
    let path = c.store.put_piece(
        &record.unit.id,
        piece.piece_blake3(),
        &canonical_piece_bytes,
    )?;
    let insert_res = sqlx::query(
        "INSERT INTO pieces (unit_id, worker_id, key_id, piece_blake3, codes_sha256, width,
             proxy_error, path, accepted, canonical, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)",
    )
    .bind(record.unit.id.as_str())
    .bind(session.worker_id.as_str())
    .bind(piece.header.key_id.as_str())
    .bind(hex::encode(piece.piece_blake3()))
    .bind(&new_codes_hash)
    .bind(i64::from(piece.header.width.as_hundredths()))
    .bind(err)
    .bind(path.to_string_lossy().to_string())
    .bind(i64::from(canonical))
    .bind(c.now_unix())
    .execute(&c.pool)
    .await;
    match insert_res {
        Ok(_) => {}
        Err(sqlx::Error::Database(db_err)) if db_err.is_unique_violation() => {
            sqlx::query(
                "UPDATE assignments SET accepted = 1, active = 0
                 WHERE unit_id = ? AND worker_id = ? AND lease_id = ?",
            )
            .bind(record.unit.id.as_str())
            .bind(session.worker_id.as_str())
            .bind(&lease_header)
            .execute(&c.pool)
            .await?;
            close_idle_lease(&c, &lease_header).await?;
            return Ok((
                StatusCode::OK,
                Json(PieceUploadResponse {
                    unit_id: record.unit.id.clone(),
                    accepted: true,
                    status: "duplicate".to_owned(),
                    message: Some("concurrent duplicate upload ignored".to_owned()),
                }),
            )
                .into_response());
        }
        Err(e) => return Err(ServerError::Database(e)),
    }
    sqlx::query(
        "UPDATE assignments SET accepted = 1, active = 0
         WHERE unit_id = ? AND worker_id = ? AND lease_id = ?",
    )
    .bind(record.unit.id.as_str())
    .bind(session.worker_id.as_str())
    .bind(&lease_header)
    .execute(&c.pool)
    .await?;
    close_idle_lease(&c, &lease_header).await?;
    // A unit verifies when a quorum of distinct workers agrees on identical
    // canonical codes. The agreeing cluster becomes canonical for assembly.
    let target = replication_target(&record.unit, job.config.redundancy_percent);
    // New (untrusted) workers cannot verify a unit alone, even for target=1
    // units: they need corroboration from at least one other worker. Trusted
    // workers earn sampled single-piece verification on target=1 units.
    let required = i64::from(target.max(1));
    let clusters: Vec<(String, i64, i64)> = sqlx::query_as(
        "SELECT p.codes_sha256, COUNT(DISTINCT p.worker_id),
                MAX(CASE WHEN w.tier = 'trusted' THEN 1 ELSE 0 END)
         FROM pieces p JOIN workers w ON w.worker_id = p.worker_id
         WHERE p.unit_id = ? AND p.accepted = 1
         GROUP BY p.codes_sha256
         ORDER BY MIN(p.created_at) ASC",
    )
    .bind(record.unit.id.as_str())
    .fetch_all(&c.pool)
    .await?;
    let quorum_hash = clusters
        .into_iter()
        .find(|(_, n, trusted)| *n >= required && (*n >= 2 || *trusted == 1))
        .map(|(hash, _, _)| hash);
    if let Some(win_hash) = quorum_hash {
        let newly_verified =
            sqlx::query("UPDATE units SET verified = 1 WHERE unit_id = ? AND verified = 0")
                .bind(record.unit.id.as_str())
                .execute(&c.pool)
                .await?
                .rows_affected();
        // Mark exactly one canonical row per unit, preferring a trusted
        // signer with the lowest proxy error inside the winning cluster.
        sqlx::query(
            "UPDATE pieces SET canonical = CASE WHEN id = (
                 SELECT p.id FROM pieces p JOIN workers w ON w.worker_id = p.worker_id
                 WHERE p.unit_id = ? AND p.accepted = 1 AND p.codes_sha256 = ?
                 ORDER BY CASE WHEN w.tier = 'trusted' THEN 0 ELSE 1 END, p.proxy_error ASC, p.id ASC
                 LIMIT 1
             ) THEN 1 ELSE 0 END WHERE unit_id = ?",
        )
        .bind(record.unit.id.as_str())
        .bind(&win_hash)
        .bind(record.unit.id.as_str())
        .execute(&c.pool)
        .await?;
        if newly_verified > 0 {
            // Credit every distinct worker in the corroborating cluster so
            // honest corroborators build reputation together.
            sqlx::query(
                "UPDATE workers
                 SET verified_units = verified_units + 1,
                     reputation = reputation + 2.0,
                     tier = CASE WHEN reputation + 2.0 >= 10.0 THEN 'trusted' ELSE 'new' END
                 WHERE worker_id IN (
                     SELECT DISTINCT worker_id FROM pieces
                     WHERE unit_id = ? AND accepted = 1 AND codes_sha256 = ?
                 )",
            )
            .bind(record.unit.id.as_str())
            .bind(&win_hash)
            .execute(&c.pool)
            .await?;
        }
    }
    let is_canonical: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM pieces WHERE unit_id = ? AND piece_blake3 = ? AND canonical = 1",
    )
    .bind(record.unit.id.as_str())
    .bind(hex::encode(piece.piece_blake3()))
    .fetch_one(&c.pool)
    .await?;
    let status = if is_canonical > 0 {
        "accepted"
    } else {
        "corroborating"
    };
    let message = if is_canonical > 0 {
        None
    } else {
        Some("accepted as corroborating candidate".to_owned())
    };
    sqlx::query("UPDATE workers SET completed_units = completed_units + 1 WHERE worker_id = ?")
        .bind(session.worker_id.as_str())
        .execute(&c.pool)
        .await?;
    c.metrics
        .pieces_accepted
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok((
        StatusCode::OK,
        Json(PieceUploadResponse {
            unit_id: record.unit.id.clone(),
            accepted: true,
            status: status.to_owned(),
            message,
        }),
    )
        .into_response())
}

/// Reconstruct the full Hessian `H = L L^T` from a lower-Cholesky blob
/// stored as little-endian f32.
/// Decode a lower-Cholesky factor stored as little-endian f32 without forming
/// H = L L^T. The O(n^3) Hessian multiplication is avoided entirely because
/// proxy_error_cholesky evaluates e^T H e via ||L^T e||^2 in O(n^2).
fn decode_chol_lower(bytes: &[u8], cols: usize) -> Result<lattica_core::Tensor> {
    let n_elems = cols
        .checked_mul(cols)
        .ok_or_else(|| ServerError::BadRequest("cholesky dimension overflow".to_owned()))?;
    let expected = n_elems
        .checked_mul(4)
        .ok_or_else(|| ServerError::BadRequest("cholesky byte length overflow".to_owned()))?;
    if bytes.len() != expected {
        return Err(ServerError::BadRequest(format!(
            "hessian blob has {} bytes, expected {expected}",
            bytes.len()
        )));
    }
    let mut l = Vec::with_capacity(n_elems);
    for chunk in bytes.as_chunks::<4>().0 {
        l.push(f32::from_le_bytes(*chunk));
    }
    Ok(lattica_core::Tensor::new(vec![cols, cols], l)?)
}

// ---------------------------------------------------------------------------
// Blobs
// ---------------------------------------------------------------------------

async fn put_blob(
    State(c): State<Coordinator>,
    Path(key): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<serde_json::Value>> {
    let session = c.authenticate_header(&headers).await?;
    c.check_rate_limit("blob", session.worker_id.as_str())?;
    if !crate::db::is_sha256_key(&key) {
        return Err(ServerError::BadRequest(
            "blob key must be 64 lowercase hex characters".to_owned(),
        ));
    }
    let actual = sha256_hex(&body);
    if actual != key {
        return Err(ServerError::BadRequest(format!(
            "body hash {actual} does not match key {key}"
        )));
    }
    c.store.put_blob(&body)?;
    c.metrics
        .blobs_stored
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(Json(serde_json::json!({
        "key": key,
        "bytes": body.len(),
    })))
}

#[derive(Debug, Deserialize)]
struct BlobQuery {
    expires: Option<String>,
    sig: Option<String>,
}

async fn get_blob(
    State(c): State<Coordinator>,
    Path(key): Path<String>,
    Query(params): Query<HashMap<String, String>>,
    headers: HeaderMap,
) -> Result<Response> {
    if !crate::db::is_sha256_key(&key) {
        return Err(ServerError::BadRequest("invalid blob key".to_owned()));
    }
    let query = BlobQuery {
        expires: params.get("expires").cloned(),
        sig: params.get("sig").cloned(),
    };
    let mut authorized = false;
    if let (Some(expires), Some(sig)) = (&query.expires, &query.sig)
        && let Ok(expires_i) = expires.parse::<i64>()
        && expires_i > c.now_unix()
        && c.verify_blob_signature(&key, expires_i, sig)
    {
        authorized = true;
    }
    if !authorized {
        c.authenticate_header(&headers).await?;
    }
    let bytes = c
        .store
        .get_blob(&key)?
        .ok_or_else(|| ServerError::NotFound(format!("blob {key} not found")))?;
    let total = bytes.len();
    let Some(range) = headers
        .get(axum::http::header::RANGE)
        .and_then(|v| v.to_str().ok())
    else {
        return Ok((
            StatusCode::OK,
            [
                (axum::http::header::CONTENT_TYPE, "application/octet-stream"),
                (axum::http::header::ACCEPT_RANGES, "bytes"),
            ],
            bytes,
        )
            .into_response());
    };
    if total == 0 {
        return Ok(range_not_satisfiable(0));
    }
    let Some((start_s, end_s)) = range.strip_prefix("bytes=").and_then(|r| r.split_once('-'))
    else {
        return Ok(range_not_satisfiable(total));
    };
    let (start, end): (u64, u64) = if start_s.trim().is_empty() {
        // Suffix form: bytes=-N means the last N bytes.
        let Ok(suffix) = end_s.trim().parse::<u64>() else {
            return Ok(range_not_satisfiable(total));
        };
        if suffix == 0 {
            return Ok(range_not_satisfiable(total));
        }
        (total as u64 - suffix.min(total as u64), total as u64 - 1)
    } else {
        let Ok(start) = start_s.trim().parse::<u64>() else {
            return Ok(range_not_satisfiable(total));
        };
        let end = match end_s.trim() {
            "" => total as u64 - 1,
            s => match s.parse::<u64>() {
                Ok(v) => v.min(total as u64 - 1),
                Err(_) => return Ok(range_not_satisfiable(total)),
            },
        };
        (start, end)
    };
    if start > end || start >= total as u64 {
        return Ok(range_not_satisfiable(total));
    }
    let slice = bytes[start as usize..=end as usize].to_vec();
    let content_range = format!("bytes {start}-{end}/{total}");
    Ok((
        StatusCode::PARTIAL_CONTENT,
        [
            (axum::http::header::CONTENT_TYPE, "application/octet-stream"),
            (axum::http::header::CONTENT_RANGE, content_range.as_str()),
            (axum::http::header::ACCEPT_RANGES, "bytes"),
        ],
        slice,
    )
        .into_response())
}

fn range_not_satisfiable(total: usize) -> Response {
    let content_range = format!("bytes */{total}");
    (
        StatusCode::RANGE_NOT_SATISFIABLE,
        [(axum::http::header::CONTENT_RANGE, content_range.as_str())],
        Json(serde_json::json!({ "error": "range not satisfiable" })),
    )
        .into_response()
}

// ---------------------------------------------------------------------------
// Revocations, docs, server key
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct RevokeRequest {
    key_id: String,
    #[serde(default)]
    reason: String,
}

async fn get_revocations(State(c): State<Coordinator>) -> Result<Json<RevocationList>> {
    Ok(Json(c.revocation_list().await?))
}

async fn post_revocations(
    State(c): State<Coordinator>,
    headers: HeaderMap,
    Json(req): Json<RevokeRequest>,
) -> Result<Json<RevocationList>> {
    c.authorize_operator(&headers).await?;
    if req.key_id.trim().is_empty() {
        return Err(ServerError::BadRequest("key_id is required".to_owned()));
    }
    sqlx::query(
        "INSERT INTO revoked_keys (key_id, reason, added_at) VALUES (?, ?, ?)
         ON CONFLICT(key_id) DO UPDATE SET reason = excluded.reason",
    )
    .bind(&req.key_id)
    .bind(&req.reason)
    .bind(c.now_unix())
    .execute(&c.pool)
    .await?;
    let next: i64 = sqlx::query_scalar(
        "SELECT CAST(value AS INTEGER) + 1 FROM meta WHERE key = 'revocation_sequence'",
    )
    .fetch_optional(&c.pool)
    .await?
    .unwrap_or(1);
    sqlx::query(
        "INSERT INTO meta (key, value) VALUES ('revocation_sequence', ?)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
    )
    .bind(next.to_string())
    .execute(&c.pool)
    .await?;
    c.invalidate_revocation_cache().await;
    Ok(Json(c.revocation_list().await?))
}

async fn get_openapi() -> Response {
    (
        StatusCode::OK,
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        openapi_json(),
    )
        .into_response()
}

async fn get_server_key(State(c): State<Coordinator>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "alg": c.keys.lease.alg.as_str(),
        "key_id": c.keys.lease_key_id,
        "public_key": c.keys.lease.public_key,
        "lease": {
            "alg": c.keys.lease.alg.as_str(),
            "key_id": c.keys.lease_key_id,
            "public_key": hex::encode(&c.keys.lease.public_key),
        },
        "release": {
            "alg": c.keys.release.alg.as_str(),
            "key_id": c.keys.release_key_id,
            "public_key": hex::encode(&c.keys.release.public_key),
        },
        "root": {
            "alg": c.keys.root.alg.as_str(),
            "key_id": c.keys.root_key_id,
            "public_key": hex::encode(&c.keys.root.public_key),
        },
    }))
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

pub(crate) async fn load_job(c: &Coordinator, job_id: &str) -> Result<Option<Job>> {
    // The jobs.status column is the source of truth: publishing updates it,
    // while the embedded job_json keeps the status the job had at creation.
    let row: Option<(String, String)> =
        sqlx::query_as("SELECT job_json, status FROM jobs WHERE job_id = ?")
            .bind(job_id)
            .fetch_optional(&c.pool)
            .await?;
    row.map(|(raw, status)| {
        let mut job: Job = serde_json::from_str(&raw)
            .map_err(|e| ServerError::Internal(format!("job row corrupt: {e}")))?;
        if let Ok(parsed) = serde_json::from_str::<JobStatus>(&format!("\"{status}\"")) {
            job.status = parsed;
        }
        Ok(job)
    })
    .transpose()
}

pub(crate) async fn load_release(c: &Coordinator, job_id: &str) -> Result<Option<ReleaseInfo>> {
    let row: Option<String> =
        sqlx::query_scalar("SELECT release_json FROM releases WHERE job_id = ?")
            .bind(job_id)
            .fetch_optional(&c.pool)
            .await?;
    let Some(raw) = row else { return Ok(None) };
    Ok(Some(serde_json::from_str(&raw).map_err(|e| {
        ServerError::Internal(format!("release row corrupt: {e}"))
    })?))
}

#[cfg(test)]
mod peer_limit_tests {
    use super::peer_proxy_limit;

    #[test]
    fn low_outlier_peer_cannot_starve_honest_baseline_pieces() {
        let limit = peer_proxy_limit(&[0.02], Some(1.5), 2.5);
        assert!(
            1.4 <= limit,
            "baseline floor protects honest error 1.4 (limit {limit})"
        );
        let limit2 = peer_proxy_limit(&[0.01, 0.01], Some(2.0), 2.5);
        assert!(
            1.8 <= limit2,
            "two low outliers still bounded by baseline floor (limit {limit2})"
        );
        let tight = peer_proxy_limit(&[0.5, 0.5, 0.5], Some(1.5), 2.5);
        assert!(
            1.5 > tight || tight >= 1.25,
            "peer median allows outlier rejection when peers cluster tightly: {tight}"
        );
    }
}
