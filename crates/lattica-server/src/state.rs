use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::http::HeaderMap;
use lattica_core::{AlgorithmId, WorkerId};
use lattica_crypto::{KeyAllowlist, hmac_sha256};
use lattica_proto::RevocationList;
use rand::RngCore;
use sqlx::{Row, SqlitePool};

use crate::error::{Result, ServerError};
use crate::keys::ServerKeys;
use crate::metrics::Metrics;
use crate::store::ObjectStore;

/// Coordinator configuration.
#[derive(Clone)]
pub struct ServerConfig {
    pub bind_addr: SocketAddr,
    pub database_url: String,
    pub store_dir: PathBuf,
    pub public_base_url: Option<String>,
    pub lease_ttl_secs: i64,
    pub allow_algorithms: Vec<AlgorithmId>,
    pub blob_url_secret: Vec<u8>,
    pub max_upload_bytes: usize,
    pub release_root_secret: Option<Vec<u8>>,
    pub release_secret: Option<Vec<u8>>,
    /// Operator bearer token for administrative endpoints (revocations).
    /// When None, loaded or generated in `<store_dir>/operator-token` (mode 0600).
    pub operator_token: Option<String>,
    /// Maximum session age in seconds (default 24 hours).
    pub session_ttl_secs: i64,
    /// Per-worker requests per minute for lease and piece routes (0 = unlimited).
    pub rate_limit_per_minute: u32,
}

impl Default for ServerConfig {
    fn default() -> Self {
        let mut blob_url_secret = vec![0u8; 32];
        rand::rngs::OsRng.fill_bytes(&mut blob_url_secret);
        Self {
            bind_addr: "127.0.0.1:8080".parse().expect("static address parses"),
            database_url: "sqlite:lattica.db".to_owned(),
            store_dir: PathBuf::from("./lattica-data"),
            public_base_url: None,
            lease_ttl_secs: 300,
            allow_algorithms: vec![
                AlgorithmId::MlDsa65,
                AlgorithmId::MlDsa87,
                AlgorithmId::SlhDsaShake128f,
                AlgorithmId::Ed25519,
                AlgorithmId::CompositeEd25519MlDsa65,
            ],
            blob_url_secret,
            max_upload_bytes: 256 * 1024 * 1024,
            release_root_secret: None,
            release_secret: None,
            operator_token: None,
            session_ttl_secs: 86_400,
            rate_limit_per_minute: 10_000,
        }
    }
}

/// Authenticated caller context derived from a session token.
#[derive(Debug, Clone)]
pub struct SessionInfo {
    pub worker_id: WorkerId,
    pub key_id: String,
    pub public_key: Vec<u8>,
    pub sig_alg: AlgorithmId,
    pub tier: String,
}

/// The coordinator: routing table, database pool, object store, signing
/// keys, and shared counters. Cheap to clone.
#[derive(Clone)]
pub struct Coordinator {
    pub(crate) config: ServerConfig,
    pub(crate) pool: SqlitePool,
    pub(crate) store: ObjectStore,
    pub(crate) keys: ServerKeys,
    pub(crate) metrics: Arc<Metrics>,
    pub(crate) allowlist: KeyAllowlist,
    pub(crate) revocation_cache: Arc<tokio::sync::Mutex<Option<RevocationList>>>,
    pub(crate) operator_token: String,
    pub(crate) rate_buckets: Arc<std::sync::Mutex<std::collections::HashMap<String, (i64, u32)>>>,
}

impl Coordinator {
    pub async fn new(config: ServerConfig) -> Result<Self> {
        std::fs::create_dir_all(&config.store_dir)?;
        let pool = crate::db::connect(&config.database_url).await?;
        crate::db::migrate(&pool).await?;
        let store = ObjectStore::new(config.store_dir.join("objects"))?;
        let keys = ServerKeys::load_or_create(
            &config.store_dir,
            config.release_secret.as_deref(),
            config.release_root_secret.as_deref(),
        )?;
        let mut allowlist = KeyAllowlist::new();
        for alg in &config.allow_algorithms {
            allowlist.allow(*alg);
        }
        let operator_token =
            load_or_create_operator_token(&config.store_dir, config.operator_token.as_deref())?;
        Ok(Self {
            config,
            pool,
            store,
            keys,
            metrics: Arc::new(Metrics::default()),
            allowlist,
            revocation_cache: Arc::new(tokio::sync::Mutex::new(None)),
            operator_token,
            rate_buckets: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
        })
    }

    pub fn router(&self) -> Router {
        crate::api::router(self)
    }

    pub async fn serve(self, listener: tokio::net::TcpListener) -> Result<()> {
        let shutdown = std::future::pending::<()>();
        self.serve_with_shutdown(listener, shutdown).await
    }

    pub async fn serve_with_shutdown<F>(
        self,
        listener: tokio::net::TcpListener,
        shutdown: F,
    ) -> Result<()>
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        axum::serve(listener, self.router())
            .with_graceful_shutdown(shutdown)
            .await
            .map_err(|e| ServerError::Internal(format!("server error: {e}")))
    }

    /// Public key of the offline-style SLH-DSA release root.
    pub fn release_root_public_key(&self) -> &[u8] {
        &self.keys.root.public_key
    }

    /// Public key of the coordinator lease/revocation key (ML-DSA-65).
    pub fn server_public_key(&self) -> &[u8] {
        &self.keys.lease.public_key
    }

    pub fn operator_token(&self) -> &str {
        &self.operator_token
    }

    pub fn is_operator_token(&self, token: &str) -> bool {
        let expected = hmac_sha256(b"lattica/operator-token/v1", self.operator_token.as_bytes());
        let actual = hmac_sha256(b"lattica/operator-token/v1", token.as_bytes());
        constant_time_eq(&expected, &actual)
    }

    pub(crate) fn check_rate_limit(&self, scope: &str, key: &str) -> Result<()> {
        let limit = self.config.rate_limit_per_minute;
        if limit == 0 {
            return Ok(());
        }
        let now = self.now_unix();
        let mut buckets = self.rate_buckets.lock().expect("rate limit mutex poisoned");
        if buckets.len() > 10_000 {
            buckets.retain(|_, (start, _)| now - *start < 60);
        }
        let entry = buckets.entry(format!("{scope}:{key}")).or_insert((now, 0));
        if now < entry.0 || now - entry.0 >= 60 {
            entry.0 = now;
            entry.1 = 0;
        }
        if entry.1 >= limit {
            return Err(ServerError::TooManyRequests(
                "rate limit exceeded; retry next minute".to_owned(),
            ));
        }
        entry.1 += 1;
        Ok(())
    }

    /// Require either an operator token or a valid worker session.
    pub(crate) async fn authorize_session_or_operator(
        &self,
        headers: &HeaderMap,
    ) -> Result<Option<SessionInfo>> {
        let token = bearer_token(headers)?;
        if self.is_operator_token(token) {
            return Ok(None);
        }
        self.authenticate_token(token).await.map(Some)
    }

    /// Require the operator token: 401 when missing/invalid, 403 for worker sessions.
    pub(crate) async fn authorize_operator(&self, headers: &HeaderMap) -> Result<()> {
        let token = bearer_token(headers)?;
        if self.is_operator_token(token) {
            return Ok(());
        }
        if self.authenticate_token(token).await.is_ok() {
            return Err(ServerError::Forbidden(
                "operator credential required for revocations".to_owned(),
            ));
        }
        Err(ServerError::Unauthorized("invalid bearer token".to_owned()))
    }

    pub fn store_dir(&self) -> &std::path::Path {
        &self.config.store_dir
    }

    pub fn now_unix(&self) -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0)
    }

    /// Base URL used to build blob and revocation URLs: the configured
    /// public base, else the request `Host` header.
    pub fn effective_base_url(&self, headers: &HeaderMap) -> String {
        if let Some(base) = &self.config.public_base_url {
            return base.trim_end_matches('/').to_owned();
        }
        let host = headers
            .get(axum::http::header::HOST)
            .and_then(|v| v.to_str().ok())
            .filter(|h| is_valid_host_header(h))
            .unwrap_or("localhost");
        let proto = headers
            .get("x-forwarded-proto")
            .and_then(|v| v.to_str().ok())
            .filter(|p| *p == "https" || *p == "http")
            .unwrap_or("http");
        format!("{proto}://{host}")
    }

    /// Time-limited signed URL for a blob.
    pub fn signed_blob_url(&self, key: &str, base: &str) -> String {
        let expires = self.now_unix() + 3600;
        let sig = self.blob_signature(key, expires);
        format!("{base}/api/blobs/{key}?expires={expires}&sig={sig}")
    }

    pub fn blob_signature(&self, key: &str, expires: i64) -> String {
        let mac = hmac_sha256(
            &self.config.blob_url_secret,
            format!("{key}:{expires}").as_bytes(),
        );
        hex::encode(mac)
    }

    pub fn verify_blob_signature(&self, key: &str, expires: i64, sig: &str) -> bool {
        let expected = self.blob_signature(key, expires);
        constant_time_eq(expected.as_bytes(), sig.as_bytes())
    }

    /// Resolve a bearer session token to its worker.
    pub async fn authenticate_token(&self, token: &str) -> Result<SessionInfo> {
        let token_hash = lattica_core::sha256_hex(token.as_bytes());
        let row = sqlx::query(
            "SELECT w.worker_id, w.key_id, w.public_key, w.sig_alg, w.tier
             FROM sessions s JOIN workers w ON w.worker_id = s.worker_id
             WHERE s.token_hash = ?
               AND s.created_at >= ?
               AND NOT EXISTS (SELECT 1 FROM revoked_keys rk WHERE rk.key_id = w.key_id)",
        )
        .bind(&token_hash)
        .bind(self.now_unix() - self.config.session_ttl_secs)
        .fetch_optional(&self.pool)
        .await?
        .ok_or_else(|| ServerError::Unauthorized("invalid session token".to_owned()))?;
        let worker_id: String = row.try_get("worker_id").unwrap_or_default();
        let key_id: String = row.try_get("key_id").unwrap_or_default();
        let public_key: Vec<u8> = row.try_get("public_key").unwrap_or_default();
        let sig_alg_raw: String = row.try_get("sig_alg").unwrap_or_default();
        let tier: String = row.try_get("tier").unwrap_or_default();
        let sig_alg: AlgorithmId = sig_alg_raw
            .parse()
            .map_err(|_| ServerError::Unauthorized("worker algorithm unknown".to_owned()))?;
        Ok(SessionInfo {
            worker_id: WorkerId::from(worker_id),
            key_id,
            public_key,
            sig_alg,
            tier,
        })
    }

    /// Extract and validate `Authorization: Bearer <token>`.
    pub async fn authenticate_header(&self, headers: &HeaderMap) -> Result<SessionInfo> {
        let token = bearer_token(headers)?;
        self.authenticate_token(token).await
    }

    /// Current signed revocation list, cached until it expires.
    pub async fn revocation_list(&self) -> Result<RevocationList> {
        let now = self.now_unix();
        {
            let cache = self.revocation_cache.lock().await;
            if let Some(list) = cache.as_ref()
                && list.expires_at_unix > now
            {
                return Ok(list.clone());
            }
        }
        let revoked: Vec<String> =
            sqlx::query_scalar("SELECT key_id FROM revoked_keys ORDER BY added_at")
                .fetch_all(&self.pool)
                .await?;
        let mut sequence: u64 =
            sqlx::query_scalar("SELECT value FROM meta WHERE key = 'revocation_sequence'")
                .fetch_optional(&self.pool)
                .await?
                .map(|v: String| v.parse().unwrap_or(0))
                .unwrap_or(0);
        if sequence == 0 {
            sequence = 1;
            sqlx::query(
                "INSERT INTO meta (key, value) VALUES ('revocation_sequence', '1')
                 ON CONFLICT(key) DO UPDATE SET value = '1'",
            )
            .execute(&self.pool)
            .await?;
        }
        let list = RevocationList {
            sequence,
            revoked_key_ids: revoked,
            expires_at_unix: now + 300,
            key_id: self.keys.lease_key_id.clone(),
            signature: Vec::new(),
        };
        let signature = lattica_crypto::sign(
            self.keys.lease.alg,
            &self.keys.lease.secret_key,
            &list.signing_bytes(),
        )?;
        let list = RevocationList { signature, ..list };
        *self.revocation_cache.lock().await = Some(list.clone());
        Ok(list)
    }

    pub async fn invalidate_revocation_cache(&self) {
        *self.revocation_cache.lock().await = None;
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b) {
        diff |= x ^ y;
    }
    diff == 0
}

fn bearer_token(headers: &HeaderMap) -> Result<&str> {
    let value = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| ServerError::Unauthorized("missing Authorization header".to_owned()))?;
    let pos = value
        .find(|c: char| c.is_whitespace())
        .ok_or_else(|| ServerError::Unauthorized("expected Bearer token".to_owned()))?;
    let (scheme, rest) = value.split_at(pos);
    if !scheme.eq_ignore_ascii_case("bearer") {
        return Err(ServerError::Unauthorized(
            "expected Bearer token".to_owned(),
        ));
    }
    let token = rest.trim();
    if token.is_empty() {
        return Err(ServerError::Unauthorized("empty bearer token".to_owned()));
    }
    Ok(token)
}

fn is_valid_host_header(host: &str) -> bool {
    !host.is_empty()
        && host.len() <= 255
        && host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b':' | b'[' | b']'))
}

fn load_or_create_operator_token(
    store_dir: &std::path::Path,
    configured: Option<&str>,
) -> Result<String> {
    if let Some(tok) = configured
        && !tok.is_empty()
    {
        return Ok(tok.to_owned());
    }
    let path = store_dir.join("operator-token");
    for attempt in 0..20 {
        if path.exists() {
            let existing = std::fs::read_to_string(&path)?;
            let trimmed = existing.trim();
            if !trimmed.is_empty() {
                return Ok(trimmed.to_owned());
            }
            if attempt >= 19 {
                return Err(ServerError::Config(
                    "operator-token file exists but is empty".to_owned(),
                ));
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
            continue;
        }
        let mut bytes = [0u8; 32];
        rand::rngs::OsRng.fill_bytes(&mut bytes);
        let token = hex::encode(bytes);
        {
            use std::io::Write;
            use std::os::unix::fs::OpenOptionsExt;
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)
            {
                Ok(mut file) => {
                    file.write_all(token.as_bytes())?;
                    file.sync_all()?;
                    return Ok(token);
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Err(e) => return Err(ServerError::Io(e)),
            }
        }
    }
    Err(ServerError::Config(
        "timed out creating operator-token file".to_owned(),
    ))
}

#[cfg(test)]
mod bearer_case_tests {
    #[test]
    fn header_parser_accepts_case_insensitive_bearer_and_rejects_bad_scheme() {
        use super::bearer_token;
        use axum::http::{HeaderMap, HeaderValue, header::AUTHORIZATION};
        let mut hm = HeaderMap::new();
        hm.insert(AUTHORIZATION, HeaderValue::from_static("bearer abc123"));
        assert_eq!(bearer_token(&hm).unwrap(), "abc123");
        hm.insert(AUTHORIZATION, HeaderValue::from_static("BEARER   xyz789 "));
        assert_eq!(bearer_token(&hm).unwrap(), "xyz789");
        hm.insert(AUTHORIZATION, HeaderValue::from_static("Basic abc123"));
        assert!(bearer_token(&hm).is_err());
        hm.insert(AUTHORIZATION, HeaderValue::from_static("Bearer   "));
        assert!(bearer_token(&hm).is_err());
    }

    #[test]
    fn concurrent_operator_token_creation_yields_one_token_and_0600() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!(
            "lattica-op-token-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let tokens: Vec<String> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..8)
                .map(|_| s.spawn(|| super::load_or_create_operator_token(&dir, None).unwrap()))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(tokens.windows(2).all(|w| w[0] == w[1]));
        let file = std::fs::read_to_string(dir.join("operator-token")).unwrap();
        assert_eq!(file.trim(), tokens[0]);
        let mode = std::fs::metadata(dir.join("operator-token"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
