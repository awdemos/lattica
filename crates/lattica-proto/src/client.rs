//! Typed reqwest client for the Lattica coordinator HTTP API.

use reqwest::header::CONTENT_TYPE;
use serde::de::DeserializeOwned;

use crate::dto::*;
use crate::error::ProtoError;

pub struct Client {
    base_url: String,
    http: reqwest::Client,
    bearer_token: Option<String>,
}

/// The workspace builds reqwest with `rustls-tls-manual-roots-no-provider`,
/// so a rustls crypto provider must be installed process-wide before any
/// reqwest client is constructed. Safe to call repeatedly.
fn ensure_crypto_provider() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    });
}

impl Client {
    pub fn new(base_url: &str) -> Result<Self, ProtoError> {
        ensure_crypto_provider();
        Self::with_http_client(base_url, reqwest::Client::new())
    }

    pub fn with_http_client(base_url: &str, http: reqwest::Client) -> Result<Self, ProtoError> {
        let trimmed = base_url.trim_end_matches('/');
        reqwest::Url::parse(trimmed)
            .map_err(|e| ProtoError::InvalidBaseUrl(format!("{base_url}: {e}")))?;
        Ok(Self {
            base_url: trimmed.to_owned(),
            http,
            bearer_token: None,
        })
    }

    pub fn with_bearer_token(mut self, token: impl Into<String>) -> Self {
        self.bearer_token = Some(token.into());
        self
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base_url)
    }

    /// True when `target_url` resolves to the same origin (scheme, host,
    /// port) as `base_url`. Relative targets resolve against the base URL.
    /// Unparseable URLs fail closed: never same-origin.
    fn same_origin(&self, target_url: &str) -> bool {
        let resolved = if target_url.starts_with('/') {
            self.url(target_url)
        } else {
            target_url.to_owned()
        };
        let (Ok(base), Ok(target)) = (
            reqwest::Url::parse(&self.base_url),
            reqwest::Url::parse(&resolved),
        ) else {
            return false;
        };
        base.scheme() == target.scheme()
            && base.host_str() == target.host_str()
            && base.port_or_known_default() == target.port_or_known_default()
    }

    /// Attach the bearer token only when the request target shares the
    /// base URL origin, so a coordinator- or manifest-supplied absolute
    /// blob URL on another host never receives the session token.
    fn apply_bearer(
        &self,
        req: reqwest::RequestBuilder,
        target_url: &str,
    ) -> reqwest::RequestBuilder {
        match (&self.bearer_token, self.same_origin(target_url)) {
            (Some(token), true) => req.bearer_auth(token),
            _ => req,
        }
    }

    async fn call<T: DeserializeOwned>(
        &self,
        req: reqwest::RequestBuilder,
    ) -> Result<T, ProtoError> {
        let resp = req.send().await?;
        let status = resp.status();
        if status.is_success() {
            Ok(resp.json().await?)
        } else {
            Err(api_error(status, resp.text().await.unwrap_or_default()))
        }
    }

    pub async fn register_worker(
        &self,
        req: &RegisterWorkerRequest,
    ) -> Result<RegisterWorkerResponse, ProtoError> {
        let url = self.url("/api/workers");
        let builder = self.apply_bearer(self.http.post(&url), &url).json(req);
        self.call(builder).await
    }

    pub async fn verify_challenge(
        &self,
        req: &VerifyChallengeRequest,
    ) -> Result<SessionResponse, ProtoError> {
        let url = self.url("/api/workers/verify");
        let builder = self.apply_bearer(self.http.post(&url), &url).json(req);
        self.call(builder).await
    }

    pub async fn create_job(
        &self,
        req: &CreateJobRequest,
    ) -> Result<CreateJobResponse, ProtoError> {
        let url = self.url("/api/jobs");
        let builder = self.apply_bearer(self.http.post(&url), &url).json(req);
        self.call(builder).await
    }

    pub async fn lease_units(&self, req: &LeaseRequest) -> Result<LeaseResponse, ProtoError> {
        let url = self.url("/api/leases");
        let builder = self.apply_bearer(self.http.post(&url), &url).json(req);
        self.call(builder).await
    }

    pub async fn heartbeat(
        &self,
        lease_id: &lattica_core::LeaseId,
        req: &HeartbeatRequest,
    ) -> Result<HeartbeatResponse, ProtoError> {
        let url = self.url(&format!("/api/leases/{lease_id}/heartbeat"));
        let builder = self.apply_bearer(self.http.post(&url), &url).json(req);
        self.call(builder).await
    }

    pub async fn close_lease(
        &self,
        lease_id: &lattica_core::LeaseId,
        session_token: &str,
    ) -> Result<HeartbeatResponse, ProtoError> {
        let url = self.url(&format!("/api/leases/{lease_id}/close"));
        let builder = self
            .apply_bearer(self.http.post(&url), &url)
            .json(&serde_json::json!({ "session_token": session_token }));
        self.call(builder).await
    }

    pub async fn job_progress(
        &self,
        job_id: &lattica_core::JobId,
    ) -> Result<JobProgressResponse, ProtoError> {
        let url = self.url(&format!("/api/jobs/{job_id}"));
        let builder = self.apply_bearer(self.http.get(&url), &url);
        self.call(builder).await
    }

    pub async fn revocations(&self) -> Result<RevocationList, ProtoError> {
        let url = self.url("/api/revocations");
        let builder = self.apply_bearer(self.http.get(&url), &url);
        self.call(builder).await
    }

    pub async fn publish_release(
        &self,
        job_id: &lattica_core::JobId,
    ) -> Result<ReleaseInfo, ProtoError> {
        let url = self.url(&format!("/api/jobs/{job_id}/publish"));
        let builder = self.apply_bearer(self.http.post(&url), &url);
        self.call(builder).await
    }

    pub async fn upload_piece(
        &self,
        unit_id: &lattica_core::UnitId,
        session_token: &str,
        lease_id: &lattica_core::LeaseId,
        piece: &lattica_core::Piece,
    ) -> Result<PieceUploadResponse, ProtoError> {
        let url = self.url(&format!("/api/pieces/{unit_id}"));
        let body = piece.canonical_bytes()?;
        let builder = self
            .http
            .put(url)
            .header("authorization", format!("Bearer {session_token}"))
            .header("x-lattica-lease-id", lease_id.as_str())
            .header(CONTENT_TYPE, "application/octet-stream")
            .body(body);
        self.call(builder).await
    }

    pub async fn upload_blob(
        &self,
        key_sha256: &str,
        bytes: Vec<u8>,
    ) -> Result<serde_json::Value, ProtoError> {
        let url = self.url(&format!("/api/blobs/{key_sha256}"));
        let builder = self
            .apply_bearer(self.http.put(&url), &url)
            .header(CONTENT_TYPE, "application/octet-stream")
            .body(bytes);
        self.call(builder).await
    }

    pub async fn download_blob(&self, url: &str) -> Result<Vec<u8>, ProtoError> {
        let target = if url.starts_with('/') {
            self.url(url)
        } else {
            url.to_owned()
        };
        let resp = self
            .apply_bearer(self.http.get(&target), &target)
            .send()
            .await?;
        let status = resp.status();
        if status.is_success() {
            Ok(resp.bytes().await?.to_vec())
        } else {
            Err(api_error(status, resp.text().await.unwrap_or_default()))
        }
    }

    /// Download the inclusive byte range `[start, end_inclusive]` of a blob.
    /// Accepts a 206 Partial Content response verbatim, or falls back to a
    /// full 200 response and slices it client-side.
    pub async fn download_blob_range(
        &self,
        url: &str,
        start: u64,
        end_inclusive: u64,
    ) -> Result<Vec<u8>, ProtoError> {
        if start > end_inclusive {
            return Err(ProtoError::InvalidRange(format!(
                "start {start} is after end {end_inclusive}"
            )));
        }
        let target = if url.starts_with('/') {
            self.url(url)
        } else {
            url.to_owned()
        };
        let builder = self
            .apply_bearer(self.http.get(&target), &target)
            .header("range", format!("bytes={start}-{end_inclusive}"));
        let resp = builder.send().await?;
        let status = resp.status();
        let total = resp
            .headers()
            .get("content-range")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.rsplit('/').next())
            .and_then(|v| v.trim().parse::<u64>().ok());
        let bytes = resp.bytes().await?.to_vec();
        if status.as_u16() == 206 {
            // Servers clamp the end to the object size; honor the total
            // announced in `content-range` when present.
            let end = match total {
                Some(total) if total > 0 => end_inclusive.min(total - 1),
                Some(_) => {
                    return Err(ProtoError::InvalidRange(
                        "server announced an empty object".to_owned(),
                    ));
                }
                None => end_inclusive,
            };
            if start > end {
                return Err(ProtoError::InvalidRange(format!(
                    "range {start}-{end_inclusive} exceeds object size {total:?}"
                )));
            }
            if bytes.len() as u64 != end - start + 1 {
                return Err(ProtoError::InvalidRange(format!(
                    "server returned {} bytes for a {}-byte range",
                    bytes.len(),
                    end - start + 1
                )));
            }
            Ok(bytes)
        } else if status.as_u16() == 200 {
            if bytes.is_empty() {
                return Err(ProtoError::InvalidRange("object is empty".to_owned()));
            }
            let end = end_inclusive.min(bytes.len() as u64 - 1);
            if start > end {
                return Err(ProtoError::InvalidRange(format!(
                    "range {start}-{end_inclusive} exceeds object size {}",
                    bytes.len()
                )));
            }
            Ok(bytes[start as usize..=end as usize].to_vec())
        } else {
            Err(api_error(
                status,
                String::from_utf8_lossy(&bytes).to_string(),
            ))
        }
    }

    pub async fn openapi_document(&self) -> Result<serde_json::Value, ProtoError> {
        let url = self.url("/api/openapi.json");
        let builder = self.apply_bearer(self.http.get(&url), &url);
        self.call(builder).await
    }
}

fn api_error(status: reqwest::StatusCode, body: String) -> ProtoError {
    let message = serde_json::from_str::<ErrorResponse>(&body)
        .map(|e| e.error)
        .unwrap_or_else(|_| body);
    ProtoError::Api {
        status: status.as_u16(),
        message,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use lattica_core::{Bpw, Job, JobConfig, JobStatus, Piece, PieceHeader, UnitId};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;

    #[derive(Debug, Clone)]
    struct Recorded {
        method: String,
        path: String,
        headers: HashMap<String, String>,
        body: Vec<u8>,
    }

    struct MockReply {
        status: u16,
        content_type: &'static str,
        body: Vec<u8>,
        extra_headers: Vec<(&'static str, String)>,
    }

    async fn spawn_mock(
        replies: Arc<Mutex<Vec<MockReply>>>,
    ) -> (String, Arc<Mutex<Vec<Recorded>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let rec = Arc::clone(&recorded);
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                let replies = Arc::clone(&replies);
                let rec = Arc::clone(&rec);
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 4096];
                    let head_end = loop {
                        let n = match socket.read(&mut chunk).await {
                            Ok(0) | Err(_) => break None,
                            Ok(n) => n,
                        };
                        buf.extend_from_slice(&chunk[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break Some(pos + 4);
                        }
                    };
                    let Some(head_end) = head_end else { return };
                    let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
                    let mut lines = head.lines();
                    let mut request_line = lines.next().unwrap_or("").split(' ');
                    let method = request_line.next().unwrap_or("").to_owned();
                    let path = request_line.next().unwrap_or("").to_owned();
                    let mut headers = HashMap::new();
                    for line in lines {
                        if let Some((name, value)) = line.split_once(':') {
                            headers
                                .insert(name.trim().to_ascii_lowercase(), value.trim().to_owned());
                        }
                    }
                    let want_len = headers
                        .get("content-length")
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(0);
                    while buf.len() - head_end < want_len {
                        let n = match socket.read(&mut chunk).await {
                            Ok(0) | Err(_) => break,
                            Ok(n) => n,
                        };
                        buf.extend_from_slice(&chunk[..n]);
                    }
                    let body =
                        buf[head_end..head_end + want_len.min(buf.len() - head_end)].to_vec();
                    rec.lock().unwrap().push(Recorded {
                        method,
                        path,
                        headers,
                        body,
                    });

                    let reply = replies.lock().unwrap().remove(0);
                    let status_text = match reply.status {
                        200 => "200 OK",
                        206 => "206 Partial Content",
                        400 => "400 Bad Request",
                        404 => "404 Not Found",
                        other => {
                            let _ = other;
                            "500 Internal Server Error"
                        }
                    };
                    let mut out = format!(
                        "HTTP/1.1 {}\r\ncontent-type: {}\r\ncontent-length: {}\r\nconnection: close\r\n",
                        status_text,
                        reply.content_type,
                        reply.body.len()
                    )
                    .into_bytes();
                    for (name, value) in &reply.extra_headers {
                        out.extend_from_slice(format!("{name}: {value}\r\n").as_bytes());
                    }
                    out.extend_from_slice(b"\r\n");
                    out.extend_from_slice(&reply.body);
                    let _ = socket.write_all(&out).await;
                    let _ = socket.shutdown().await;
                });
            }
        });
        (format!("http://{addr}"), recorded)
    }

    fn json_reply(value: serde_json::Value) -> MockReply {
        MockReply {
            status: 200,
            content_type: "application/json",
            body: serde_json::to_vec(&value).expect("json"),
            extra_headers: vec![],
        }
    }

    fn sample_piece() -> Piece {
        Piece {
            header: PieceHeader {
                format_version: lattica_core::PIECE_FORMAT_VERSION,
                unit_id: UnitId::from("unit-42"),
                sig_alg: lattica_core::AlgorithmId::MlDsa65,
                key_id: "k".to_owned(),
                shape: vec![4, 8],
                width: Bpw::new(2.0).expect("constant width"),
                codebook_id: 1,
                chunk_len: 2,
                sha256: [0; 32],
                blake3: [0; 32],
                xxh64: 0,
            },
            codes: vec![1, 2, 3, 4],
            scales: vec![0.5, 0.25],
            index: vec![0, 1],
            signature: vec![7; 8],
        }
    }

    #[tokio::test]
    async fn create_job_sends_json_and_bearer() {
        let job = Job {
            id: lattica_core::JobId::from("job-9"),
            config: JobConfig::default(),
            status: JobStatus::Queued,
            created_at_unix: 5,
            manifest_template: "lattica-manifest-v1".to_owned(),
        };
        let reply = json_reply(serde_json::json!({
            "job": serde_json::to_value(&job).unwrap(),
            "unit_count": 2,
        }));
        let (base, recorded) = spawn_mock(Arc::new(Mutex::new(vec![reply]))).await;
        let client = Client::new(&base)
            .expect("client")
            .with_bearer_token("secret-token");
        assert_eq!(client.base_url(), base);

        let req = CreateJobRequest {
            job: JobConfigFields {
                repo: "org/model".to_owned(),
                revision: "rev".to_owned(),
                calibration_hash: "calib".to_owned(),
                widths: vec![Bpw::new(4.0).expect("constant width")],
                redundancy_percent: 2,
                canary_percent: 1,
            },
            units: vec![],
        };
        let resp = client.create_job(&req).await.expect("create_job");
        assert_eq!(resp.unit_count, 2);
        assert_eq!(resp.job.id.as_str(), "job-9");

        let rec = recorded.lock().unwrap();
        assert_eq!(rec.len(), 1);
        assert_eq!(rec[0].method, "POST");
        assert_eq!(rec[0].path, "/api/jobs");
        assert_eq!(
            rec[0].headers.get("authorization").map(String::as_str),
            Some("Bearer secret-token")
        );
        let sent: serde_json::Value = serde_json::from_slice(&rec[0].body).expect("json body");
        assert_eq!(sent["job"]["repo"], "org/model");
    }

    #[tokio::test]
    async fn lease_units_posts_to_leases() {
        let lease = SignedLease {
            lease_id: lattica_core::LeaseId::from("lease-3"),
            job_id: lattica_core::JobId::from("job-9"),
            worker_id: lattica_core::WorkerId::from("w-1"),
            unit_ids: vec![UnitId::from("unit-42")],
            issued_at_unix: 10,
            expires_at_unix: 20,
            batch_nonce: "n".to_owned(),
            key_id: "k".to_owned(),
            signature: vec![1],
        };
        let reply = json_reply(serde_json::json!({
            "lease": serde_json::to_value(&lease).unwrap(),
            "units": [],
            "revocation_url": "/api/revocations",
        }));
        let (base, recorded) = spawn_mock(Arc::new(Mutex::new(vec![reply]))).await;
        let client = Client::new(&base).expect("client");

        let resp = client
            .lease_units(&LeaseRequest {
                worker_id: lattica_core::WorkerId::from("w-1"),
                session_token: "tok".to_owned(),
                max_units: 4,
                max_bpw: Bpw::new(4.0).expect("constant width"),
                caps: WorkerCaps::default(),
            })
            .await
            .expect("lease_units");
        assert_eq!(resp.lease.lease_id.as_str(), "lease-3");

        let rec = recorded.lock().unwrap();
        assert_eq!(rec[0].method, "POST");
        assert_eq!(rec[0].path, "/api/leases");
        let sent: serde_json::Value = serde_json::from_slice(&rec[0].body).expect("json body");
        assert_eq!(sent["max_units"], 4);
        assert_eq!(sent["max_bpw"], 4.0);
    }

    #[tokio::test]
    async fn upload_piece_sends_binary_with_lease_headers() {
        let reply = json_reply(serde_json::json!({
            "unit_id": "unit-42",
            "accepted": true,
            "status": "accepted",
            "message": null,
        }));
        let (base, recorded) = spawn_mock(Arc::new(Mutex::new(vec![reply]))).await;
        let client = Client::new(&base).expect("client");
        let piece = sample_piece();
        let expected_body = piece.canonical_bytes().expect("canonical");

        let resp = client
            .upload_piece(
                &UnitId::from("unit-42"),
                "session-tok",
                &lattica_core::LeaseId::from("lease-7"),
                &piece,
            )
            .await
            .expect("upload_piece");
        assert!(resp.accepted);

        let rec = recorded.lock().unwrap();
        assert_eq!(rec[0].method, "PUT");
        assert_eq!(rec[0].path, "/api/pieces/unit-42");
        assert_eq!(
            rec[0].headers.get("authorization").map(String::as_str),
            Some("Bearer session-tok")
        );
        assert_eq!(
            rec[0].headers.get("x-lattica-lease-id").map(String::as_str),
            Some("lease-7")
        );
        assert_eq!(
            rec[0].headers.get("content-type").map(String::as_str),
            Some("application/octet-stream")
        );
        assert_eq!(rec[0].body, expected_body);
    }

    #[tokio::test]
    async fn upload_blob_uses_octet_stream() {
        let reply = json_reply(serde_json::json!({"stored": true}));
        let (base, recorded) = spawn_mock(Arc::new(Mutex::new(vec![reply]))).await;
        let client = Client::new(&base).expect("client");

        let value = client
            .upload_blob("abc123", vec![1, 2, 3, 4])
            .await
            .expect("upload_blob");
        assert_eq!(value["stored"], true);

        let rec = recorded.lock().unwrap();
        assert_eq!(rec[0].method, "PUT");
        assert_eq!(rec[0].path, "/api/blobs/abc123");
        assert_eq!(rec[0].body, vec![1, 2, 3, 4]);
    }

    #[tokio::test]
    async fn non_2xx_maps_to_api_error() {
        let reply = MockReply {
            status: 404,
            content_type: "application/json",
            body: br#"{"error":"lease expired"}"#.to_vec(),
            extra_headers: vec![],
        };
        let (base, _recorded) = spawn_mock(Arc::new(Mutex::new(vec![reply]))).await;
        let client = Client::new(&base).expect("client");
        let err = client
            .job_progress(&lattica_core::JobId::from("nope"))
            .await
            .expect_err("should fail");
        match err {
            ProtoError::Api { status, message } => {
                assert_eq!(status, 404);
                assert_eq!(message, "lease expired");
            }
            other => panic!("unexpected error {other:?}"),
        }
    }

    #[test]
    fn base_url_trailing_slash_trimmed() {
        let client = Client::new("http://127.0.0.1:9999/").expect("client");
        assert_eq!(client.base_url(), "http://127.0.0.1:9999");
        assert!(Client::new("not a url").is_err());
    }

    #[tokio::test]
    async fn download_blob_range_sends_range_header_and_accepts_206() {
        let reply = MockReply {
            status: 206,
            content_type: "application/octet-stream",
            body: vec![10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
            extra_headers: vec![],
        };
        let (base, recorded) = spawn_mock(Arc::new(Mutex::new(vec![reply]))).await;
        let client = Client::new(&base).expect("client");

        let got = client
            .download_blob_range("/api/blobs/abc?sig=1", 10, 19)
            .await
            .expect("download_blob_range");
        assert_eq!(got, vec![10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);

        let rec = recorded.lock().unwrap();
        assert_eq!(rec[0].method, "GET");
        assert_eq!(
            rec[0].headers.get("range").map(String::as_str),
            Some("bytes=10-19")
        );
    }

    #[tokio::test]
    async fn download_blob_range_slices_full_200_response() {
        let full: Vec<u8> = (0..32u8).collect();
        let reply = MockReply {
            status: 200,
            content_type: "application/octet-stream",
            body: full.clone(),
            extra_headers: vec![],
        };
        let (base, _recorded) = spawn_mock(Arc::new(Mutex::new(vec![reply]))).await;
        let client = Client::new(&base).expect("client");

        let got = client
            .download_blob_range("/api/blobs/abc", 4, 9)
            .await
            .expect("download_blob_range");
        assert_eq!(got, full[4..=9].to_vec());
    }

    #[tokio::test]
    async fn download_blob_range_rejects_inverted_range_without_request() {
        let (base, _recorded) = spawn_mock(Arc::new(Mutex::new(Vec::<MockReply>::new()))).await;
        let client = Client::new(&base).expect("client");
        let err = client
            .download_blob_range("/api/blobs/abc", 9, 4)
            .await
            .expect_err("should fail");
        assert!(matches!(err, ProtoError::InvalidRange(_)));
    }

    #[tokio::test]
    async fn download_blob_does_not_leak_bearer_cross_origin() {
        let (base_a, _rec_a) = spawn_mock(Arc::new(Mutex::new(Vec::<MockReply>::new()))).await;
        let (base_b, rec_b) = spawn_mock(Arc::new(Mutex::new(vec![MockReply {
            status: 200,
            content_type: "application/octet-stream",
            body: vec![1, 2, 3, 4],
            extra_headers: vec![],
        }])))
        .await;
        let client = Client::new(&base_a)
            .expect("client")
            .with_bearer_token("secret-session-token");

        let got = client
            .download_blob(&format!("{base_b}/api/blobs/evil"))
            .await
            .expect("download_blob");
        assert_eq!(got, vec![1, 2, 3, 4]);

        let rec = rec_b.lock().unwrap();
        assert_eq!(rec.len(), 1);
        assert!(
            !rec[0].headers.contains_key("authorization"),
            "bearer token leaked to cross-origin host: {:?}",
            rec[0].headers
        );
    }

    #[tokio::test]
    async fn download_blob_range_does_not_leak_bearer_cross_origin() {
        let (base_a, _rec_a) = spawn_mock(Arc::new(Mutex::new(Vec::<MockReply>::new()))).await;
        let (base_b, rec_b) = spawn_mock(Arc::new(Mutex::new(vec![MockReply {
            status: 206,
            content_type: "application/octet-stream",
            body: vec![1, 2, 3, 4],
            extra_headers: vec![("content-range", "bytes 0-3/4".to_owned())],
        }])))
        .await;
        let client = Client::new(&base_a)
            .expect("client")
            .with_bearer_token("secret-session-token");

        let got = client
            .download_blob_range(&format!("{base_b}/api/blobs/evil"), 0, 3)
            .await
            .expect("download_blob_range");
        assert_eq!(got, vec![1, 2, 3, 4]);

        let rec = rec_b.lock().unwrap();
        assert_eq!(rec.len(), 1);
        assert_eq!(
            rec[0].headers.get("range").map(String::as_str),
            Some("bytes=0-3")
        );
        assert!(
            !rec[0].headers.contains_key("authorization"),
            "bearer token leaked to cross-origin host: {:?}",
            rec[0].headers
        );
    }

    #[tokio::test]
    async fn download_blob_sends_bearer_same_origin() {
        let bytes_reply = || MockReply {
            status: 200,
            content_type: "application/octet-stream",
            body: vec![9, 9],
            extra_headers: vec![],
        };
        let (base, recorded) =
            spawn_mock(Arc::new(Mutex::new(vec![bytes_reply(), bytes_reply()]))).await;
        let client = Client::new(&base)
            .expect("client")
            .with_bearer_token("secret-session-token");

        client
            .download_blob("/api/blobs/rel")
            .await
            .expect("relative");
        client
            .download_blob(&format!("{base}/api/blobs/abs"))
            .await
            .expect("absolute");

        let rec = recorded.lock().unwrap();
        assert_eq!(rec.len(), 2);
        assert_eq!(rec[0].path, "/api/blobs/rel");
        assert_eq!(rec[1].path, "/api/blobs/abs");
        for entry in rec.iter() {
            assert_eq!(
                entry.headers.get("authorization").map(String::as_str),
                Some("Bearer secret-session-token")
            );
        }
    }

    #[test]
    fn same_origin_normalizes_ports_host_case_and_fails_closed() {
        let client = Client::new("http://127.0.0.1").expect("client");
        assert!(client.same_origin("/relative"));
        assert!(client.same_origin("http://127.0.0.1:80/any"));
        assert!(!client.same_origin("http://127.0.0.1:81/any"));
        assert!(!client.same_origin("https://127.0.0.1/any"));
        assert!(!client.same_origin("not a url"));

        let upper = Client::new("http://Example.COM").expect("client");
        assert!(upper.same_origin("http://example.com/a"));

        let https = Client::new("https://coordinator.example").expect("client");
        assert!(https.same_origin("/api/blobs/x"));
        assert!(!https.same_origin("http://coordinator.example/api/blobs/x"));
        assert!(https.same_origin("https://coordinator.example:443/api/blobs/x"));
        assert!(!https.same_origin("https://other.example/api/blobs/x"));
    }
}
