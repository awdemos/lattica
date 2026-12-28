//! OpenAPI 3.1 document for the Lattica coordinator HTTP surface.
//!
//! The path template functions below are documentation anchors only; the
//! coordinator implements the real routes with axum. The document is served
//! by the coordinator at `GET /api/openapi.json`.

use utoipa::OpenApi;

use crate::dto::*;

#[allow(dead_code)] // documentation anchor consumed by the OpenApi derive
#[utoipa::path(
    post,
    path = "/api/workers",
    tag = "lattica",
    request_body(content = RegisterWorkerRequest),
    responses(
        (status = 200, description = "Worker registered, challenge issued", body = RegisterWorkerResponse),
        (status = 400, description = "Invalid registration", body = ErrorResponse),
    )
)]
pub fn register_worker() {}

#[allow(dead_code)] // documentation anchor consumed by the OpenApi derive
#[utoipa::path(
    post,
    path = "/api/workers/verify",
    tag = "lattica",
    request_body(content = VerifyChallengeRequest),
    responses(
        (status = 200, description = "Challenge verified, session issued", body = SessionResponse),
        (status = 401, description = "Challenge verification failed", body = ErrorResponse),
    )
)]
pub fn verify_challenge() {}

#[allow(dead_code)] // documentation anchor consumed by the OpenApi derive
#[utoipa::path(
    post,
    path = "/api/jobs",
    tag = "lattica",
    request_body(content = CreateJobRequest),
    responses(
        (status = 200, description = "Job created", body = CreateJobResponse),
        (status = 400, description = "Invalid job spec", body = ErrorResponse),
    )
)]
pub fn create_job() {}

#[allow(dead_code)] // documentation anchor consumed by the OpenApi derive
#[utoipa::path(
    get,
    path = "/api/jobs/{id}",
    tag = "lattica",
    params(("id" = String, Path, description = "Job id")),
    responses(
        (status = 200, description = "Job progress", body = JobProgressResponse),
        (status = 404, description = "Unknown job", body = ErrorResponse),
    )
)]
pub fn job_progress() {}

#[allow(dead_code)] // documentation anchor consumed by the OpenApi derive
#[utoipa::path(
    post,
    path = "/api/jobs/{id}/publish",
    tag = "lattica",
    params(("id" = String, Path, description = "Job id")),
    responses(
        (status = 200, description = "Release manifest and attestation", body = ReleaseInfo),
        (status = 409, description = "Job not ready to publish", body = ErrorResponse),
    )
)]
pub fn publish_release() {}

#[allow(dead_code)] // documentation anchor consumed by the OpenApi derive
#[utoipa::path(
    post,
    path = "/api/leases",
    tag = "lattica",
    request_body(content = LeaseRequest),
    responses(
        (status = 200, description = "Signed lease with unit assignments", body = LeaseResponse),
        (status = 401, description = "Invalid session", body = ErrorResponse),
        (status = 404, description = "No units available", body = ErrorResponse),
    )
)]
pub fn lease_units() {}

#[allow(dead_code)] // documentation anchor consumed by the OpenApi derive
#[utoipa::path(
    post,
    path = "/api/leases/{id}/heartbeat",
    tag = "lattica",
    params(("id" = String, Path, description = "Lease id")),
    request_body(content = HeartbeatRequest),
    responses(
        (status = 200, description = "Heartbeat accepted", body = HeartbeatResponse),
        (status = 401, description = "Invalid lease or session", body = ErrorResponse),
    )
)]
pub fn heartbeat() {}

#[allow(dead_code)] // documentation anchor consumed by the OpenApi derive
#[utoipa::path(
    post,
    path = "/api/leases/{id}/close",
    tag = "lattica",
    params(("id" = String, Path, description = "Lease id")),
    responses(
        (status = 200, description = "Lease closed and remaining units released", body = HeartbeatResponse),
        (status = 404, description = "Unknown lease", body = ErrorResponse),
    )
)]
pub fn close_lease() {}

#[allow(dead_code)] // documentation anchor consumed by the OpenApi derive
#[utoipa::path(
    put,
    path = "/api/pieces/{unit}",
    tag = "lattica",
    params(
        ("unit" = String, Path, description = "Unit id"),
        ("x-lattica-lease-id" = String, Header, description = "Lease covering this unit"),
        ("authorization" = String, Header, description = "Bearer session token"),
    ),
    request_body(content = String, content_type = "application/octet-stream", description = "Canonical bincode piece bytes"),
    responses(
        (status = 200, description = "Piece accepted or rejected with status", body = PieceUploadResponse),
        (status = 401, description = "Invalid session or lease", body = ErrorResponse),
    )
)]
pub fn upload_piece() {}

#[allow(dead_code)] // documentation anchor consumed by the OpenApi derive
#[utoipa::path(
    put,
    path = "/api/blobs/{key}",
    tag = "lattica",
    params(("key" = String, Path, description = "SHA-256 hex key")),
    request_body(content = String, content_type = "application/octet-stream", description = "Raw blob bytes"),
    responses(
        (status = 200, description = "Blob stored", body = String),
        (status = 400, description = "Key does not match blob digest", body = ErrorResponse),
    )
)]
pub fn upload_blob() {}

#[allow(dead_code)] // documentation anchor consumed by the OpenApi derive
#[utoipa::path(
    get,
    path = "/api/blobs/{key}",
    tag = "lattica",
    params(
        ("key" = String, Path, description = "SHA-256 hex key"),
        ("expires" = Option<String>, Query, description = "Expiry unix timestamp for signed URLs"),
        ("sig" = Option<String>, Query, description = "HMAC signature over the key and expiry"),
    ),
    responses(
        (status = 200, description = "Raw blob bytes", content_type = "application/octet-stream", body = String),
        (status = 403, description = "Signature invalid or expired", body = ErrorResponse),
    )
)]
pub fn download_blob() {}

#[allow(dead_code)] // documentation anchor consumed by the OpenApi derive
#[utoipa::path(
    get,
    path = "/api/revocations",
    tag = "lattica",
    responses(
        (status = 200, description = "Signed revocation list", body = RevocationList),
    )
)]
pub fn revocations() {}

#[allow(dead_code)] // documentation anchor consumed by the OpenApi derive
#[utoipa::path(
    get,
    path = "/api/openapi.json",
    tag = "lattica",
    responses(
        (status = 200, description = "OpenAPI 3.1 document"),
    )
)]
pub fn openapi_document() {}

#[derive(OpenApi)]
#[openapi(
    paths(
        register_worker,
        verify_challenge,
        create_job,
        job_progress,
        publish_release,
        lease_units,
        heartbeat,
        close_lease,
        upload_piece,
        upload_blob,
        download_blob,
        revocations,
        openapi_document,
    ),
    components(schemas(
        WorkerCaps,
        RegisterWorkerRequest,
        RegisterWorkerResponse,
        VerifyChallengeRequest,
        SessionResponse,
        JobConfigFields,
        CreateUnitSpec,
        CreateJobRequest,
        CreateJobResponse,
        LeaseRequest,
        SignedLease,
        LeaseUnit,
        LeaseResponse,
        HeartbeatRequest,
        HeartbeatResponse,
        PieceUploadResponse,
        LeaderboardEntry,
        JobProgressResponse,
        AuditSummary,
        ReleaseAttestation,
        ReleaseInfo,
        RevocationList,
        ErrorResponse,
    )),
    tags((name = "lattica", description = "Lattica coordinator API")),
)]
pub struct ApiDocs;

pub fn openapi() -> utoipa::openapi::OpenApi {
    ApiDocs::openapi()
}

pub fn openapi_json() -> String {
    serde_json::to_string_pretty(&openapi()).expect("OpenAPI document serializes")
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::*;

    #[test]
    fn openapi_is_3_1_with_required_paths() {
        let json = openapi_json();
        let doc: Value = serde_json::from_str(&json).expect("valid JSON");
        assert_eq!(doc["openapi"], Value::from("3.1.0"));

        let paths = doc["paths"].as_object().expect("paths object");
        for path in [
            "/api/workers",
            "/api/workers/verify",
            "/api/jobs",
            "/api/jobs/{id}",
            "/api/jobs/{id}/publish",
            "/api/leases",
            "/api/leases/{id}/heartbeat",
            "/api/leases/{id}/close",
            "/api/pieces/{unit}",
            "/api/blobs/{key}",
            "/api/revocations",
            "/api/openapi.json",
        ] {
            assert!(paths.contains_key(path), "missing path {path}");
        }

        let schemas = doc["components"]["schemas"].as_object().expect("schemas");
        assert!(schemas.contains_key("SignedLease"));
        assert!(schemas.contains_key("ReleaseAttestation"));
        assert!(schemas.contains_key("RevocationList"));
    }
}
