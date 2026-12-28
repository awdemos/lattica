//! Shared protocol layer for Lattica: OpenAPI 3.1 document, request/response
//! DTOs with canonical signing byte helpers, and a typed reqwest client for
//! the coordinator HTTP API.

mod client;
mod dto;
mod error;
mod openapi;

pub use client::Client;
pub use dto::{
    AuditSummary, CreateJobRequest, CreateJobResponse, CreateUnitSpec, ErrorResponse,
    HeartbeatRequest, HeartbeatResponse, JobConfigFields, JobProgressResponse, LeaderboardEntry,
    LeaseRequest, LeaseResponse, LeaseUnit, PieceUploadResponse, RegisterWorkerRequest,
    RegisterWorkerResponse, ReleaseAttestation, ReleaseInfo, RevocationList, SessionResponse,
    SignedLease, VerifyChallengeRequest, WorkerCaps, attestation_message, certificate_message,
};
pub use error::ProtoError;
pub use openapi::{ApiDocs, openapi, openapi_json};
