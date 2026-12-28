//! Core formats and deterministic data types for Lattica.

mod algorithm;
mod bpw;
mod error;
mod hash;
mod ids;
mod job;
mod manifest;
mod piece;
mod shard;
mod tensor;
mod unit;

pub use algorithm::{AeadAlgorithm, AlgorithmId};
pub use bpw::Bpw;
pub use error::CoreError;
pub use hash::{
    DigestSet, codes_sha256_hex, digest_bytes, digest_hex, merkle_root_blake3, sha256_hex,
    verify_merkle_root,
};
pub use ids::{JobId, LeaseId, UnitId, WorkerId};
pub use job::{Job, JobConfig, JobStatus};
pub use manifest::{
    Manifest, ManifestUnit, ManifestVariant, ReproducibilityInfo, SelectedManifest, ShardDigest,
};
pub use piece::{Piece, PieceHeader, UnitLike};
pub use shard::{
    PieceReceipt, SHARD_FILE_MAGIC, SHARD_RECORD_FORMAT_VERSION, ShardRecord, decode_record_frame,
    encode_record_frame,
};
pub use tensor::Tensor;
pub use unit::{ProjectionKind, SliceRange, Unit};

pub const PIECE_FORMAT_VERSION: u32 = 1;
pub const MANIFEST_FORMAT_VERSION: u32 = 1;
