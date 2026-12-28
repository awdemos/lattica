//! Reproducible model-only shard records.
//!
//! A [`ShardRecord`] carries the model payload of a [`Piece`] (codes,
//! scales, index, and the deterministic header fields that describe them)
//! but never any worker identity or signature bytes. Two independent
//! pipeline runs that quantize the same unit therefore produce identical
//! record bytes even though their worker signing keys differ; the worker
//! signature travels separately in the release `receipts.json`.
//!
//! Records are stored in shard files as length-prefixed frames:
//!
//! ```text
//! +-------------------+---------------------------+
//! | total_len: u64 LE | postcard(ShardRecord)     |
//! +-------------------+---------------------------+
//! ```
//!
//! where `total_len` is the frame length including its own 8-byte prefix.

use serde::{Deserialize, Serialize};

use crate::{AlgorithmId, Bpw, CoreError, Piece, UnitId, digest_bytes};

/// Wire format version for [`ShardRecord`].
pub const SHARD_RECORD_FORMAT_VERSION: u32 = 1;

/// Magic prefix of a Lattica shard container (ASCII, 8 bytes).
pub const SHARD_FILE_MAGIC: &[u8; 8] = b"LATSHRD1";

const SHARD_RECORD_MAX_BYTES: usize = 256 * 1024 * 1024;

/// Model-only projection of a [`Piece`], safe to embed in reproducible
/// shard bytes. Never carries `key_id`, `sig_alg`, or `signature`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardRecord {
    pub format_version: u32,
    pub unit_id: UnitId,
    pub shape: Vec<usize>,
    pub width: Bpw,
    pub codebook_id: u64,
    pub chunk_len: u32,
    pub codes: Vec<u32>,
    pub scales: Vec<f32>,
    pub index: Vec<u32>,
}

impl ShardRecord {
    pub fn from_piece(piece: &Piece) -> Self {
        Self {
            format_version: SHARD_RECORD_FORMAT_VERSION,
            unit_id: piece.header.unit_id.clone(),
            shape: piece.header.shape.clone(),
            width: piece.header.width,
            codebook_id: piece.header.codebook_id,
            chunk_len: piece.header.chunk_len,
            codes: piece.codes.clone(),
            scales: piece.scales.clone(),
            index: piece.index.clone(),
        }
    }

    /// Rebuild a [`Piece`] skeleton with the given worker signature identity.
    /// Digests are recomputed from the model bytes, so the result matches the
    /// original piece's `header.blake3`/`header.sha256`.
    pub fn to_piece(
        &self,
        sig_alg: AlgorithmId,
        key_id: impl Into<String>,
    ) -> Result<Piece, CoreError> {
        Piece::new(
            sig_alg,
            key_id,
            self.unit_id.clone(),
            self.shape.clone(),
            self.width,
            self.codebook_id,
            self.chunk_len,
            self.codes.clone(),
            self.scales.clone(),
            self.index.clone(),
        )
    }

    /// BLAKE3 over the canonical model payload, identical to
    /// `Piece::payload_bytes` digesting: reproducible across runs.
    pub fn model_blake3(&self) -> [u8; 32] {
        let bytes = postcard::to_allocvec(&(&self.codes, &self.scales, &self.index))
            .expect("shard record fields are serializable");
        digest_bytes(&bytes).blake3
    }

    pub fn to_model_bytes(&self) -> Result<Vec<u8>, CoreError> {
        postcard::to_allocvec(self).map_err(|e| CoreError::Serialization(e.to_string()))
    }

    pub fn from_model_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        if bytes.len() > SHARD_RECORD_MAX_BYTES {
            return Err(CoreError::Serialization(
                "shard record exceeds size limit".to_owned(),
            ));
        }
        let (record, rest): (Self, &[u8]) = postcard::take_from_bytes(bytes)
            .map_err(|e| CoreError::Serialization(e.to_string()))?;
        if !rest.is_empty() {
            return Err(CoreError::Serialization(
                "trailing bytes in shard record".to_owned(),
            ));
        }
        if record.format_version != SHARD_RECORD_FORMAT_VERSION {
            return Err(CoreError::Integrity(format!(
                "unsupported shard record format version {}",
                record.format_version
            )));
        }
        Ok(record)
    }
}

/// Encode one record as a length-prefixed frame. The 8-byte little-endian
/// prefix equals the total frame length including the prefix itself.
pub fn encode_record_frame(record: &ShardRecord) -> Result<Vec<u8>, CoreError> {
    let payload = record.to_model_bytes()?;
    let total = 8 + payload.len();
    let mut frame = Vec::with_capacity(total);
    frame.extend_from_slice(&(total as u64).to_le_bytes());
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Decode one length-prefixed frame back into a [`ShardRecord`]. Never
/// panics: every malformed input surfaces as [`CoreError`].
pub fn decode_record_frame(frame: &[u8]) -> Result<ShardRecord, CoreError> {
    if frame.len() < 8 {
        return Err(CoreError::Serialization(
            "shard frame shorter than length prefix".to_owned(),
        ));
    }
    let declared = u64::from_le_bytes(frame[..8].try_into().expect("8 bytes")) as usize;
    if declared != frame.len() {
        return Err(CoreError::Integrity(format!(
            "shard frame length prefix {declared} does not match frame length {}",
            frame.len()
        )));
    }
    ShardRecord::from_model_bytes(&frame[8..])
}

/// One worker signature binding a packed shard record to its signer.
/// Stored in the release `receipts.json`, whose SHA-256 is bound into the
/// release attestation via `receipts_sha256`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PieceReceipt {
    pub unit_id: UnitId,
    pub width: Bpw,
    pub sig_alg: AlgorithmId,
    pub key_id: String,
    pub piece_blake3: [u8; 32],
    pub signature: Vec<u8>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PIECE_FORMAT_VERSION;

    fn sample_piece() -> Piece {
        Piece {
            header: crate::PieceHeader {
                format_version: PIECE_FORMAT_VERSION,
                unit_id: UnitId::from("unit-shard-1"),
                sig_alg: AlgorithmId::MlDsa65,
                key_id: "worker-key-1".to_owned(),
                shape: vec![4, 8],
                width: Bpw::new(2.0).expect("constant width"),
                codebook_id: 7,
                chunk_len: 2,
                sha256: [0; 32],
                blake3: [0; 32],
                xxh64: 0,
            },
            codes: vec![1, 2, 3, 4],
            scales: vec![0.5, 0.25],
            index: vec![0, 1],
            signature: vec![9; 32],
        }
    }

    #[test]
    fn record_roundtrip_preserves_piece_digests() {
        let mut piece = sample_piece();
        piece.recompute_digests();
        let record = ShardRecord::from_piece(&piece);
        let rebuilt = record
            .to_piece(AlgorithmId::MlDsa65, "worker-key-1")
            .expect("to_piece");
        assert_eq!(rebuilt.header.blake3, piece.header.blake3);
        assert_eq!(rebuilt.header.sha256, piece.header.sha256);
        assert_eq!(rebuilt.header.unit_id, piece.header.unit_id);
        assert_eq!(rebuilt.header.shape, piece.header.shape);
        assert_eq!(rebuilt.codes, piece.codes);
        assert_eq!(rebuilt.scales, piece.scales);
        assert_eq!(rebuilt.index, piece.index);
        assert!(rebuilt.signature.is_empty());
    }

    #[test]
    fn model_blake3_matches_piece_payload() {
        let mut piece = sample_piece();
        piece.recompute_digests();
        let record = ShardRecord::from_piece(&piece);
        assert_eq!(record.model_blake3(), piece.piece_blake3());
    }

    #[test]
    fn record_bytes_ignore_worker_identity() {
        let piece = sample_piece();
        let a = ShardRecord::from_piece(&piece)
            .to_model_bytes()
            .expect("bytes");
        let other = Piece {
            header: crate::PieceHeader {
                sig_alg: AlgorithmId::MlDsa87,
                key_id: "another-key".to_owned(),
                ..piece.header.clone()
            },
            signature: vec![1; 64],
            ..piece.clone()
        };
        let b = ShardRecord::from_piece(&other)
            .to_model_bytes()
            .expect("bytes");
        assert_eq!(a, b);
    }

    #[test]
    fn frame_roundtrip() {
        let record = ShardRecord::from_piece(&sample_piece());
        let frame = encode_record_frame(&record).expect("encode");
        assert_eq!(
            u64::from_le_bytes(frame[..8].try_into().expect("8")) as usize,
            frame.len()
        );
        let back = decode_record_frame(&frame).expect("decode");
        assert_eq!(back, record);
    }

    #[test]
    fn model_bytes_roundtrip() {
        let record = ShardRecord::from_piece(&sample_piece());
        let bytes = record.to_model_bytes().expect("bytes");
        let back = ShardRecord::from_model_bytes(&bytes).expect("from bytes");
        assert_eq!(back, record);
    }

    #[test]
    fn frame_rejects_bad_prefix_and_trailing() {
        let record = ShardRecord::from_piece(&sample_piece());
        let frame = encode_record_frame(&record).expect("encode");

        // Prefix disagrees with frame length.
        let mut bad = frame.clone();
        bad[0] ^= 0x01;
        assert!(decode_record_frame(&bad).is_err());

        // Too short for the prefix.
        assert!(decode_record_frame(&frame[..7]).is_err());

        // Trailing bytes inside the declared record.
        let mut extra = frame.clone();
        extra.push(0);
        assert!(decode_record_frame(&extra).is_err());
    }

    #[test]
    fn rejects_unknown_format_version() {
        let mut record = ShardRecord::from_piece(&sample_piece());
        record.format_version = 99;
        let bytes = record.to_model_bytes().expect("bytes");
        assert!(matches!(
            ShardRecord::from_model_bytes(&bytes),
            Err(CoreError::Integrity(_))
        ));
    }
}
