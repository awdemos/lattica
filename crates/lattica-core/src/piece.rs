use serde::{Deserialize, Serialize};

use crate::{AlgorithmId, Bpw, CoreError, DigestSet, PIECE_FORMAT_VERSION, UnitId, digest_bytes};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PieceHeader {
    pub format_version: u32,
    pub unit_id: UnitId,
    pub sig_alg: AlgorithmId,
    pub key_id: String,
    pub shape: Vec<usize>,
    pub width: Bpw,
    pub codebook_id: u64,
    pub chunk_len: u32,
    pub sha256: [u8; 32],
    pub blake3: [u8; 32],
    pub xxh64: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Piece {
    pub header: PieceHeader,
    pub codes: Vec<u32>,
    pub scales: Vec<f32>,
    pub index: Vec<u32>,
    pub signature: Vec<u8>,
}

impl Piece {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        sig_alg: AlgorithmId,
        key_id: impl Into<String>,
        unit_id: UnitId,
        shape: Vec<usize>,
        width: Bpw,
        codebook_id: u64,
        chunk_len: u32,
        codes: Vec<u32>,
        scales: Vec<f32>,
        index: Vec<u32>,
    ) -> Result<Self, CoreError> {
        if codes.is_empty() || scales.is_empty() || index.is_empty() {
            return Err(CoreError::Integrity(
                "piece arrays must be non-empty".to_owned(),
            ));
        }
        let mut piece = Self {
            header: PieceHeader {
                format_version: PIECE_FORMAT_VERSION,
                unit_id,
                sig_alg,
                key_id: key_id.into(),
                shape,
                width,
                codebook_id,
                chunk_len,
                sha256: [0; 32],
                blake3: [0; 32],
                xxh64: 0,
            },
            codes,
            scales,
            index,
            signature: Vec::new(),
        };
        piece.recompute_digests();
        Ok(piece)
    }

    pub fn payload_bytes(&self) -> Result<Vec<u8>, CoreError> {
        encode_canonical(&(&self.codes, &self.scales, &self.index))
    }

    pub fn recompute_digests(&mut self) {
        if let Ok(bytes) = self.payload_bytes() {
            let d: DigestSet = digest_bytes(&bytes);
            self.header.sha256 = d.sha256;
            self.header.blake3 = d.blake3;
            self.header.xxh64 = d.xxh64;
        }
    }

    pub fn signing_bytes(&self) -> Vec<u8> {
        encode_canonical(&(&self.header, &self.codes, &self.scales, &self.index))
            .expect("piece signing fields are serializable")
    }

    pub fn canonical_bytes(&self) -> Result<Vec<u8>, CoreError> {
        encode_canonical(self)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        if bytes.len() > 256 * 1024 * 1024 {
            return Err(CoreError::Serialization(
                "piece exceeds size limit".to_owned(),
            ));
        }
        let (piece, rest): (Self, &[u8]) = postcard::take_from_bytes(bytes)
            .map_err(|e| CoreError::Serialization(e.to_string()))?;
        if !rest.is_empty() {
            return Err(CoreError::Serialization(
                "trailing bytes in piece".to_owned(),
            ));
        }
        Ok(piece)
    }

    pub fn verify_digests(&self) -> Result<(), CoreError> {
        if self.header.format_version != PIECE_FORMAT_VERSION {
            return Err(CoreError::Integrity(format!(
                "unsupported piece format version {}",
                self.header.format_version
            )));
        }
        let bytes = self.payload_bytes()?;
        let d = digest_bytes(&bytes);
        if d.sha256 != self.header.sha256 || d.blake3 != self.header.blake3 {
            return Err(CoreError::Integrity(
                "piece SHA-256 or BLAKE3 mismatch".to_owned(),
            ));
        }
        Ok(())
    }

    pub fn verify_structure(&self, expected_unit: &UnitLike<'_>) -> Result<(), CoreError> {
        self.verify_digests()?;
        if self.header.unit_id.as_str() != expected_unit.id.as_str()
            || self.header.shape.as_slice() != expected_unit.shape
        {
            return Err(CoreError::Integrity(
                "piece unit or shape mismatch".to_owned(),
            ));
        }
        if self.header.width != expected_unit.width {
            return Err(CoreError::Integrity("piece bit-width mismatch".to_owned()));
        }
        if self.scales.iter().any(|s| !s.is_finite() || *s <= 0.0) {
            return Err(CoreError::Integrity(
                "piece scales must be finite and positive".to_owned(),
            ));
        }
        if let Some(max_code) = expected_unit.max_code
            && self.codes.iter().any(|&c| c >= max_code)
        {
            return Err(CoreError::Integrity(
                "piece code outside codebook range".to_owned(),
            ));
        }
        Ok(())
    }

    pub fn piece_blake3(&self) -> [u8; 32] {
        self.header.blake3
    }
}

pub struct UnitLike<'a> {
    pub id: &'a UnitId,
    pub shape: &'a [usize],
    pub width: Bpw,
    pub max_code: Option<u32>,
}

fn encode_canonical<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>, CoreError> {
    postcard::to_allocvec(value).map_err(|e| CoreError::Serialization(e.to_string()))
}
