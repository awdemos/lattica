use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sha3::Sha3_256;
use xxhash_rust::xxh64::xxh64;

use crate::CoreError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DigestSet {
    pub sha256: [u8; 32],
    pub sha3_256: [u8; 32],
    pub blake3: [u8; 32],
    pub xxh64: u64,
}

pub fn digest_bytes(data: &[u8]) -> DigestSet {
    let sha256: [u8; 32] = Sha256::digest(data).into();
    let sha3_256: [u8; 32] = Sha3_256::digest(data).into();
    let blake3: [u8; 32] = *blake3::hash(data).as_bytes();
    let xxh64 = xxh64(data, 0);
    DigestSet {
        sha256,
        sha3_256,
        blake3,
        xxh64,
    }
}

pub fn digest_hex(data: &[u8]) -> String {
    hex::encode(blake3::hash(data).as_bytes())
}

pub fn sha256_hex(data: &[u8]) -> String {
    hex::encode(Sha256::digest(data))
}

pub fn merkle_root_blake3(leaves: &[[u8; 32]]) -> [u8; 32] {
    if leaves.is_empty() {
        return *blake3::hash(b"lattica/merkle/empty-v1").as_bytes();
    }
    let mut level: Vec<[u8; 32]> = leaves
        .iter()
        .map(|leaf| {
            let mut hasher = blake3::Hasher::new();
            hasher.update(b"lattica/merkle/leaf/v1");
            hasher.update(leaf);
            *hasher.finalize().as_bytes()
        })
        .collect();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        for pair in level.chunks(2) {
            let left = pair[0];
            let right = pair.get(1).copied().unwrap_or(left);
            let mut hasher = blake3::Hasher::new();
            hasher.update(b"lattica/merkle/node/v1");
            hasher.update(&left);
            hasher.update(&right);
            next.push(*hasher.finalize().as_bytes());
        }
        level = next;
    }
    level[0]
}

pub fn verify_merkle_root(leaves: &[[u8; 32]], expected: &[u8; 32]) -> Result<(), CoreError> {
    let actual = merkle_root_blake3(leaves);
    if &actual != expected {
        return Err(CoreError::Integrity(
            "BLAKE3 Merkle root mismatch".to_owned(),
        ));
    }
    Ok(())
}

/// SHA-256 hex digest over the little-endian u32 codes of a piece, used for known-answer canaries.
pub fn codes_sha256_hex(codes: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(codes.len() * 4);
    for code in codes {
        bytes.extend_from_slice(&code.to_le_bytes());
    }
    sha256_hex(&bytes)
}
