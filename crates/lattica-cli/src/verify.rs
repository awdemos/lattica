//! Pure offline release verification and release-directory export helpers.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, bail};
use lattica_core::{AlgorithmId, Manifest, PieceReceipt, decode_record_frame};
use lattica_proto::{
    AuditSummary, ReleaseAttestation, ReleaseInfo, attestation_message, certificate_message,
};
use sha2::{Digest, Sha256};

/// Shard container magic written by the coordinator (ASCII, 8 bytes).
pub const SHARD_MAGIC: &[u8; 8] = b"LATSHRD1";

/// Worker public-key record as stored in `workers.json`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WorkerPubRecord {
    #[serde(with = "alg_ser")]
    pub alg: AlgorithmId,
    pub public_key: Vec<u8>,
}

/// Algorithm ids appear in two spellings on disk: the canonical
/// `as_str` form (`ml-dsa-65`) written by the server and the serde
/// kebab-case variant form (`ml-dsa65`). Both normalize to the same
/// dash-free string, so accept either and always write the canonical one.
mod alg_ser {
    use lattica_core::AlgorithmId;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(alg: &AlgorithmId, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(alg.as_str())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<AlgorithmId, D::Error> {
        let s = String::deserialize(d)?;
        let normalized = s.replace('-', "");
        AlgorithmId::ALL
            .into_iter()
            .find(|alg| alg.as_str().replace('-', "") == normalized)
            .ok_or_else(|| serde::de::Error::custom(format!("unknown algorithm {s}")))
    }
}

/// Result of a full offline verification run.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ReleaseVerificationReport {
    pub ok: bool,
    pub job_id: String,
    pub shards_checked: usize,
    pub pieces_checked: usize,
    pub root_key_id: String,
    pub release_key_id: String,
    pub audit: Option<AuditSummary>,
}

fn sha256_32(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn hex_decode(text: &str) -> anyhow::Result<Vec<u8>> {
    if !text.len().is_multiple_of(2) {
        bail!("hex string has odd length");
    }
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks(2) {
        let hi = (pair[0] as char).to_digit(16);
        let lo = (pair[1] as char).to_digit(16);
        let (Some(hi), Some(lo)) = (hi, lo) else {
            bail!("invalid hex digit in {text:?}");
        };
        out.push((hi * 16 + lo) as u8);
    }
    Ok(out)
}

fn check_basename(file: &str, what: &str) -> anyhow::Result<()> {
    if file.is_empty() || file.contains('/') || file.contains('\\') || file == "." || file == ".." {
        bail!("{what} {file:?} is not a plain basename");
    }
    Ok(())
}

fn load_attestation(dir: &Path) -> anyhow::Result<ReleaseAttestation> {
    match std::fs::read(dir.join("attestation.json")) {
        Ok(bytes) => Ok(serde_json::from_slice(&bytes).context("parsing attestation.json")?),
        Err(_) => {
            let bytes = std::fs::read(dir.join("release.json"))
                .context("neither attestation.json nor release.json found in release dir")?;
            let info: ReleaseInfo =
                serde_json::from_slice(&bytes).context("parsing release.json")?;
            Ok(info.attestation)
        }
    }
}

/// Verify a Lattica release directory end to end: manifest digests, shard
/// sha256/blake3/length, Merkle roots, key ids, SLH-DSA root certificate,
/// ML-DSA-87 release signature, and every piece signature referenced by the
/// manifest variants. Returns `Err` on any mismatch; never panics.
pub fn verify_release_dir(
    dir: &Path,
    expected_root_public_key: Option<&[u8]>,
) -> anyhow::Result<ReleaseVerificationReport> {
    let manifest_bytes =
        std::fs::read(dir.join("manifest.json")).context("reading manifest.json")?;
    let manifest: Manifest =
        serde_json::from_slice(&manifest_bytes).context("parsing manifest.json")?;
    let att = load_attestation(dir)?;

    let workers_path = dir.join("workers.json");
    let workers: BTreeMap<String, WorkerPubRecord> = match std::fs::read(&workers_path) {
        Ok(bytes) => serde_json::from_slice(&bytes).context("parsing workers.json")?,
        Err(_) => BTreeMap::new(),
    };

    // Algorithm policy for the release chain.
    if att.release_alg != AlgorithmId::MlDsa87 {
        bail!("release algorithm {} is not ml-dsa-87", att.release_alg);
    }
    if att.root_alg != AlgorithmId::SlhDsaShake128f {
        bail!("root algorithm {} is not slh-dsa-shake-128f", att.root_alg);
    }
    if !att.release_alg.is_signature() || !att.root_alg.is_signature() {
        bail!("release or root algorithm is not a signature algorithm");
    }

    // Key ids must match the embedded public keys.
    if lattica_crypto::key_id(att.release_alg, &att.release_public_key) != att.release_key_id {
        bail!("release key id does not match release public key");
    }
    if lattica_crypto::key_id(att.root_alg, &att.root_public_key) != att.root_key_id {
        bail!("root key id does not match root public key");
    }

    // The attestation binds the exact manifest.json bytes on disk. The
    // server stores it as the hex encoding of the digest, so accept both a
    // 32-byte raw digest and a 64-character hex string.
    let manifest_digest = sha256_32(&manifest_bytes);
    let digest_matches = if att.manifest_sha256.len() == 32 {
        att.manifest_sha256 == manifest_digest.to_vec()
    } else if att.manifest_sha256.len() == 64 {
        let text = std::str::from_utf8(&att.manifest_sha256)
            .context("manifest_sha256 is not valid utf-8")?;
        let decoded = hex_decode(text).context("manifest_sha256 is not hex")?;
        decoded == manifest_digest.to_vec()
    } else {
        false
    };
    if !digest_matches {
        bail!("sha256 of manifest.json bytes does not match attestation.manifest_sha256");
    }

    // Shard file digests. The bytes are cached for the piece pass below.
    let mut shard_cache: HashMap<String, Vec<u8>> = HashMap::new();
    let mut shards_checked = 0usize;
    for shard in &manifest.shards {
        check_basename(&shard.file, "shard")?;
        let bytes = std::fs::read(dir.join("shards").join(&shard.file))
            .with_context(|| format!("reading shard {}", shard.file))?;
        if bytes.len() as u64 != shard.byte_length {
            bail!(
                "shard {} length {} does not match manifest byte_length {}",
                shard.file,
                bytes.len(),
                shard.byte_length
            );
        }
        if sha256_32(&bytes) != shard.sha256 {
            bail!("shard {} sha256 mismatch", shard.file);
        }
        if *blake3::hash(&bytes).as_bytes() != shard.blake3 {
            bail!("shard {} blake3 mismatch", shard.file);
        }
        shard_cache.insert(shard.file.clone(), bytes);
        shards_checked += 1;
    }

    // Merkle root: use the manifest's own sort order (by file name).
    let mut sorted = manifest.clone();
    sorted.compute_merkle_root();
    if sorted.merkle_root != manifest.merkle_root {
        bail!("manifest.merkle_root does not match recomputed shard Merkle root");
    }
    if sorted.merkle_root != att.merkle_root {
        bail!("attestation merkle root does not match manifest Merkle root");
    }

    if let Some(expected) = expected_root_public_key
        && expected != att.root_public_key
    {
        bail!("root public key does not match the expected pin");
    }

    // Root certificate: SLH-DSA over the release key certificate message.
    let cert_msg = certificate_message(
        att.release_alg,
        &att.release_public_key,
        &att.release_key_id,
        &att.merkle_root,
    );
    lattica_crypto::verify(
        att.root_alg,
        &att.root_public_key,
        &cert_msg,
        &att.root_certificate_signature,
    )
    .context("root certificate signature verification failed")?;

    // Release signature: ML-DSA-87 over the full attestation message.
    lattica_crypto::verify(
        att.release_alg,
        &att.release_public_key,
        &attestation_message(&att),
        &att.release_signature,
    )
    .context("release signature verification failed")?;

    // Worker receipts: shard bytes are model-only, so the signatures live
    // in receipts.json, whose exact bytes the attestation binds.
    let receipts_bytes =
        std::fs::read(dir.join("receipts.json")).context("reading receipts.json")?;
    if sha256_32(&receipts_bytes) != att.receipts_sha256 {
        bail!("sha256 of receipts.json bytes does not match attestation.receipts_sha256");
    }
    let receipts: Vec<PieceReceipt> =
        serde_json::from_slice(&receipts_bytes).context("parsing receipts.json")?;
    let mut receipt_map: HashMap<(String, u16), &PieceReceipt> = HashMap::new();
    for receipt in &receipts {
        let key = (
            receipt.unit_id.as_str().to_owned(),
            receipt.width.as_hundredths(),
        );
        if receipt_map.insert(key, receipt).is_some() {
            bail!(
                "duplicate receipt for unit {} at width {}",
                receipt.unit_id,
                receipt.width
            );
        }
    }

    // Piece-level verification for every manifest variant.
    let mut pieces_checked = 0usize;
    for unit in &manifest.units {
        for variant in &unit.variants {
            check_basename(&variant.shard, "variant shard")?;
            let bytes = shard_cache
                .get(&variant.shard)
                .with_context(|| format!("variant references unknown shard {}", variant.shard))?;
            let receipt = receipt_map
                .get(&(
                    unit.unit_id.as_str().to_owned(),
                    variant.width.as_hundredths(),
                ))
                .with_context(|| {
                    format!(
                        "no receipt for unit {} variant width {}",
                        unit.unit_id, variant.width
                    )
                })?;
            verify_piece_at(
                bytes,
                unit.row_start,
                unit.row_end,
                variant,
                receipt,
                &workers,
            )
            .with_context(|| {
                format!(
                    "verifying piece for unit {} variant width {}",
                    unit.unit_id, variant.width
                )
            })?;
            pieces_checked += 1;
        }
    }

    Ok(ReleaseVerificationReport {
        ok: true,
        job_id: manifest.job_id.to_string(),
        shards_checked,
        pieces_checked,
        root_key_id: att.root_key_id,
        release_key_id: att.release_key_id,
        audit: att.audit,
    })
}

fn verify_piece_at(
    shard_bytes: &[u8],
    row_start: usize,
    row_end: usize,
    variant: &lattica_core::ManifestVariant,
    receipt: &PieceReceipt,
    workers: &BTreeMap<String, WorkerPubRecord>,
) -> anyhow::Result<()> {
    if shard_bytes.len() < SHARD_MAGIC.len() || &shard_bytes[..SHARD_MAGIC.len()] != SHARD_MAGIC {
        bail!("shard missing LATSHRD1 magic");
    }
    let offset = variant.byte_offset as usize;
    let length = variant.byte_length as usize;
    if length <= 8 {
        bail!("variant byte_length {length} too small for a framed record");
    }
    if offset
        .checked_add(length)
        .is_none_or(|end| end > shard_bytes.len())
    {
        bail!("variant range {offset}..{length} outside shard file");
    }
    let frame = &shard_bytes[offset..offset + length];
    let record = decode_record_frame(frame).context("decoding shard record frame")?;
    if record.model_blake3() != variant.piece_blake3 {
        bail!("piece blake3 does not match variant piece_blake3");
    }
    if receipt.piece_blake3 != variant.piece_blake3 {
        bail!("receipt piece_blake3 does not match variant");
    }
    let piece = record
        .to_piece(receipt.sig_alg, receipt.key_id.clone())
        .context("rebuilding piece from record")?;
    piece.verify_digests().context("piece digest mismatch")?;
    if piece.header.shape.first().copied() != Some(row_end.saturating_sub(row_start)) {
        bail!(
            "piece shape {:?} does not match unit row range {row_start}..{row_end}",
            piece.header.shape
        );
    }
    let key = workers
        .get(&receipt.key_id)
        .with_context(|| format!("no worker public key for key id {}", receipt.key_id))?;
    if lattica_crypto::key_id(key.alg, &key.public_key) != receipt.key_id {
        bail!("workers.json key id does not match its public key");
    }
    lattica_crypto::verify(
        receipt.sig_alg,
        &key.public_key,
        &piece.signing_bytes(),
        &receipt.signature,
    )
    .context("piece signature verification failed")?;
    Ok(())
}

/// Copy a release directory (the four JSON files plus `shards/`) from `from`
/// to `to`, removing stale shard files in `to/shards` first.
pub fn copy_release_dir(from: &Path, to: &Path) -> anyhow::Result<()> {
    let manifest_src = from.join("manifest.json");
    if !manifest_src.is_file() {
        bail!(
            "{} is not a release directory (no manifest.json)",
            from.display()
        );
    }
    std::fs::create_dir_all(to.join("shards"))
        .with_context(|| format!("creating {}", to.display()))?;
    let stale = to.join("shards");
    if stale.is_dir() {
        for entry in std::fs::read_dir(&stale)?.flatten() {
            let _ = std::fs::remove_file(entry.path());
        }
    }
    for name in [
        "manifest.json",
        "attestation.json",
        "release.json",
        "workers.json",
        "receipts.json",
    ] {
        let src = from.join(name);
        if src.is_file() {
            std::fs::copy(&src, to.join(name)).with_context(|| format!("copying {name}"))?;
        } else if name == "receipts.json" {
            let _ = std::fs::remove_file(to.join(name));
        }
    }
    let src_shards = from.join("shards");
    if src_shards.is_dir() {
        for entry in std::fs::read_dir(&src_shards)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_file() {
                std::fs::copy(&path, to.join("shards").join(entry.file_name())).with_context(
                    || format!("copying shard {}", entry.file_name().to_string_lossy()),
                )?;
            }
        }
    }
    Ok(())
}

/// Count manifest-referenced canonical piece receipts signed by `key_id`.
///
/// Returns the number of `(unit, width)` variant entries in `manifest.json`
/// whose `receipts.json` entry carries `key_id`. Used by `demo --poison-one`
/// to prove no canonical model bytes came from the fault-injecting worker.
pub fn count_canonical_pieces_by_key(release_dir: &Path, key_id: &str) -> anyhow::Result<usize> {
    let manifest_bytes = std::fs::read(release_dir.join("manifest.json"))
        .context("reading manifest.json for key audit")?;
    let manifest: lattica_core::Manifest =
        serde_json::from_slice(&manifest_bytes).context("parsing manifest.json for key audit")?;
    let receipts_bytes = std::fs::read(release_dir.join("receipts.json"))
        .context("reading receipts.json for key audit")?;
    let receipts: Vec<PieceReceipt> =
        serde_json::from_slice(&receipts_bytes).context("parsing receipts.json for key audit")?;
    let mut receipt_map: HashMap<(String, u16), &PieceReceipt> = HashMap::new();
    for receipt in &receipts {
        receipt_map.insert(
            (
                receipt.unit_id.as_str().to_owned(),
                receipt.width.as_hundredths(),
            ),
            receipt,
        );
    }
    let mut shard_cache: std::collections::HashMap<String, Vec<u8>> =
        std::collections::HashMap::new();
    let mut count = 0usize;
    for unit in &manifest.units {
        for variant in &unit.variants {
            let file_name = variant.shard.as_str();
            if !shard_cache.contains_key(file_name) {
                let bytes = std::fs::read(release_dir.join("shards").join(file_name))
                    .with_context(|| format!("reading shard {file_name}"))?;
                shard_cache.insert(file_name.to_owned(), bytes);
            }
            let shard = shard_cache.get(file_name).expect("shard cached above");
            let start = usize::try_from(variant.byte_offset).context("byte_offset fits usize")?;
            let len = usize::try_from(variant.byte_length).context("byte_length fits usize")?;
            let end = start.checked_add(len).context("variant range overflow")?;
            let frame = shard
                .get(start..end)
                .with_context(|| format!("variant range outside shard {file_name}"))?;
            let record = decode_record_frame(frame).context("decoding canonical variant frame")?;
            let receipt = receipt_map
                .get(&(
                    unit.unit_id.as_str().to_owned(),
                    variant.width.as_hundredths(),
                ))
                .with_context(|| {
                    format!(
                        "no receipt for unit {} variant width {}",
                        unit.unit_id, variant.width
                    )
                })?;
            if record.model_blake3() != variant.piece_blake3 {
                bail!(
                    "shard record blake3 for unit {} variant width {} does not match manifest",
                    unit.unit_id,
                    variant.width
                );
            }
            if receipt.key_id == key_id && receipt.piece_blake3 == variant.piece_blake3 {
                count += 1;
            }
        }
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basename_validation() {
        assert!(check_basename("shard-00000.lat", "shard").is_ok());
        assert!(check_basename("nested/shard.lat", "shard").is_err());
        assert!(check_basename("../evil", "shard").is_err());
        assert!(check_basename("..", "shard").is_err());
        assert!(check_basename("", "shard").is_err());
    }
}
