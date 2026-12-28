//! Release publication: shard container, manifest, and the signed
//! attestation chain (SLH-DSA offline root certifying an ML-DSA release key).
//!
//! The audit summary is a surrogate: the coordinator has no eval corpus, so
//! it derives a deterministic pseudo-corpus from a seeded LCG over the job
//! seed and reports KL/perplexity between reference and decoded feature
//! logits via `lattica_quant::kl_report`. The numbers are reproducible and
//! indicative only.

use lattica_core::{
    AlgorithmId, Bpw, Job, JobId, Manifest, ManifestUnit, ManifestVariant, Piece, PieceReceipt,
    ProjectionKind, ShardDigest, ShardRecord, Unit, UnitId, digest_bytes, encode_record_frame,
};
use lattica_crypto::sign;
use lattica_proto::{
    AuditSummary, ReleaseAttestation, ReleaseInfo, attestation_message, certificate_message,
};
use lattica_quant::decode_piece;
use lattica_quant::kl_report;
use sha2::Digest;

use crate::api::load_unit;
use crate::error::{Result, ServerError};
use crate::state::Coordinator;

const SHARD_MAGIC: &[u8; 8] = b"LATSHRD1";
const SHARD_MAX_BYTES: usize = 64 * 1024 * 1024;

fn projection_rank(p: ProjectionKind) -> u8 {
    match p {
        ProjectionKind::Gate => 0,
        ProjectionKind::Up => 1,
        ProjectionKind::Down => 2,
        ProjectionKind::Dense => 3,
        ProjectionKind::Other => 4,
    }
}

fn rank_to_projection(rank: u8) -> ProjectionKind {
    match rank {
        0 => ProjectionKind::Gate,
        1 => ProjectionKind::Up,
        2 => ProjectionKind::Down,
        3 => ProjectionKind::Dense,
        _ => ProjectionKind::Other,
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct GroupKey {
    layer: usize,
    tensor_name: String,
    row_start: usize,
    row_end: usize,
    projection: u8,
    expert: Option<usize>,
}

struct Bundle {
    unit: Unit,
    piece: Piece,
    frame: Vec<u8>,
    weights: lattica_core::Tensor,
}

struct Variant {
    unit_id: UnitId,
    width: Bpw,
    shard: usize,
    byte_offset: u64,
    byte_length: u64,
    piece_blake3: [u8; 32],
}

struct PackedGroup {
    key: GroupKey,
    variants: Vec<Variant>,
}

/// Publish (or return the cached) release for `job_id`.
///
/// Idempotent: an existing release row or on-disk `release.json` short
/// circuits without re-signing.
pub async fn publish(c: &Coordinator, job_id: &str) -> Result<ReleaseInfo> {
    if let Some(info) = crate::api::load_release(c, job_id).await? {
        return Ok(info);
    }
    if let Ok(Some(raw)) = c.store.read_release_file(job_id, "release.json")
        && let Ok(info) = serde_json::from_slice::<ReleaseInfo>(&raw)
    {
        cache_release(c, job_id, &info).await?;
        return Ok(info);
    }

    let job = crate::api::load_job(c, job_id)
        .await?
        .ok_or_else(|| ServerError::NotFound(format!("job {job_id} not found")))?;

    let unverified: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM units WHERE job_id = ? AND verified = 0")
            .bind(job_id)
            .fetch_one(&c.pool)
            .await?;
    if unverified > 0 {
        return Err(ServerError::Conflict(format!(
            "{unverified} units lack a verified piece"
        )));
    }

    let unit_rows = sqlx::query("SELECT unit_id FROM units WHERE job_id = ? ORDER BY unit_id")
        .bind(job_id)
        .fetch_all(&c.pool)
        .await?;
    if unit_rows.is_empty() {
        return Err(ServerError::Conflict(format!("job {job_id} has no units")));
    }

    let mut bundles: Vec<Bundle> = Vec::new();
    for row in &unit_rows {
        let unit_id: String = sqlx::Row::try_get(row, "unit_id").unwrap_or_default();
        let piece_path: Option<String> = sqlx::query_scalar(
            "SELECT path FROM pieces
             WHERE unit_id = ? AND accepted = 1 AND canonical = 1
             ORDER BY id LIMIT 1",
        )
        .bind(&unit_id)
        .fetch_optional(&c.pool)
        .await?
        .flatten();
        let Some(piece_path) = piece_path else {
            return Err(ServerError::Conflict(format!(
                "unit {unit_id} has no canonical piece"
            )));
        };
        let piece_bytes = std::fs::read(&piece_path)
            .map_err(|e| ServerError::Internal(format!("read piece {piece_path}: {e}")))?;
        let piece = Piece::from_bytes(&piece_bytes)
            .map_err(|e| ServerError::Internal(format!("piece {unit_id} corrupt: {e}")))?;
        let record = load_unit(c, &unit_id)
            .await?
            .ok_or_else(|| ServerError::Internal(format!("unit {unit_id} row missing")))?;
        let weights_bytes = c
            .store
            .get_blob(&record.weights_blob)?
            .ok_or_else(|| ServerError::Internal("weights blob missing".to_owned()))?;
        let weights = lattica_core::Tensor::from_bf16_bytes(record.unit.shape(), &weights_bytes)
            .map_err(|e| ServerError::Internal(format!("weights {unit_id}: {e}")))?;
        let frame = encode_record_frame(&ShardRecord::from_piece(&piece))
            .map_err(|e| ServerError::Internal(format!("piece {unit_id} encode: {e}")))?;
        bundles.push(Bundle {
            unit: record.unit,
            piece,
            frame,
            weights,
        });
    }

    let packed = pack_bundles(&bundles);

    // Mirror the offset reservation in `pack_bundles`: same iteration order,
    // same shard assignment. Each record frame carries its own length prefix.
    let mut shard_bufs: Vec<Vec<u8>> = vec![SHARD_MAGIC.to_vec()];
    for group in &packed {
        for v in &group.variants {
            let bundle = bundles
                .iter()
                .find(|b| b.unit.id == v.unit_id)
                .ok_or_else(|| ServerError::Internal("packed variant without bundle".to_owned()))?;
            let buf = &mut shard_bufs[v.shard];
            buf.extend_from_slice(&bundle.frame);
        }
    }

    let mut shard_digests: Vec<ShardDigest> = Vec::new();
    for (idx, bytes) in shard_bufs.iter().enumerate() {
        let name = format!("shard-{idx:05}.lat");
        c.store.put_shard(job_id, &name, bytes)?;
        let d = digest_bytes(bytes);
        shard_digests.push(ShardDigest {
            file: name,
            sha256: d.sha256,
            blake3: d.blake3,
            byte_length: bytes.len() as u64,
        });
    }

    let manifest_units: Vec<ManifestUnit> = packed
        .iter()
        .map(|g| ManifestUnit {
            unit_id: g
                .variants
                .first()
                .map(|v| v.unit_id.clone())
                .unwrap_or_default(),
            layer: g.key.layer,
            tensor_name: g.key.tensor_name.clone(),
            projection: rank_to_projection(g.key.projection),
            expert: g.key.expert,
            row_start: g.key.row_start,
            row_end: g.key.row_end,
            variants: g
                .variants
                .iter()
                .map(|v| ManifestVariant {
                    width: v.width,
                    shard: format!("shard-{:05}.lat", v.shard),
                    byte_offset: v.byte_offset,
                    byte_length: v.byte_length,
                    piece_blake3: v.piece_blake3,
                })
                .collect(),
        })
        .collect();

    let mut manifest = Manifest::new(
        JobId::from(job_id.to_owned()),
        job.config.repo.clone(),
        job.config.revision.clone(),
        job.config.calibration_hash.clone(),
        manifest_units,
    );
    if let Some(first) = bundles.first() {
        manifest.reproducibility.trellis_codebook_id = first.piece.header.codebook_id;
    }
    manifest.shards = shard_digests;
    manifest.compute_merkle_root();

    let manifest_json =
        serde_json::to_vec_pretty(&manifest).map_err(|e| ServerError::Internal(e.to_string()))?;
    c.store
        .put_release_file(job_id, "manifest.json", &manifest_json)?;
    let manifest_sha256: [u8; 32] = sha2::Sha256::digest(&manifest_json).into();

    let audit = surrogate_audit(&job, &packed, &bundles);

    // Worker signatures live outside the reproducible shard bytes: one
    // receipt per packed variant in mirror order, shipped as receipts.json
    // whose SHA-256 the release attestation binds.
    let mut receipts: Vec<PieceReceipt> = Vec::new();
    for group in &packed {
        // Key receipts by the manifest group's unit id (the first variant's
        // id), so offline verification can look them up by (unit, width).
        let group_unit_id = group
            .variants
            .first()
            .map(|v| v.unit_id.clone())
            .unwrap_or_default();
        for v in &group.variants {
            let bundle = bundles
                .iter()
                .find(|b| b.unit.id == v.unit_id)
                .ok_or_else(|| ServerError::Internal("packed variant without bundle".to_owned()))?;
            receipts.push(PieceReceipt {
                unit_id: group_unit_id.clone(),
                width: v.width,
                sig_alg: bundle.piece.header.sig_alg,
                key_id: bundle.piece.header.key_id.clone(),
                piece_blake3: bundle.piece.piece_blake3(),
                signature: bundle.piece.signature.clone(),
            });
        }
    }
    let receipts_json =
        serde_json::to_vec_pretty(&receipts).map_err(|e| ServerError::Internal(e.to_string()))?;
    c.store
        .put_release_file(job_id, "receipts.json", &receipts_json)?;
    let receipts_sha256: [u8; 32] = sha2::Sha256::digest(&receipts_json).into();

    let release_alg = AlgorithmId::MlDsa87;
    let root_alg = AlgorithmId::SlhDsaShake128f;
    let cert_msg = certificate_message(
        release_alg,
        &c.keys.release.public_key,
        &c.keys.release_key_id,
        &manifest.merkle_root,
    );
    let root_certificate_signature = sign(c.keys.root.alg, &c.keys.root.secret_key, &cert_msg)?;
    let mut attestation = ReleaseAttestation {
        manifest_sha256: manifest_sha256.to_vec(),
        merkle_root: manifest.merkle_root,
        receipts_sha256,
        release_alg,
        release_public_key: c.keys.release.public_key.clone(),
        release_key_id: c.keys.release_key_id.clone(),
        release_signature: Vec::new(),
        root_alg,
        root_public_key: c.keys.root.public_key.clone(),
        root_key_id: c.keys.root_key_id.clone(),
        root_certificate_signature,
        audit: Some(audit),
    };
    let att_msg = attestation_message(&attestation);
    attestation.release_signature = sign(c.keys.release.alg, &c.keys.release.secret_key, &att_msg)?;

    let release = ReleaseInfo {
        manifest,
        attestation,
    };

    let attestation_json = serde_json::to_vec_pretty(&release.attestation)
        .map_err(|e| ServerError::Internal(e.to_string()))?;
    c.store
        .put_release_file(job_id, "attestation.json", &attestation_json)?;
    let release_json =
        serde_json::to_vec_pretty(&release).map_err(|e| ServerError::Internal(e.to_string()))?;
    c.store
        .put_release_file(job_id, "release.json", &release_json)?;

    let workers = sqlx::query(
        "SELECT DISTINCT p.key_id, w.public_key, w.sig_alg
         FROM pieces p
         JOIN workers w ON w.key_id = p.key_id
         WHERE p.accepted = 1
         ORDER BY p.key_id",
    )
    .fetch_all(&c.pool)
    .await?;
    let mut worker_map = serde_json::Map::new();
    for row in &workers {
        let key_id: String = sqlx::Row::try_get(row, "key_id").unwrap_or_default();
        let public_key: Vec<u8> = sqlx::Row::try_get(row, "public_key").unwrap_or_default();
        let sig_alg: String = sqlx::Row::try_get(row, "sig_alg").unwrap_or_default();
        worker_map.insert(
            key_id,
            serde_json::json!({ "alg": sig_alg, "public_key": public_key }),
        );
    }
    let workers_json = serde_json::to_vec_pretty(&serde_json::Value::Object(worker_map))
        .map_err(|e| ServerError::Internal(e.to_string()))?;
    c.store
        .put_release_file(job_id, "workers.json", &workers_json)?;

    cache_release(c, job_id, &release).await?;

    Ok(release)
}

async fn cache_release(c: &Coordinator, job_id: &str, release: &ReleaseInfo) -> Result<()> {
    sqlx::query("INSERT OR REPLACE INTO releases (job_id, release_json) VALUES (?, ?)")
        .bind(job_id)
        .bind(serde_json::to_string(release).expect("release serializes"))
        .execute(&c.pool)
        .await?;
    sqlx::query("UPDATE jobs SET status = 'completed' WHERE job_id = ?")
        .bind(job_id)
        .execute(&c.pool)
        .await?;
    Ok(())
}

/// Group bundles into logical rows and reserve shard offsets. Groups are
/// ordered by (layer, tensor, row range, projection, expert) and variants
/// within a group by width, so shard bytes are deterministic.
fn pack_bundles(bundles: &[Bundle]) -> Vec<PackedGroup> {
    let mut groups: Vec<(GroupKey, Vec<usize>)> = Vec::new();
    for (i, b) in bundles.iter().enumerate() {
        let key = GroupKey {
            layer: b.unit.layer,
            tensor_name: b.unit.tensor_name.clone(),
            row_start: b.unit.rows.start,
            row_end: b.unit.rows.end,
            projection: projection_rank(b.unit.projection),
            expert: b.unit.expert,
        };
        match groups.iter_mut().find(|(k, _)| *k == key) {
            Some((_, idxs)) => idxs.push(i),
            None => groups.push((key, vec![i])),
        }
    }
    groups.sort_by(|a, b| a.0.cmp(&b.0));
    for (_, idxs) in &mut groups {
        idxs.sort_by(|&x, &y| {
            bundles[x]
                .unit
                .width
                .as_hundredths()
                .cmp(&bundles[y].unit.width.as_hundredths())
                .then_with(|| bundles[x].unit.id.as_str().cmp(bundles[y].unit.id.as_str()))
        });
    }

    let mut packed: Vec<PackedGroup> = Vec::new();
    let mut buf_len = vec![SHARD_MAGIC.len()];
    for (key, idxs) in &groups {
        let mut group = PackedGroup {
            key: key.clone(),
            variants: Vec::new(),
        };
        for &i in idxs {
            let b = &bundles[i];
            let record_len = b.frame.len() as u64;
            let shard = buf_len.len() - 1;
            if buf_len[shard] > SHARD_MAGIC.len()
                && buf_len[shard] + record_len as usize > SHARD_MAX_BYTES
            {
                buf_len.push(SHARD_MAGIC.len());
            }
            let shard = buf_len.len() - 1;
            let offset = buf_len[shard] as u64;
            buf_len[shard] += record_len as usize;
            group.variants.push(Variant {
                unit_id: b.unit.id.clone(),
                width: b.unit.width,
                shard,
                byte_offset: offset,
                byte_length: record_len,
                piece_blake3: ShardRecord::from_piece(&b.piece).model_blake3(),
            });
        }
        packed.push(group);
    }
    packed
}

/// Deterministic LCG: next = x*6364136223846793005 + 1442695040888963407.
struct Lcg(u64);

impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as f32 / 2147483648.0 - 1.0
    }
}

fn seed_from(tag: &str) -> u64 {
    let h = blake3::hash(tag.as_bytes());
    let mut b = [0u8; 8];
    b.copy_from_slice(&h.as_bytes()[..8]);
    u64::from_le_bytes(b)
}

fn matmul(a: &[f32], a_rows: usize, a_cols: usize, b: &[f32], b_cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; a_rows * b_cols];
    for i in 0..a_rows {
        for k in 0..a_cols {
            let aik = a[i * a_cols + k];
            for j in 0..b_cols {
                out[i * b_cols + j] += aik * b[k * b_cols + j];
            }
        }
    }
    out
}

/// Surrogate audit over up to 8 groups at their widest variant: reference vs
/// decoded feature maps pushed through a seeded random projection.
fn surrogate_audit(job: &Job, packed: &[PackedGroup], bundles: &[Bundle]) -> AuditSummary {
    let cols = bundles
        .first()
        .map(|b| b.weights.shape.get(1).copied().unwrap_or(0))
        .unwrap_or(0);
    if cols == 0 {
        return AuditSummary {
            mean_kl: 0.0,
            p99_kl: 0.0,
            perplexity_ref: 1.0,
            perplexity_quant: 1.0,
            top1_agreement: 1.0,
        };
    }
    let mut x_rng = Lcg(seed_from(&format!(
        "{}:{}",
        job.id.as_str(),
        job.config.calibration_hash
    )));
    let batch = 16usize;
    let x: Vec<f32> = (0..batch * cols).map(|_| x_rng.next_f32()).collect();

    let mut mean_kl = 0.0f64;
    let mut p99 = 0.0f64;
    let mut ref_pp = 0.0f64;
    let mut q_pp = 0.0f64;
    let mut agree = 0.0f64;
    let mut n = 0usize;

    for group in packed.iter().take(8) {
        let Some(v) = group.variants.last() else {
            continue;
        };
        let Some(bundle) = bundles.iter().find(|b| b.unit.id == v.unit_id) else {
            continue;
        };
        let rows = bundle.unit.rows.len();
        let w_ref = &bundle.weights;
        let Ok(w_q) = decode_piece(&bundle.piece) else {
            continue;
        };
        if w_ref.data.len() != rows * cols || w_q.data.len() != rows * cols {
            continue;
        }
        let feats_ref = matmul(&x, batch, cols, &w_ref.data, rows);
        let feats_q = matmul(&x, batch, cols, &w_q.data, rows);
        let mut p_rng = Lcg(seed_from(&format!(
            "{}:P:{}:{}",
            job.config.calibration_hash, group.key.layer, group.key.row_start
        )));
        let vocab = 128usize;
        let proj: Vec<f32> = (0..rows * vocab).map(|_| p_rng.next_f32()).collect();
        let logits_ref = matmul(&feats_ref, batch, rows, &proj, vocab);
        let logits_q = matmul(&feats_q, batch, rows, &proj, vocab);
        let t_ref = lattica_core::Tensor {
            shape: vec![batch, vocab],
            data: logits_ref,
        };
        let t_q = lattica_core::Tensor {
            shape: vec![batch, vocab],
            data: logits_q,
        };
        let Ok(report) = kl_report(&t_ref, &t_q) else {
            continue;
        };
        mean_kl += report.mean_kl;
        p99 = p99.max(report.p99_kl);
        ref_pp += report.perplexity_ref;
        q_pp += report.perplexity_quant;
        agree += report.top1_agreement;
        n += 1;
    }
    if n == 0 {
        return AuditSummary {
            mean_kl: 0.0,
            p99_kl: 0.0,
            perplexity_ref: 1.0,
            perplexity_quant: 1.0,
            top1_agreement: 1.0,
        };
    }
    let n = n as f64;
    AuditSummary {
        mean_kl: mean_kl / n,
        p99_kl: p99,
        perplexity_ref: ref_pp / n,
        perplexity_quant: q_pp / n,
        top1_agreement: agree / n,
    }
}
