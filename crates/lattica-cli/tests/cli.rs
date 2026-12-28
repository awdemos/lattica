//! Integration tests: offline release verification (positive plus four
//! negative tamper cases), fixture job planning, and the end-to-end local
//! pipeline against the real coordinator and worker crates.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use lattica_cli::fixture::{SplitMix64, build_job_plan, parse_widths};
use lattica_cli::pipeline::{LocalPipelineOptions, run_local_pipeline};
use lattica_cli::verify::{SHARD_MAGIC, WorkerPubRecord, copy_release_dir, verify_release_dir};
use lattica_compute::BackendKind;
use lattica_core::{
    AlgorithmId, Bpw, JobId, Manifest, ManifestUnit, ManifestVariant, PieceReceipt, ProjectionKind,
    ShardDigest, Tensor, UnitId, codes_sha256_hex, encode_record_frame, sha256_hex,
};
use lattica_crypto::{KeyPair, generate_keypair, key_id, sign};
use lattica_proto::{ReleaseAttestation, ReleaseInfo, attestation_message, certificate_message};
use lattica_quant::{cholesky, hessian_accum, trellis_encode};

fn sha256_32(bytes: &[u8]) -> [u8; 32] {
    use sha2::Digest;
    sha2::Sha256::digest(bytes).into()
}

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "lattica-cli-test-{tag}-{nanos}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// A small signed release fixture: one 8x16 unit, one 2 bpw piece signed by
/// an ML-DSA-65 worker key, sealed by an ML-DSA-87 release key and certified
/// by an SLH-DSA-Shake128f root key.
struct ReleaseFixture {
    dir: PathBuf,
    root_public_key: Vec<u8>,
    release_secret_key: Vec<u8>,
}

impl ReleaseFixture {
    fn build(tag: &str) -> Self {
        let dir = temp_dir(tag);
        let worker: KeyPair = generate_keypair(AlgorithmId::MlDsa65).expect("worker keygen");
        let release: KeyPair = generate_keypair(AlgorithmId::MlDsa87).expect("release keygen");
        let root: KeyPair = generate_keypair(AlgorithmId::SlhDsaShake128f).expect("root keygen");

        // Weights and a ridged Hessian for an 8x16 slice.
        let mut rng = SplitMix64::new(11);
        let mut data = Vec::with_capacity(8 * 16);
        for _ in 0..8 * 16 {
            data.push(0.9 * f32::sin(data.len() as f32 * 0.4) + 0.1 * rng.next_f32());
        }
        let w = Tensor::new(vec![8, 16], data).expect("shape");
        let mut x = Tensor::zeros(vec![32, 16]);
        for s in 0..32 {
            for j in 0..16 {
                x.data[s * 16 + j] = rng.next_f32() + 0.2 * f32::sin(j as f32);
            }
        }
        let mut h = Tensor::zeros(vec![16, 16]);
        hessian_accum(&x, &mut h).expect("hessian");
        let chol = cholesky(&h, 0.5).expect("cholesky");

        let mut piece = trellis_encode(&w, &chol, Bpw::new(2.0).expect("bpw")).expect("encode");
        let unit_id = UnitId::from("unit-test-0001");
        piece.header.unit_id = unit_id.clone();
        piece.header.sig_alg = AlgorithmId::MlDsa65;
        piece.header.key_id = key_id(AlgorithmId::MlDsa65, &worker.public_key);
        piece.recompute_digests();
        piece.signature = sign(
            AlgorithmId::MlDsa65,
            &worker.secret_key,
            &piece.signing_bytes(),
        )
        .expect("piece sign");

        let frame =
            encode_record_frame(&lattica_core::ShardRecord::from_piece(&piece)).expect("frame");
        let mut shard = SHARD_MAGIC.to_vec();
        shard.extend_from_slice(&frame);
        let record_len = frame.len() as u64;

        let variant = ManifestVariant {
            width: Bpw::new(2.0).expect("bpw"),
            shard: "shard-00000.lat".to_owned(),
            byte_offset: SHARD_MAGIC.len() as u64,
            byte_length: record_len,
            piece_blake3: piece.piece_blake3(),
        };
        let mut manifest = Manifest::new(
            JobId::from("job-test-0001"),
            "lattica/synthetic-moe",
            "0000000000000000000000000000000000000001",
            sha256_hex(
                &chol
                    .data
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            ),
            vec![ManifestUnit {
                unit_id,
                layer: 0,
                tensor_name: "model.layers.0.mlp.gate_proj".to_owned(),
                projection: ProjectionKind::Gate,
                expert: None,
                row_start: 0,
                row_end: 8,
                variants: vec![variant],
            }],
        );
        manifest.shards.push(ShardDigest {
            file: "shard-00000.lat".to_owned(),
            sha256: sha256_32(&shard),
            blake3: *blake3::hash(&shard).as_bytes(),
            byte_length: shard.len() as u64,
        });
        manifest.compute_merkle_root();

        let receipts = vec![PieceReceipt {
            unit_id: piece.header.unit_id.clone(),
            width: piece.header.width,
            sig_alg: AlgorithmId::MlDsa65,
            key_id: piece.header.key_id.clone(),
            piece_blake3: piece.piece_blake3(),
            signature: piece.signature.clone(),
        }];
        let receipts_bytes = serde_json::to_vec_pretty(&receipts).expect("receipts json");
        let receipts_sha256 = sha256_32(&receipts_bytes);

        let manifest_bytes = serde_json::to_vec_pretty(&manifest).expect("manifest json");
        std::fs::create_dir_all(dir.join("shards")).expect("shards dir");
        std::fs::write(dir.join("manifest.json"), &manifest_bytes).expect("manifest");
        std::fs::write(dir.join("shards").join("shard-00000.lat"), &shard).expect("shard");
        std::fs::write(dir.join("receipts.json"), &receipts_bytes).expect("receipts.json");

        let mut att = ReleaseAttestation {
            manifest_sha256: sha256_32(&manifest_bytes).to_vec(),
            merkle_root: manifest.merkle_root,
            receipts_sha256,
            release_alg: AlgorithmId::MlDsa87,
            release_public_key: release.public_key.clone(),
            release_key_id: key_id(AlgorithmId::MlDsa87, &release.public_key),
            release_signature: Vec::new(),
            root_alg: AlgorithmId::SlhDsaShake128f,
            root_public_key: root.public_key.clone(),
            root_key_id: key_id(AlgorithmId::SlhDsaShake128f, &root.public_key),
            root_certificate_signature: sign(
                AlgorithmId::SlhDsaShake128f,
                &root.secret_key,
                &certificate_message(
                    AlgorithmId::MlDsa87,
                    &release.public_key,
                    &key_id(AlgorithmId::MlDsa87, &release.public_key),
                    &manifest.merkle_root,
                ),
            )
            .expect("root cert"),
            audit: None,
        };
        att.release_signature = sign(
            AlgorithmId::MlDsa87,
            &release.secret_key,
            &attestation_message(&att),
        )
        .expect("release sign");
        std::fs::write(
            dir.join("attestation.json"),
            serde_json::to_vec_pretty(&att).expect("att json"),
        )
        .expect("attestation");
        std::fs::write(
            dir.join("release.json"),
            serde_json::to_vec_pretty(&ReleaseInfo {
                manifest: manifest.clone(),
                attestation: att.clone(),
            })
            .expect("release json"),
        )
        .expect("release.json");

        let workers: serde_json::Map<String, serde_json::Value> = [(
            piece.header.key_id.clone(),
            serde_json::to_value(WorkerPubRecord {
                alg: AlgorithmId::MlDsa65,
                public_key: worker.public_key.clone(),
            })
            .expect("worker record"),
        )]
        .into_iter()
        .collect();
        std::fs::write(
            dir.join("workers.json"),
            serde_json::to_vec_pretty(&workers).expect("workers json"),
        )
        .expect("workers.json");

        assert_eq!(codes_sha256_hex(&piece.codes).len(), 64);

        Self {
            dir,
            root_public_key: root.public_key,
            release_secret_key: release.secret_key,
        }
    }

    fn fresh_copy(&self, tag: &str) -> PathBuf {
        let to = temp_dir(tag);
        copy_release_dir(&self.dir, &to).expect("copy release");
        to
    }
}

impl Drop for ReleaseFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn verify_release_dir_accepts_good_release() {
    let fixture = ReleaseFixture::build("good");
    let report = verify_release_dir(&fixture.dir, Some(&fixture.root_public_key))
        .expect("verification should pass");
    assert!(report.ok);
    assert_eq!(report.shards_checked, 1);
    assert_eq!(report.pieces_checked, 1);
    assert_eq!(report.job_id, "job-test-0001");
    assert!(!report.root_key_id.is_empty());
    assert!(!report.release_key_id.is_empty());

    // Also verifiable without a pin.
    let report = verify_release_dir(&fixture.dir, None).expect("unpinned verify");
    assert!(report.ok);
}

#[test]
fn verify_release_dir_rejects_tampered_shard() {
    let fixture = ReleaseFixture::build("tamper-shard");
    let dir = fixture.fresh_copy("tamper-shard-copy");
    let shard_path = dir.join("shards").join("shard-00000.lat");
    let mut bytes = std::fs::read(&shard_path).expect("read shard");
    let last = bytes.len() - 1;
    bytes[last] ^= 0x01;
    std::fs::write(&shard_path, bytes).expect("write shard");
    let err = verify_release_dir(&dir, Some(&fixture.root_public_key))
        .expect_err("tampered shard must fail");
    assert!(
        format!("{err:#}").contains("sha256 mismatch"),
        "unexpected error: {err:#}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn verify_release_dir_rejects_flipped_attestation_signature() {
    let fixture = ReleaseFixture::build("tamper-sig");
    let dir = fixture.fresh_copy("tamper-sig-copy");
    let path = dir.join("attestation.json");
    let mut att: ReleaseAttestation =
        serde_json::from_slice(&std::fs::read(&path).expect("read")).expect("parse");
    let first = att.release_signature.first_mut().expect("signature");
    *first ^= 0x01;
    std::fs::write(&path, serde_json::to_vec_pretty(&att).expect("serialize")).expect("write");
    let err = verify_release_dir(&dir, Some(&fixture.root_public_key))
        .expect_err("flipped signature must fail");
    assert!(
        format!("{err:#}").contains("release signature verification failed"),
        "unexpected error: {err:#}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn verify_release_dir_rejects_wrong_root_pin() {
    let fixture = ReleaseFixture::build("wrong-pin");
    let mut other = fixture.root_public_key.clone();
    other[0] ^= 0x01;
    let err = verify_release_dir(&fixture.dir, Some(&other)).expect_err("wrong pin must fail");
    assert!(
        format!("{err:#}").contains("root public key does not match"),
        "unexpected error: {err:#}"
    );
}

#[test]
fn verify_release_dir_rejects_wrong_worker_pubkey() {
    let fixture = ReleaseFixture::build("wrong-worker");
    let dir = fixture.fresh_copy("wrong-worker-copy");
    let replacement = generate_keypair(AlgorithmId::MlDsa65).expect("worker keygen");
    let workers: std::collections::BTreeMap<String, WorkerPubRecord> =
        serde_json::from_slice(&std::fs::read(dir.join("workers.json")).expect("read"))
            .expect("parse");
    let replaced: std::collections::BTreeMap<String, WorkerPubRecord> = workers
        .into_iter()
        .map(|(k, mut rec)| {
            rec.public_key = replacement.public_key.clone();
            (k, rec)
        })
        .collect();
    std::fs::write(
        dir.join("workers.json"),
        serde_json::to_vec_pretty(&replaced).expect("serialize"),
    )
    .expect("write");
    let err = verify_release_dir(&dir, Some(&fixture.root_public_key))
        .expect_err("wrong worker key must fail");
    assert!(
        format!("{err:#}").contains("workers.json key id does not match"),
        "unexpected error: {err:#}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn verify_release_dir_rejects_tampered_receipt_without_reseal() {
    let fixture = ReleaseFixture::build("tamper-receipt");
    let dir = fixture.fresh_copy("tamper-receipt-copy");
    let path = dir.join("receipts.json");
    let mut receipts: Vec<PieceReceipt> =
        serde_json::from_slice(&std::fs::read(&path).expect("read")).expect("parse");
    let sig = receipts[0].signature.first_mut().expect("signature");
    *sig ^= 0x01;
    // Write tampered receipts WITHOUT updating attestation.receipts_sha256.
    std::fs::write(
        &path,
        serde_json::to_vec_pretty(&receipts).expect("serialize"),
    )
    .expect("write receipts");
    let err = verify_release_dir(&dir, Some(&fixture.root_public_key))
        .expect_err("tampered receipt must fail");
    assert!(
        format!("{err:#}").contains("receipts_sha256"),
        "unexpected error: {err:#}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn verify_release_dir_rejects_bad_receipt_signature_even_resealed() {
    let fixture = ReleaseFixture::build("tamper-receipt-reseal");
    let dir = fixture.fresh_copy("tamper-receipt-reseal-copy");
    let path = dir.join("receipts.json");
    let mut receipts: Vec<PieceReceipt> =
        serde_json::from_slice(&std::fs::read(&path).expect("read")).expect("parse");
    let sig = receipts[0].signature.first_mut().expect("signature");
    *sig ^= 0x01;
    let receipts_bytes = serde_json::to_vec_pretty(&receipts).expect("serialize");
    std::fs::write(&path, &receipts_bytes).expect("write receipts");

    // Rebind the attestation: new receipts_sha256 and a fresh release
    // signature, as an attacker with a rogue release key would do.
    let att_path = dir.join("attestation.json");
    let mut att: ReleaseAttestation =
        serde_json::from_slice(&std::fs::read(&att_path).expect("read")).expect("parse");
    att.receipts_sha256 = sha256_32(&receipts_bytes);
    att.release_signature = sign(
        AlgorithmId::MlDsa87,
        &fixture.release_secret_key,
        &attestation_message(&att),
    )
    .expect("release sign");
    std::fs::write(
        &att_path,
        serde_json::to_vec_pretty(&att).expect("serialize"),
    )
    .expect("write attestation");

    let err = verify_release_dir(&dir, Some(&fixture.root_public_key))
        .expect_err("bad receipt signature must fail even when resealed");
    assert!(
        format!("{err:#}").contains("piece signature verification failed"),
        "unexpected error: {err:#}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn copy_release_dir_round_trips() {
    let fixture = ReleaseFixture::build("copy");
    let to = fixture.fresh_copy("copy-target");
    for name in [
        "manifest.json",
        "attestation.json",
        "release.json",
        "workers.json",
        "receipts.json",
    ] {
        assert!(to.join(name).is_file(), "{name} missing after copy");
    }
    assert!(to.join("shards").join("shard-00000.lat").is_file());
    // Re-copying over stale shard junk must still verify.
    std::fs::write(to.join("shards").join("stale.lat"), b"junk").expect("stale");
    copy_release_dir(&fixture.dir, &to).expect("recopy");
    assert!(!to.join("shards").join("stale.lat").exists());
    assert!(
        verify_release_dir(&to, None)
            .expect("verify after recopy")
            .ok
    );
    let _ = std::fs::remove_dir_all(&to);
}

#[test]
fn build_job_plan_fixture_structure() {
    let widths = parse_widths("2,4").expect("widths");
    let plan = build_job_plan("lattica/synthetic-moe", "rev", widths, 3).expect("plan");
    assert!(!plan.create_request.units.is_empty());
    assert_eq!(plan.create_request.job.redundancy_percent, 5);
    let gate_units = plan
        .create_request
        .units
        .iter()
        .filter(|u| u.unit.projection == ProjectionKind::Gate)
        .count();
    // 3 gate tensors x 2 row-halves x 2 requested widths.
    assert_eq!(gate_units, 12);
    assert!(!plan.weights_blobs.is_empty());
    assert!(!plan.chol_blobs.is_empty());
    for (hash, bytes) in plan.weights_blobs.iter().chain(plan.chol_blobs.iter()) {
        assert_eq!(lattica_core::sha256_hex(bytes), *hash);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn local_pipeline_end_to_end() {
    let _ = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::WARN)
        .with_test_writer()
        .try_init();
    let out = temp_dir("e2e-out");
    let report = run_local_pipeline(LocalPipelineOptions {
        out: out.clone(),
        backend: BackendKind::Cpu,
        widths: parse_widths("2,4").expect("widths"),
        workers: 2,
        poison_one: false,
        demo: false,
    })
    .await
    .expect("pipeline should complete");

    assert!(report.ok);
    assert_eq!(report.total_units, report.verified_units);
    assert!(report.total_units >= 1);
    assert!(report.verification.ok);
    assert!(out.join("manifest.json").is_file());
    assert!(out.join("attestation.json").is_file());
    assert!(out.join("root-public-key.hex").is_file());
    assert_eq!(report.workers.len(), 2);
    assert!(report.poison.is_none());

    let _ = std::fs::remove_dir_all(&out);
}
