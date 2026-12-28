//! Cross-run reproducibility: two independent full pipeline runs (fresh
//! worker keypairs each time) must produce byte-identical shard files, an
//! identical Merkle root, and identical manifest shard digests. Only the
//! signatures (which live in `receipts.json` and the attestation, not in the
//! model shards) may differ between runs.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use lattica_cli::fixture::parse_widths;
use lattica_cli::pipeline::{LocalPipelineOptions, run_local_pipeline};
use lattica_cli::verify::verify_release_dir;
use lattica_compute::BackendKind;

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "lattica-repro-test-{tag}-{nanos}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn read_json(dir: &std::path::Path, name: &str) -> serde_json::Value {
    let bytes = std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("read {name}: {e}"));
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("parse {name}: {e}"))
}

async fn run_once(tag: &str) -> PathBuf {
    let out = temp_dir(tag);
    let report = run_local_pipeline(LocalPipelineOptions {
        out: out.clone(),
        backend: BackendKind::Cpu,
        widths: parse_widths("2").expect("widths"),
        workers: 2,
        poison_one: false,
        demo: false,
    })
    .await
    .expect("pipeline should complete");
    assert!(report.ok, "pipeline run {tag} reported failure");
    assert!(report.verification.ok, "verification failed for run {tag}");
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_pipeline_runs_produce_identical_shards() {
    let _ = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::WARN)
        .with_test_writer()
        .try_init();

    let out_a = run_once("a").await;
    let out_b = run_once("b").await;

    let manifest_a = read_json(&out_a, "manifest.json");
    let manifest_b = read_json(&out_b, "manifest.json");
    let att_a = read_json(&out_a, "attestation.json");
    let att_b = read_json(&out_b, "attestation.json");

    // Both releases verify offline with their own root pin.
    let root_a: Vec<u8> = hex::decode(
        std::fs::read_to_string(out_a.join("root-public-key.hex")).expect("root hex a"),
    )
    .expect("hex a");
    let root_b: Vec<u8> = hex::decode(
        std::fs::read_to_string(out_b.join("root-public-key.hex")).expect("root hex b"),
    )
    .expect("hex b");
    let rep_a = verify_release_dir(&out_a, Some(&root_a)).expect("verify a");
    let rep_b = verify_release_dir(&out_b, Some(&root_b)).expect("verify b");
    assert!(rep_a.ok && rep_b.ok);

    // The Merkle root over shard digests must be identical across runs.
    assert_eq!(
        att_a["merkle_root"], att_b["merkle_root"],
        "attestation merkle roots differ between runs"
    );

    // Manifest shard tables must be identical (same files, offsets, digests).
    assert_eq!(
        manifest_a["shards"], manifest_b["shards"],
        "manifest shard tables differ between runs"
    );

    // Shard files must be byte-identical even though worker signing keys
    // (and therefore signatures) differ between runs.
    let shards_a = manifest_a["shards"].as_array().expect("shards array");
    assert!(!shards_a.is_empty());
    for shard in shards_a {
        let file = shard["file"].as_str().expect("shard file");
        let bytes_a = std::fs::read(out_a.join("shards").join(file))
            .unwrap_or_else(|e| panic!("read {file} from run a: {e}"));
        let bytes_b = std::fs::read(out_b.join("shards").join(file))
            .unwrap_or_else(|e| panic!("read {file} from run b: {e}"));
        assert_eq!(
            bytes_a, bytes_b,
            "shard {file} differs byte-for-byte between runs"
        );
    }

    let _ = std::fs::remove_dir_all(&out_a);
    let _ = std::fs::remove_dir_all(&out_b);
}
