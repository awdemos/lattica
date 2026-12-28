//! End-to-end benchmark against an in-process coordinator and real workers.
//!
//! Run with:
//!   cargo run --release --example bench -- --size 256 --projections 4 --workers 4

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use lattica_compute::{Backend, BackendKind, CpuBackend};
use lattica_core::{Bpw, JobStatus, ProjectionKind, Tensor, Unit, sha256_hex};
use lattica_proto::{CreateJobRequest, CreateUnitSpec, JobConfigFields};
use lattica_quant::{cholesky, hessian_accum};
use lattica_server::{Coordinator, ServerConfig};
use lattica_worker::{WorkerConfig, run_until_shutdown};
use serde_json::json;
use tokio::sync::oneshot;

fn parse_arg<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> T {
    args.windows(2)
        .find(|w| w[0] == flag)
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(default)
}

fn matrix(rows: usize, cols: usize, seed: u64) -> Tensor {
    let mut s = seed | 1;
    let mut data = Vec::with_capacity(rows * cols);
    for i in 0..rows {
        for j in 0..cols {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let noise = ((s >> 33) as f64 / u32::MAX as f64) - 0.5;
            let base = ((i as f64 * 0.031 + j as f64 * 0.017).sin()) * 0.6;
            data.push((base + noise * 0.35) as f32);
        }
    }
    Tensor::new(vec![rows, cols], data).expect("matrix shape")
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let size: usize = parse_arg(&args, "--size", 256);
    let projections: usize = parse_arg(&args, "--projections", 4);
    let worker_count: usize = parse_arg(&args, "--workers", 4).max(2);
    let unit_concurrency: usize = parse_arg(&args, "--unit-concurrency", 0);
    let widths: Vec<Bpw> = parse_arg::<String>(&args, "--widths", "1.5,2,3,4".to_owned())
        .split(',')
        .map(|s| s.trim().parse::<Bpw>())
        .collect::<Result<Vec<_>, _>>()
        .context("parsing widths")?;

    let work = std::env::temp_dir().join(format!(
        "lattica-bench-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    std::fs::create_dir_all(&work)?;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let port = listener.local_addr()?.port();
    let base = format!("http://127.0.0.1:{port}");
    let store_dir = work.join("store");
    let config = ServerConfig {
        bind_addr: listener.local_addr()?,
        database_url: format!("sqlite:{}", store_dir.join("db.sqlite").display()),
        store_dir: store_dir.clone(),
        public_base_url: Some(base.clone()),
        ..Default::default()
    };
    let coord = Coordinator::new(config).await?;
    let root_pk = coord.release_root_public_key().to_vec();
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let server_task = tokio::spawn(coord.serve_with_shutdown(listener, async move {
        let _ = stop_rx.await;
    }));

    let client = lattica_cli::authenticated_client(&base).await?;
    let mut specs = Vec::new();
    let mut blobs: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut ref_piece_blake3: BTreeMap<(usize, usize, usize, u16), [u8; 32]> = BTreeMap::new();
    let backend = CpuBackend::new();
    let cal_hash = sha256_hex(b"bench-calibration-v1");

    let kinds = [
        (ProjectionKind::Gate, "model.layers.0.mlp.gate_proj"),
        (ProjectionKind::Up, "model.layers.0.mlp.up_proj"),
        (ProjectionKind::Down, "model.layers.0.mlp.down_proj"),
        (ProjectionKind::Dense, "model.layers.1.self_attn.q_proj"),
    ];

    let mut total_encoded_weights = 0u64;
    for layer in 0..projections {
        let (kind, base_name) = kinds[layer % kinds.len()];
        let tensor_name = format!("{base_name}_{layer}");
        let w_full = matrix(size, size, 1000 + layer as u64 * 77);
        let mut x = Tensor::zeros(vec![64, size]);
        for (i, row) in x.data.chunks_mut(size).enumerate() {
            let src = matrix(1, size, 5000 + layer as u64 * 31 + i as u64);
            row.copy_from_slice(&src.data);
        }
        let mut h = Tensor::zeros(vec![size, size]);
        hessian_accum(&x, &mut h)?;
        let chol = cholesky(&h, 0.5)?;
        let mut chol_bytes = Vec::with_capacity(chol.data.len() * 4);
        for v in &chol.data {
            chol_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let chol_key = sha256_hex(&chol_bytes);
        blobs.insert(chol_key.clone(), chol_bytes.clone());

        let units = Unit::plan_layer(
            layer,
            &tensor_name,
            size,
            size,
            kind,
            None,
            &widths,
            &cal_hash,
            99 + layer as u64,
        )?;
        for unit in units {
            let slice = lattica_compute::extract_rows(&w_full, unit.rows)?;
            let wb = slice.to_bf16_bytes();
            let wb_len = wb.len() as u64;
            let wk = sha256_hex(&wb);
            let bf16_slice = Tensor::from_bf16_bytes(unit.shape(), &wb)?;
            blobs.insert(wk.clone(), wb);
            let ref_piece = backend.encode_unit(&unit, &bf16_slice, &chol)?;
            ref_piece_blake3.insert(
                (
                    unit.rows.start,
                    unit.rows.end,
                    layer,
                    unit.width.as_hundredths(),
                ),
                ref_piece.piece_blake3(),
            );
            total_encoded_weights += (unit.rows.len() * unit.cols) as u64;
            specs.push(CreateUnitSpec {
                unit,
                weights_blob: wk,
                hessian_blob: chol_key.clone(),
                weights_bytes: wb_len,
                hessian_bytes: (chol.data.len() * 4) as u64,
                input_dim: size,
                baseline_proxy_error: None,
                known_codes_sha256: None,
            });
        }
    }

    for (hash, bytes) in &blobs {
        client.upload_blob(hash, bytes.clone()).await?;
    }

    let unit_count = specs.len();
    let create_start = Instant::now();
    let created = client
        .create_job(&CreateJobRequest {
            job: JobConfigFields {
                repo: "lattica/bench".to_owned(),
                revision: "00000000000000000000000000000000000000ff".to_owned(),
                calibration_hash: cal_hash,
                widths: widths.clone(),
                redundancy_percent: 0,
                canary_percent: 0,
            },
            units: specs,
        })
        .await?;
    let create_ms = create_start.elapsed().as_millis();

    let keys_dir = work.join("keys");
    std::fs::create_dir_all(&keys_dir)?;
    let mut stops = Vec::new();
    let mut handles = Vec::new();
    for i in 0..worker_count {
        let cfg = WorkerConfig {
            coordinator_url: base.clone(),
            key_file: keys_dir.join(format!("w{i}.json")),
            label: format!("bench-{i}"),
            backend: BackendKind::Cpu,
            max_batch_units: 4,
            unit_concurrency,
            lease_poll_interval: Duration::from_millis(20),
            heartbeat_interval: Duration::from_millis(200),
            allow_insecure_loopback: true,
            ..Default::default()
        };
        let (tx, rx) = oneshot::channel::<()>();
        stops.push(tx);
        handles.push(tokio::spawn(async move {
            run_until_shutdown(cfg, async move {
                let _ = rx.await;
            })
            .await
        }));
    }

    let job_start = Instant::now();
    let deadline = job_start + Duration::from_secs(300);
    let progress = loop {
        let p = client.job_progress(&created.job.id).await?;
        if p.total_units > 0 && p.verified_units >= p.total_units {
            break p;
        }
        if Instant::now() > deadline {
            bail!(
                "benchmark job timed out: {}/{}",
                p.verified_units,
                p.total_units
            );
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    };
    let worker_wall_ms = job_start.elapsed().as_millis();

    for tx in stops {
        let _ = tx.send(());
    }
    let mut pieces_uploaded = 0u64;
    for h in handles {
        let summary = h.await??;
        pieces_uploaded += summary.pieces_uploaded;
    }

    let pub_start = Instant::now();
    let release = client.publish_release(&created.job.id).await?;
    let publish_ms = pub_start.elapsed().as_millis();

    let release_dir = work.join("release");
    let src_release = store_dir
        .join("objects")
        .join("releases")
        .join(created.job.id.to_string());
    lattica_cli::copy_release_dir(&src_release, &release_dir)?;
    let verify_start = Instant::now();
    let report = lattica_cli::verify_release_dir(&release_dir, Some(&root_pk))?;
    if !report.ok {
        bail!("offline release verification reported ok=false");
    }
    let verify_ms = verify_start.elapsed().as_millis();

    let mut mismatched_variants = 0usize;
    let mut total_variants = 0usize;
    for munit in &release.manifest.units {
        for variant in &munit.variants {
            total_variants += 1;
            let key = (
                munit.row_start,
                munit.row_end,
                munit.layer,
                variant.width.as_hundredths(),
            );
            if ref_piece_blake3.get(&key) != Some(&variant.piece_blake3) {
                mismatched_variants += 1;
            }
        }
    }
    if mismatched_variants != 0 {
        bail!("{mismatched_variants}/{total_variants} canonical pieces differ from CPU reference");
    }

    let secs = (worker_wall_ms as f64 / 1000.0).max(1e-6);
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "size": size,
            "workers": worker_count,
            "unit_concurrency": unit_concurrency,
            "widths": widths.iter().map(|w| w.as_f32()).collect::<Vec<_>>(),
            "units": unit_count,
            "verified_units": progress.verified_units,
            "pieces_uploaded": pieces_uploaded,
            "total_encoded_weights": total_encoded_weights,
            "create_ms": create_ms,
            "worker_wall_ms": worker_wall_ms,
            "publish_ms": publish_ms,
            "verify_ms": verify_ms,
            "variants_checked": total_variants,
            "variants_mismatched": mismatched_variants,
            "merkle_root_hex": hex::encode(release.manifest.merkle_root),
            "shard_blake3_hex": release.manifest.shards.iter().map(|sh| hex::encode(sh.blake3)).collect::<Vec<_>>(),
            "units_per_sec": (progress.verified_units as f64) / secs,
            "encoded_weights_per_sec": (total_encoded_weights as f64) / secs,
            "job_status_completed": release.manifest.job_id == created.job.id && progress.status != JobStatus::Failed,
        }))?
    );

    let _ = stop_tx.send(());
    let _ = server_task.await;
    let _ = std::fs::remove_dir_all(&work);
    Ok(())
}
