//! `lattica` command line interface. Thin clap wrapper over the library
//! modules: fixture planning, local pipelines, and release verification.

use std::path::PathBuf;

use anyhow::{Context, bail};
use clap::{Parser, Subcommand};
use lattica_compute::BackendKind;
use lattica_core::{Bpw, Manifest};
use lattica_server::{Coordinator, ServerConfig};
use lattica_worker::{WorkerConfig, run_until_shutdown};
use serde_json::json;

use lattica_cli::fixture::{
    build_job_plan, build_job_plan_from_tensor_dir, calibrate_for_dim, parse_widths,
};
use lattica_cli::pipeline::{LocalPipelineOptions, run_local_pipeline};
use lattica_cli::remote::submit_plan;
use lattica_cli::verify::{copy_release_dir, verify_release_dir};

const DEFAULT_REVISION: &str = "0000000000000000000000000000000000000001";

#[derive(Parser)]
#[command(
    name = "lattica",
    about = "Post-quantum distributed model quantization"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run the coordinator server.
    Serve {
        #[arg(long, default_value = "127.0.0.1:8484")]
        bind: String,
        #[arg(long, default_value = "lattica.db")]
        database_url: String,
        #[arg(long, default_value = "lattica-store")]
        store_dir: PathBuf,
        #[arg(long)]
        public_url: Option<String>,
    },
    /// Run a quantization worker against a coordinator.
    Worker {
        #[arg(long)]
        coordinator: String,
        #[arg(long)]
        key_file: PathBuf,
        #[arg(long, default_value = "worker")]
        label: String,
        #[arg(long, default_value = "auto")]
        backend: String,
        #[arg(long, default_value_t = 4)]
        max_batch: u32,
        #[arg(long, default_value_t = 0)]
        unit_concurrency: usize,
        #[arg(long, default_value_t = false)]
        allow_insecure_loopback: bool,
        #[arg(long, default_value_t = false)]
        allow_non_hybrid_tls: bool,
        #[arg(long)]
        max_leases: Option<usize>,
        #[arg(long)]
        max_empty_polls: Option<usize>,
    },
    /// Write a deterministic job plan (plus blobs and calibration metadata).
    Plan {
        #[arg(long, default_value = "out")]
        out: PathBuf,
        #[arg(long, default_value = "lattica/synthetic-moe")]
        repo: String,
        #[arg(long, default_value = DEFAULT_REVISION)]
        revision: String,
        #[arg(long, default_value = "1.5,2,4")]
        widths: String,
        #[arg(long)]
        tensor_dir: Option<PathBuf>,
    },
    /// Submit a directory created by `lattica plan` to a running coordinator.
    Submit {
        #[arg(long)]
        plan: PathBuf,
        #[arg(long)]
        coordinator: String,
        #[arg(long, default_value_t = false)]
        wait: bool,
        #[arg(long, default_value_t = 600)]
        timeout_secs: u64,
    },
    /// Run a calibration Cholesky factor
    /// Write a deterministic calibration Cholesky factor plus sidecar JSON.
    Calibrate {
        #[arg(long, default_value = "calib.chol")]
        out: PathBuf,
        #[arg(long, default_value_t = 64)]
        dim: usize,
        #[arg(long, default_value_t = 256)]
        samples: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
    },
    /// Run the full local quantization pipeline end to end.
    Quantize {
        #[arg(long, default_value = "release")]
        out: PathBuf,
        #[arg(long, default_value = "auto")]
        backend: String,
        #[arg(long, default_value = "1.5,2,4")]
        widths: String,
        #[arg(long, default_value_t = 2)]
        workers: usize,
    },
    /// Verify a release directory offline and select shards within a budget.
    Verify {
        #[arg(long)]
        release: PathBuf,
        #[arg(long)]
        root_public_key: Option<String>,
        #[arg(long, default_value_t = 4.0)]
        budget: f32,
        /// Include every width variant instead of the budget-selected subset.
        #[arg(long, default_value_t = false)]
        full: bool,
    },
    /// Publish (fetch) a signed release, or export one from a local run.
    Publish {
        #[arg(long)]
        coordinator: Option<String>,
        #[arg(long)]
        job_id: Option<String>,
        #[arg(long, conflicts_with_all = ["coordinator", "job_id"])]
        from: Option<PathBuf>,
        #[arg(long, default_value = "release")]
        out: PathBuf,
        #[arg(long)]
        root_public_key: Option<String>,
    },
    /// Full local demo with workers, including a poisoned node.
    Demo {
        #[arg(long, default_value = "demo-release")]
        out: PathBuf,
        #[arg(long, default_value_t = 3)]
        workers: usize,
        /// Include a worker that injects poisoned pieces.
        #[arg(long, default_value_t = false)]
        poison_one: bool,
    },
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Command::Serve {
            bind,
            database_url,
            store_dir,
            public_url,
        } => serve(bind, database_url, store_dir, public_url).await,
        Command::Worker {
            coordinator,
            key_file,
            label,
            backend,
            max_batch,
            unit_concurrency,
            allow_insecure_loopback,
            allow_non_hybrid_tls,
            max_leases,
            max_empty_polls,
        } => {
            worker(
                coordinator,
                key_file,
                label,
                backend,
                max_batch,
                unit_concurrency,
                allow_insecure_loopback,
                allow_non_hybrid_tls,
                max_leases,
                max_empty_polls,
            )
            .await
        }
        Command::Plan {
            out,
            repo,
            revision,
            widths,
            tensor_dir,
        } => plan(out, repo, revision, widths, tensor_dir),
        Command::Submit {
            plan,
            coordinator,
            wait,
            timeout_secs,
        } => {
            let report = submit_plan(&plan, &coordinator, wait, timeout_secs).await?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Command::Calibrate {
            out,
            dim,
            samples,
            seed,
        } => calibrate(out, dim, samples, seed),
        Command::Quantize {
            out,
            backend,
            widths,
            workers,
        } => {
            let report = run_local_pipeline(LocalPipelineOptions {
                out,
                backend: backend.parse().context("invalid backend")?,
                widths: parse_widths(&widths)?,
                workers,
                poison_one: false,
                demo: false,
            })
            .await?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Command::Verify {
            release,
            root_public_key,
            budget,
            full,
        } => verify(release, root_public_key, budget, full),
        Command::Publish {
            coordinator,
            job_id,
            from,
            out,
            root_public_key,
        } => publish(coordinator, job_id, from, out, root_public_key).await,
        Command::Demo {
            out,
            workers,
            poison_one,
        } => {
            let report = run_local_pipeline(LocalPipelineOptions {
                out: out.clone(),
                backend: BackendKind::Auto,
                widths: parse_widths("1.5,2,4")?,
                workers,
                poison_one,
                demo: true,
            })
            .await?;
            std::fs::create_dir_all(&out).context("creating output dir")?;
            std::fs::write(
                out.join("demo-report.json"),
                serde_json::to_string_pretty(&report)?,
            )
            .context("writing demo-report.json")?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
    }
}

async fn serve(
    bind: String,
    database_url: String,
    store_dir: PathBuf,
    public_url: Option<String>,
) -> anyhow::Result<()> {
    let addr = bind
        .parse()
        .with_context(|| format!("invalid bind address {bind:?}"))?;
    let config = ServerConfig {
        bind_addr: addr,
        database_url,
        store_dir,
        public_base_url: public_url,
        ..Default::default()
    };
    let coordinator = Coordinator::new(config)
        .await
        .context("starting coordinator")?;
    eprintln!(
        "release root public key: {}",
        hex::encode(coordinator.release_root_public_key())
    );
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .context("binding listen socket")?;
    eprintln!("lattica coordinator listening on {bind}");
    coordinator
        .serve_with_shutdown(listener, async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
        .context("coordinator serve loop")?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn worker(
    coordinator: String,
    key_file: PathBuf,
    label: String,
    backend: String,
    max_batch: u32,
    unit_concurrency: usize,
    allow_insecure_loopback: bool,
    allow_non_hybrid_tls: bool,
    max_leases: Option<usize>,
    max_empty_polls: Option<usize>,
) -> anyhow::Result<()> {
    let config = WorkerConfig {
        coordinator_url: coordinator,
        key_file,
        label,
        backend: backend.parse().context("invalid backend")?,
        max_batch_units: max_batch,
        unit_concurrency,
        allow_insecure_loopback,
        allow_non_hybrid_tls,
        max_leases,
        max_empty_polls,
        ..Default::default()
    };
    let summary = run_until_shutdown(config, async {
        let _ = tokio::signal::ctrl_c().await;
    })
    .await
    .context("worker run")?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

fn plan(
    out: PathBuf,
    repo: String,
    revision: String,
    widths: String,
    tensor_dir: Option<PathBuf>,
) -> anyhow::Result<()> {
    if revision.trim().is_empty() {
        bail!("--revision must not be empty");
    }
    let widths = parse_widths(&widths)?;
    let planned = match tensor_dir {
        Some(dir) => build_job_plan_from_tensor_dir(&repo, &revision, widths.clone(), 7, &dir)?,
        None => build_job_plan(&repo, &revision, widths.clone(), 7)?,
    };

    std::fs::create_dir_all(out.join("blobs")).context("creating out/blobs")?;
    std::fs::write(
        out.join("plan.json"),
        serde_json::to_string_pretty(&planned.create_request)?,
    )
    .context("writing plan.json")?;
    let mut blobs = 0usize;
    for (hash, bytes) in planned
        .weights_blobs
        .iter()
        .chain(planned.chol_blobs.iter())
    {
        std::fs::write(out.join("blobs").join(hash), bytes)
            .with_context(|| format!("writing blob {hash}"))?;
        blobs += 1;
    }
    let calibration = json!({
        "repo": repo,
        "revision": revision,
        "calibration_hash": planned.create_request.job.calibration_hash,
    });
    std::fs::write(
        out.join("calibration.json"),
        serde_json::to_string_pretty(&calibration)?,
    )
    .context("writing calibration.json")?;

    let summary = json!({
        "out": out.display().to_string(),
        "units": planned.create_request.units.len(),
        "blobs": blobs,
        "calibration_hash": planned.create_request.job.calibration_hash,
        "widths": widths,
    });
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

fn calibrate(out: PathBuf, dim: usize, samples: usize, seed: u64) -> anyhow::Result<()> {
    let ridge = 0.5f32;
    let calib = calibrate_for_dim(dim, samples, seed, ridge)?;
    let mut bytes = Vec::with_capacity(calib.cholesky.data.len() * 4);
    for &v in &calib.cholesky.data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    std::fs::write(&out, &bytes).context("writing cholesky factor")?;
    let sidecar = json!({
        "dim": dim,
        "samples": samples,
        "seed": seed,
        "ridge": ridge,
        "calibration_hash": calib.calibration_hash,
        "cholesky_blake3": blake3::hash(&bytes).to_hex().to_string(),
    });
    std::fs::write(
        out.with_extension("json"),
        serde_json::to_string_pretty(&sidecar)?,
    )
    .context("writing sidecar json")?;
    println!("{}", serde_json::to_string_pretty(&sidecar)?);
    Ok(())
}

fn verify(
    release: PathBuf,
    root_public_key: Option<String>,
    budget: f32,
    full: bool,
) -> anyhow::Result<()> {
    let pin = resolve_root_pin(&release, root_public_key)?;
    let report = verify_release_dir(&release, pin.as_deref())
        .with_context(|| format!("verifying release {}", release.display()))?;

    let manifest_bytes =
        std::fs::read(release.join("manifest.json")).context("reading manifest.json")?;
    let manifest: Manifest =
        serde_json::from_slice(&manifest_bytes).context("parsing manifest.json")?;
    let budget_bpw = if full {
        Bpw::new(32.0)?
    } else {
        Bpw::new(budget)?
    };
    let selected = manifest
        .select(budget_bpw)
        .with_context(|| format!("selecting variants within budget {budget_bpw}"))?;

    let summary = json!({
        "verification": report,
        "selection": {
            "budget_bpw": budget_bpw.to_string(),
            "units": selected.units.len(),
            "shard_bytes": selected.shard_bytes,
            "over_budget_units": selected.over_budget_units.len(),
        },
    });
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

fn resolve_root_pin(
    release: &std::path::Path,
    root_public_key: Option<String>,
) -> anyhow::Result<Option<Vec<u8>>> {
    if let Some(hex) = root_public_key {
        let bytes = hex::decode(hex.trim()).context("decoding --root-public-key hex")?;
        return Ok(Some(bytes));
    }
    let path = release.join("root-public-key.hex");
    if path.is_file() {
        let text = std::fs::read_to_string(&path).context("reading root-public-key.hex")?;
        let bytes = hex::decode(text.trim()).context("decoding root-public-key.hex")?;
        return Ok(Some(bytes));
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
async fn publish(
    coordinator: Option<String>,
    job_id: Option<String>,
    from: Option<PathBuf>,
    out: PathBuf,
    root_public_key: Option<String>,
) -> anyhow::Result<()> {
    let pin = root_public_key
        .as_ref()
        .map(|hex| hex::decode(hex.trim()).context("decoding --root-public-key hex"))
        .transpose()?;

    if let Some(from) = from {
        copy_release_dir(&from, &out).context("copying release directory")?;
        let report = verify_release_dir(&out, pin.as_deref())?;
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "root_pinned": pin.is_some(),
                "verification": report,
            }))?
        );
        return Ok(());
    }

    let coordinator = coordinator.context("--coordinator is required unless --from is set")?;
    let job_id = job_id.context("--job-id is required unless --from is set")?;
    let client = lattica_cli::authenticated_client(&coordinator)
        .await
        .context("building authenticated coordinator client")?;

    std::fs::create_dir_all(out.join("shards")).context("creating out/shards")?;

    let release = client
        .publish_release(&lattica_core::JobId::from(job_id.as_str()))
        .await
        .context("publishing release")?;
    let manifest_bytes = client
        .download_blob(&format!("/api/jobs/{job_id}/manifest.json"))
        .await
        .context("downloading published manifest.json")?;
    std::fs::write(out.join("manifest.json"), &manifest_bytes).context("writing manifest.json")?;
    let receipts_bytes = client
        .download_blob(&format!("/api/jobs/{job_id}/receipts.json"))
        .await
        .context("downloading signed piece receipts")?;
    std::fs::write(out.join("receipts.json"), receipts_bytes).context("writing receipts.json")?;
    std::fs::write(
        out.join("attestation.json"),
        serde_json::to_string_pretty(&release.attestation)?,
    )
    .context("writing attestation.json")?;
    std::fs::write(
        out.join("release.json"),
        serde_json::to_string_pretty(&release)?,
    )
    .context("writing release.json")?;

    let workers_bytes = client
        .download_blob(&format!("/api/jobs/{job_id}/workers"))
        .await
        .context("downloading published workers.json")?;
    std::fs::write(out.join("workers.json"), workers_bytes).context("writing workers.json")?;

    // Shards come from the release manifest.
    let manifest: Manifest =
        serde_json::from_slice(&manifest_bytes).context("parsing manifest.json")?;
    for shard in &manifest.shards {
        let path = format!("/api/jobs/{job_id}/shards/{}", shard.file);
        let bytes = client
            .download_blob(&path)
            .await
            .with_context(|| format!("downloading shard {}", shard.file))?;
        std::fs::write(out.join("shards").join(&shard.file), bytes)
            .with_context(|| format!("writing shard {}", shard.file))?;
    }

    let mut pin = pin;
    if pin.is_none()
        && let Ok(key_bytes) = client.download_blob("/api/server-key").await
        && let Ok(key_doc) = serde_json::from_slice::<serde_json::Value>(&key_bytes)
        && let Some(root_hex) = key_doc
            .get("root")
            .and_then(|r| r.get("public_key"))
            .and_then(|p| p.as_str())
        && let Ok(root_pk) = hex::decode(root_hex)
    {
        std::fs::write(out.join("root-public-key.hex"), format!("{root_hex}\n"))
            .context("writing root-public-key.hex")?;
        pin = Some(root_pk);
    }
    let report = verify_release_dir(&out, pin.as_deref())?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "job_id": job_id,
            "root_pinned": pin.is_some(),
            "verification": report,
        }))?
    );
    Ok(())
}
