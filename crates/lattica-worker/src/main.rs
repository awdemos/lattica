//! `lattica-worker` binary: run the worker against a coordinator until
//! Ctrl-C or a configured stop condition.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use lattica_compute::BackendKind;
use lattica_core::Bpw;
use lattica_worker::{WorkerConfig, WorkerError, WorkerRunSummary, run_until_shutdown};

#[derive(Parser)]
#[command(
    name = "lattica-worker",
    version,
    about = "Lattica distributed quantization worker"
)]
struct Args {
    /// Coordinator base URL.
    #[arg(long, default_value = "http://127.0.0.1:8080")]
    coordinator: String,

    /// ML-DSA-65 worker identity key file.
    #[arg(long, default_value = "./lattica-worker-key.json")]
    key_file: PathBuf,

    /// Worker label advertised at registration.
    #[arg(long, default_value = "worker")]
    label: String,

    /// Compute backend: auto, cpu, cuda, metal, wgpu.
    #[arg(long, default_value = "auto")]
    backend: BackendKind,

    /// Maximum units per lease.
    #[arg(long, default_value_t = 4)]
    max_batch: u32,

    /// Upper bound on piece bits-per-weight (e.g. 4.0).
    #[arg(long)]
    max_bpw: Option<f32>,

    /// Allow plain HTTP coordinator URLs on loopback hosts.
    #[arg(long)]
    allow_insecure_loopback: bool,

    /// Debug-only: allow non-hybrid TLS key exchange.
    #[arg(long)]
    allow_non_hybrid_tls: bool,

    /// Stop after this many completed leases.
    #[arg(long)]
    max_leases: Option<usize>,

    /// Stop after this many consecutive empty lease polls.
    #[arg(long)]
    max_empty_polls: Option<usize>,

    /// Concurrent units per lease (0 = auto, 1 = sequential).
    #[arg(long, default_value_t = 0)]
    unit_concurrency: usize,
}

fn main() -> ExitCode {
    let args = Args::parse();
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,lattica_worker=debug".into()),
        )
        .init();

    let config = match build_config(args) {
        Ok(config) => config,
        Err(err) => {
            eprintln!("lattica-worker: invalid arguments: {err}");
            return ExitCode::FAILURE;
        }
    };

    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(err) => {
            eprintln!("lattica-worker: tokio runtime: {err}");
            return ExitCode::FAILURE;
        }
    };
    match runtime.block_on(run(config)) {
        Ok(summary) => {
            match serde_json::to_string_pretty(&summary) {
                Ok(json) => println!("{json}"),
                Err(err) => {
                    eprintln!("lattica-worker: summary serialization: {err}");
                    return ExitCode::FAILURE;
                }
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("lattica-worker: {err}");
            ExitCode::FAILURE
        }
    }
}

async fn run(config: WorkerConfig) -> Result<WorkerRunSummary, WorkerError> {
    run_until_shutdown(config, async {
        let _ = tokio::signal::ctrl_c().await;
    })
    .await
}

fn build_config(args: Args) -> Result<WorkerConfig, WorkerError> {
    let max_bpw = args
        .max_bpw
        .map(Bpw::new)
        .transpose()
        .map_err(WorkerError::from)?;
    Ok(WorkerConfig {
        coordinator_url: args.coordinator,
        key_file: args.key_file,
        label: args.label,
        backend: args.backend,
        max_batch_units: args.max_batch,
        max_bpw,
        allow_insecure_loopback: args.allow_insecure_loopback,
        allow_non_hybrid_tls: args.allow_non_hybrid_tls,
        max_leases: args.max_leases,
        max_empty_polls: args.max_empty_polls,
        unit_concurrency: args.unit_concurrency,
        ..WorkerConfig::default()
    })
}
