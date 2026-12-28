//! Shared end-to-end local pipeline used by `lattica quantize` and
//! `lattica demo`: boots an in-process coordinator on a random loopback port,
//! plans the synthetic fixture job, uploads blobs, runs real workers against
//! the coordinator, publishes and verifies a signed release under `out`.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, bail};
use lattica_compute::{BackendKind, select_backend};
use lattica_core::{Bpw, JobId};
use lattica_proto::{AuditSummary, Client};
use lattica_server::{Coordinator, ServerConfig};
use lattica_worker::{WorkerConfig, WorkerRunSummary, run_until_shutdown};
use serde::Serialize;
use tokio::sync::{mpsc, oneshot};

use crate::fixture::build_job_plan;
use crate::verify::{copy_release_dir, verify_release_dir};

const FIXTURE_REPO: &str = "lattica/synthetic-moe";
const FIXTURE_REVISION: &str = "0000000000000000000000000000000000000001";

const DEMO_LABELS: [&str; 4] = ["metal-studio", "cuda-spark", "cpu-arch", "cpu-musl"];
const POISON_LABEL: &str = "poison-node";

/// Options for [`run_local_pipeline`].
#[derive(Debug, Clone)]
pub struct LocalPipelineOptions {
    /// Release output directory (created if missing).
    pub out: PathBuf,
    /// Requested backend for workers; falls back to CPU when unavailable.
    pub backend: BackendKind,
    /// Width ladder for the fixture job.
    pub widths: Vec<Bpw>,
    /// Number of honest workers to run.
    pub workers: usize,
    /// Run one additional worker that injects poisoned pieces.
    pub poison_one: bool,
    /// Cosmetic label set: demo uses fleet names, quantize uses local-N.
    pub demo: bool,
}

/// One worker's run summary as reported by the worker crate.
#[derive(Debug, Clone, Serialize)]
pub struct WorkerSummaryRow {
    pub label: String,
    pub worker_id: String,
    pub leases_completed: u64,
    pub pieces_uploaded: u64,
    pub pieces_accepted: u64,
    pub bytes_downloaded: u64,
    pub error: Option<String>,
}

/// Outcome of a full local pipeline run.
#[derive(Debug, Clone, Serialize)]
pub struct LocalPipelineReport {
    pub ok: bool,
    pub job_id: String,
    pub total_units: usize,
    pub verified_units: usize,
    pub elapsed_ms: u128,
    pub audit: Option<AuditSummary>,
    pub workers: Vec<WorkerSummaryRow>,
    pub poison: Option<WorkerSummaryRow>,
    /// Poison worker pieces rejected by the coordinator (uploaded - accepted).
    pub poison_rejected: Option<u64>,
    /// Mismatches the poison worker accumulated on the leaderboard.
    pub poison_mismatches: Option<u64>,
    /// Canonical release variants signed by the poison worker key (must be 0).
    pub poison_canonical_pieces: usize,
    pub root_public_key_hex: String,
    pub verification: crate::verify::ReleaseVerificationReport,
}

fn temp_workdir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "lattica-pipeline-{tag}-{nanos}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp workdir");
    dir
}

/// Run the full local pipeline. Never leaks the temporary workdir: it is
/// removed on both success and failure.
pub async fn run_local_pipeline(opts: LocalPipelineOptions) -> anyhow::Result<LocalPipelineReport> {
    let tag = if opts.poison_one { "demo" } else { "quantize" };
    let work = temp_workdir(tag);
    let result = run_local_pipeline_inner(&work, &opts).await;
    if std::env::var_os("LATTICA_KEEP_WORKDIR").is_none() || result.is_ok() {
        let _ = std::fs::remove_dir_all(&work);
    } else {
        eprintln!("preserved coordinator workdir at {}", work.display());
    }
    result
}

async fn run_local_pipeline_inner(
    work: &Path,
    opts: &LocalPipelineOptions,
) -> anyhow::Result<LocalPipelineReport> {
    let started = Instant::now();

    // 1. Boot the coordinator on an ephemeral loopback port.
    let store_dir = work.join("store");
    std::fs::create_dir_all(&store_dir).context("creating store dir")?;
    // Bind first so the public base URL can carry the real ephemeral port;
    // blob URLs handed to workers must be reachable without a Host header.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .context("binding coordinator listener")?;
    let port = listener.local_addr()?.port();
    let config = ServerConfig {
        bind_addr: listener.local_addr()?,
        database_url: format!("sqlite:{}", store_dir.join("lattica.db").display()),
        store_dir: store_dir.clone(),
        public_base_url: Some(format!("http://127.0.0.1:{port}")),
        ..Default::default()
    };
    let coordinator = Coordinator::new(config)
        .await
        .context("starting coordinator")?;
    let root_public_key = coordinator.release_root_public_key().to_vec();

    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let server_task = tokio::spawn(async move {
        let _ = coordinator
            .serve_with_shutdown(listener, async {
                let _ = shutdown_rx.await;
            })
            .await;
    });

    let base_url = format!("http://127.0.0.1:{port}");
    let worker_base_url = base_url.clone();
    let client = Client::new(&base_url).context("building client")?;

    // Wait until the API answers before touching it.
    let mut ready = false;
    for _ in 0..100 {
        if client.openapi_document().await.is_ok() {
            ready = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    if !ready {
        let _ = shutdown_tx.send(());
        let _ = server_task.await;
        bail!("coordinator at {base_url} never became ready");
    }

    // Blob upload requires a worker session, so register a client identity
    // (same challenge-response flow the workers use) and keep its token.
    let client_identity = lattica_crypto::generate_keypair(lattica_core::AlgorithmId::MlDsa65)
        .context("generating pipeline client keypair")?;
    let registration = client
        .register_worker(&lattica_proto::RegisterWorkerRequest {
            public_key: client_identity.public_key.clone(),
            sig_alg: lattica_core::AlgorithmId::MlDsa65,
            label: Some("pipeline-client".to_owned()),
            caps: lattica_proto::WorkerCaps::default(),
        })
        .await
        .context("registering pipeline client")?;
    let challenge_sig = lattica_crypto::sign(
        lattica_core::AlgorithmId::MlDsa65,
        &client_identity.secret_key,
        &registration.challenge,
    )
    .context("signing pipeline client challenge")?;
    let session = client
        .verify_challenge(&lattica_proto::VerifyChallengeRequest {
            worker_id: registration.worker_id.clone(),
            challenge_id: registration.challenge_id.clone(),
            signature: challenge_sig,
        })
        .await
        .context("verifying pipeline client challenge")?;
    let client = client.with_bearer_token(session.session_token);

    // 2. Plan the fixture job and upload its content-addressed blobs.
    let mut plan = build_job_plan(FIXTURE_REPO, FIXTURE_REVISION, opts.widths.clone(), 7)
        .context("building fixture job plan")?;
    if opts.poison_one {
        // Under active fault injection every unit requires a 2-of-a-kind
        // distinct-worker quorum so no single poison piece can verify alone.
        plan.create_request.job.redundancy_percent = 100;
    }
    for (hash, bytes) in plan.weights_blobs.iter().chain(plan.chol_blobs.iter()) {
        client
            .upload_blob(hash, bytes.clone())
            .await
            .with_context(|| format!("uploading blob {hash}"))?;
    }
    let created = client
        .create_job(&plan.create_request)
        .await
        .context("creating job")?;
    let job_id: JobId = created.job.id.clone();

    // 3. Spawn honest workers, plus the poison worker when requested.
    let keys_dir = work.join("keys");
    std::fs::create_dir_all(&keys_dir).context("creating keys dir")?;

    // If the requested backend is unavailable on this host, let workers pick.
    let worker_backend = match select_backend(opts.backend) {
        Ok(_) => opts.backend,
        Err(_) if matches!(opts.backend, BackendKind::Cuda) => BackendKind::Auto,
        Err(err) => return Err(err.into()),
    };

    struct Spawned {
        label: String,
        poison: bool,
        handle: tokio::task::JoinHandle<Result<WorkerRunSummary, lattica_worker::WorkerError>>,
        stop_tx: Option<oneshot::Sender<()>>,
    }

    let (sum_tx, mut sum_rx) = mpsc::unbounded_channel::<(String, Result<String, String>)>();
    let mut spawned = Vec::new();
    if opts.poison_one {
        let mut cfg = worker_config(
            &worker_base_url,
            &keys_dir,
            "worker-poison",
            POISON_LABEL,
            &worker_backend,
        );
        cfg.poison_pieces = true;
        let tx = sum_tx.clone();
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        spawned.push(Spawned {
            label: POISON_LABEL.to_owned(),
            poison: true,
            stop_tx: Some(stop_tx),
            handle: tokio::spawn(async move {
                let res = run_until_shutdown(cfg, async move {
                    let _ = stop_rx.await;
                })
                .await;
                let note = res
                    .as_ref()
                    .map(|s| {
                        format!(
                            "{} leases, {}/{} pieces accepted",
                            s.leases_completed, s.pieces_accepted, s.pieces_uploaded
                        )
                    })
                    .map_err(|e| format!("{e:#}"));
                let _ = tx.send((POISON_LABEL.to_owned(), note));
                res
            }),
        });
    }
    tokio::time::sleep(Duration::from_millis(1000)).await;
    let honest_worker_count = opts.workers.max(2);
    for idx in 0..honest_worker_count {
        let label = if opts.demo {
            DEMO_LABELS[idx % DEMO_LABELS.len()].to_owned()
        } else {
            format!("local-{idx}")
        };
        let cfg = worker_config(
            &worker_base_url,
            &keys_dir,
            &format!("worker-{idx}"),
            &label,
            &worker_backend,
        );
        let tx = sum_tx.clone();
        let task_label = label.clone();
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        spawned.push(Spawned {
            label,
            poison: false,
            stop_tx: Some(stop_tx),
            handle: tokio::spawn(async move {
                let res = run_until_shutdown(cfg, async move {
                    let _ = stop_rx.await;
                })
                .await;
                let note = res
                    .as_ref()
                    .map(|s| {
                        format!(
                            "{} leases, {}/{} pieces accepted",
                            s.leases_completed, s.pieces_accepted, s.pieces_uploaded
                        )
                    })
                    .map_err(|e| format!("{e:#}"));
                let _ = tx.send((task_label, note));
                res
            }),
        });
    }
    drop(sum_tx);

    // 4. Poll progress until every unit verifies (or give up honestly).
    let timeout = if opts.poison_one {
        Duration::from_secs(240)
    } else {
        Duration::from_secs(180)
    };
    let deadline = Instant::now() + timeout;
    let progress;
    #[allow(unused_assignments)] // placeholder shown only if the loop body never runs
    let mut last_snapshot = "<never polled>".to_owned();
    let mut exited: Vec<String> = Vec::new();
    loop {
        while let Ok((label, res)) = sum_rx.try_recv() {
            match res {
                Ok(note) => exited.push(format!("{label}: {note}")),
                Err(err) => {
                    let _ = shutdown_tx.send(());
                    for s in &spawned {
                        s.handle.abort();
                    }
                    let _ = server_task.await;
                    bail!("worker {label} exited with error: {err}");
                }
            }
        }
        if !exited.is_empty() && exited.len() == spawned.len() {
            let _ = shutdown_tx.send(());
            for s in &spawned {
                s.handle.abort();
            }
            let _ = server_task.await;
            bail!(
                "all {} workers exited before the job completed ({})",
                spawned.len(),
                exited.join("; ")
            );
        }
        match client.job_progress(&job_id).await {
            Ok(p) => {
                last_snapshot =
                    serde_json::to_string(&p).unwrap_or_else(|_| "<unserializable>".to_owned());
                if p.total_units >= 1 && p.verified_units >= p.total_units {
                    progress = p;
                    break;
                }
            }
            Err(err) => {
                last_snapshot = format!("{err}");
            }
        }
        if Instant::now() >= deadline {
            let _ = shutdown_tx.send(());
            for s in &spawned {
                s.handle.abort();
            }
            let _ = server_task.await;
            bail!("job {job_id} not complete within {timeout:?}; last progress: {last_snapshot}");
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    // 5. Publish the signed release and export + verify it under `out`.
    let release = client
        .publish_release(&job_id)
        .await
        .with_context(|| format!("publishing release for {job_id}"))?;
    std::fs::create_dir_all(&opts.out).context("creating output dir")?;
    let release_src = store_dir
        .join("objects")
        .join("releases")
        .join(job_id.to_string());
    copy_release_dir(&release_src, &opts.out).context("copying release directory to output")?;
    let verification = verify_release_dir(&opts.out, Some(&root_public_key))
        .context("verifying published release")?;
    let mut poison_canonical_pieces = 0usize;
    if opts.poison_one {
        let poison_identity =
            lattica_worker::WorkerIdentity::load_or_create(&keys_dir.join("worker-poison.key"))
                .context("loading poison worker identity for canonical audit")?;
        poison_canonical_pieces =
            crate::verify::count_canonical_pieces_by_key(&opts.out, &poison_identity.key_id())?;
        if poison_canonical_pieces != 0 {
            bail!("{poison_canonical_pieces} poison-signed pieces entered the canonical release");
        }
    }
    std::fs::write(
        opts.out.join("root-public-key.hex"),
        hex::encode(&root_public_key),
    )
    .context("writing root public key hex")?;

    // 6. Collect worker summaries (poison failures do not fail the run).
    let elapsed_ms = started.elapsed().as_millis();
    for s in &mut spawned {
        if let Some(tx) = s.stop_tx.take() {
            let _ = tx.send(());
        }
    }
    let mut rows = Vec::new();
    for s in spawned {
        let row = match s.handle.await {
            Ok(Ok(summary)) => summary_row(&s.label, &summary, None),
            Ok(Err(err)) => summary_row(&s.label, &empty_summary(), Some(err.to_string())),
            Err(join_err) => summary_row(&s.label, &empty_summary(), Some(join_err.to_string())),
        };
        rows.push((s.poison, row));
    }
    let poison_row = rows
        .iter()
        .find(|(is_poison, _)| *is_poison)
        .map(|(_, row)| row.clone());
    let workers = rows
        .into_iter()
        .filter(|(is_poison, _)| !*is_poison)
        .map(|(_, row)| row)
        .collect();

    let poison_rejected = poison_row
        .as_ref()
        .map(|row| row.pieces_uploaded.saturating_sub(row.pieces_accepted));
    let poison_mismatches = poison_row.as_ref().and_then(|row| {
        progress
            .leaderboard
            .iter()
            .find(|entry| entry.worker_id.as_str() == row.worker_id)
            .map(|entry| entry.mismatches)
    });

    // 7. Shut the coordinator down.
    let _ = shutdown_tx.send(());
    let _ = server_task.await;

    Ok(LocalPipelineReport {
        ok: true,
        job_id: job_id.to_string(),
        total_units: progress.total_units,
        verified_units: progress.verified_units,
        elapsed_ms,
        audit: release.attestation.audit,
        workers,
        poison: poison_row,
        poison_rejected,
        poison_mismatches,
        poison_canonical_pieces,
        root_public_key_hex: hex::encode(&root_public_key),
        verification,
    })
}

fn summary_row(label: &str, summary: &WorkerRunSummary, error: Option<String>) -> WorkerSummaryRow {
    WorkerSummaryRow {
        label: label.to_owned(),
        worker_id: summary.worker_id.clone(),
        leases_completed: summary.leases_completed,
        pieces_uploaded: summary.pieces_uploaded,
        pieces_accepted: summary.pieces_accepted,
        bytes_downloaded: summary.bytes_downloaded,
        error,
    }
}

fn empty_summary() -> WorkerRunSummary {
    WorkerRunSummary {
        worker_id: String::new(),
        leases_completed: 0,
        pieces_uploaded: 0,
        pieces_accepted: 0,
        bytes_downloaded: 0,
        batch_merkle_roots: Vec::new(),
    }
}

fn worker_config(
    base_url: &str,
    keys_dir: &Path,
    key_name: &str,
    label: &str,
    backend: &BackendKind,
) -> WorkerConfig {
    WorkerConfig {
        coordinator_url: base_url.to_owned(),
        key_file: keys_dir.join(format!("{key_name}.key")),
        label: label.to_owned(),
        backend: *backend,
        max_batch_units: 4,
        lease_poll_interval: Duration::from_millis(50),
        heartbeat_interval: Duration::from_millis(200),
        allow_insecure_loopback: true,
        allow_non_hybrid_tls: true,
        max_empty_polls: None,
        ..Default::default()
    }
}
