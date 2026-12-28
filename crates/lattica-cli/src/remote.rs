//! Remote coordinator helpers: session registration and plan submission.

use std::path::Path;

use anyhow::{Context, bail};
use lattica_core::AlgorithmId;
use lattica_proto::{
    Client, CreateJobRequest, JobProgressResponse, RegisterWorkerRequest, VerifyChallengeRequest,
    WorkerCaps,
};

/// Register an ephemeral ML-DSA-65 client identity and return an authenticated client.
pub async fn authenticated_client(base_url: &str) -> anyhow::Result<Client> {
    let base = Client::new(base_url).context("building coordinator client")?;
    let identity = lattica_crypto::generate_keypair(AlgorithmId::MlDsa65)
        .context("generating client identity keypair")?;
    let registration = base
        .register_worker(&RegisterWorkerRequest {
            public_key: identity.public_key.clone(),
            sig_alg: AlgorithmId::MlDsa65,
            label: Some("lattica-cli".to_owned()),
            caps: WorkerCaps::default(),
        })
        .await
        .context("registering client key with coordinator")?;
    let signature = lattica_crypto::sign(
        AlgorithmId::MlDsa65,
        &identity.secret_key,
        &registration.challenge,
    )
    .context("signing registration challenge")?;
    let session = base
        .verify_challenge(&VerifyChallengeRequest {
            worker_id: registration.worker_id,
            challenge_id: registration.challenge_id,
            signature,
        })
        .await
        .context("verifying registration challenge")?;
    Ok(Client::new(base_url)?.with_bearer_token(session.session_token))
}

/// Upload a local `plan` directory (blobs plus plan.json) to a coordinator.
pub async fn submit_plan(
    plan_dir: &Path,
    coordinator_url: &str,
    wait: bool,
    timeout_secs: u64,
) -> anyhow::Result<serde_json::Value> {
    let raw = std::fs::read(plan_dir.join("plan.json"))
        .with_context(|| format!("reading {}", plan_dir.join("plan.json").display()))?;
    let request: CreateJobRequest = serde_json::from_slice(&raw).context("parsing plan.json")?;
    let client = authenticated_client(coordinator_url).await?;

    let blobs_dir = plan_dir.join("blobs");
    let mut uploaded = 0usize;
    for entry in
        std::fs::read_dir(&blobs_dir).with_context(|| format!("reading {}", blobs_dir.display()))?
    {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let key = entry.file_name().to_string_lossy().into_owned();
        let bytes = std::fs::read(entry.path())?;
        let actual = lattica_core::sha256_hex(&bytes);
        if actual != key {
            bail!(
                "local blob {} hash mismatch: expected {key}, got {actual}",
                entry.path().display()
            );
        }
        client
            .upload_blob(&key, bytes)
            .await
            .with_context(|| format!("uploading blob {key}"))?;
        uploaded += 1;
    }

    let created = client
        .create_job(&request)
        .await
        .context("creating job on coordinator")?;
    let job_id = created.job.id.clone();
    let mut completed = false;
    let mut last: Option<JobProgressResponse> = None;
    if wait {
        let start = std::time::Instant::now();
        let limit = std::time::Duration::from_secs(timeout_secs.max(1));
        loop {
            let progress = client
                .job_progress(&job_id)
                .await
                .context("polling job progress")?;
            if progress.total_units == 0 {
                bail!("job {} reported zero units", job_id);
            }
            if progress.verified_units >= progress.total_units {
                completed = true;
                last = Some(progress);
                break;
            }
            if start.elapsed() >= limit {
                last = Some(progress);
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        }
    }

    Ok(serde_json::json!({
        "job_id": job_id.as_str(),
        "unit_count": created.unit_count,
        "blobs_uploaded": uploaded,
        "completed": completed,
        "progress": last,
        "root_public_key_hint": format!("GET {coordinator_url}/api/server-key"),
    }))
}
