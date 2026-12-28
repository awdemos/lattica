use std::time::Duration;

use lattica_compute::BackendKind;
use lattica_server::{Coordinator, ServerConfig};
use lattica_worker::{WorkerConfig, run_until_shutdown};

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cli_remote_publish_works_with_trailing_slash_coordinator_url() {
    let root = std::env::temp_dir().join(format!(
        "lattica-remote-pub-test-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&root).unwrap();
    let store_dir = root.join("store");
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let coord = Coordinator::new(ServerConfig {
        bind_addr: listener.local_addr().unwrap(),
        database_url: format!("sqlite:{}", store_dir.join("db.sqlite").display()),
        store_dir: store_dir.clone(),
        public_base_url: Some(base.clone()),
        ..Default::default()
    })
    .await
    .unwrap();
    let root_pk = coord.release_root_public_key().to_vec();
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let server_task = tokio::spawn(coord.serve_with_shutdown(listener, async move {
        let _ = stop_rx.await;
    }));

    let client = lattica_cli::authenticated_client(&base).await.unwrap();
    let plan = lattica_cli::build_job_plan(
        "lattica/remote-publish-test",
        "00000000000000000000000000000000000000aa",
        lattica_cli::parse_widths("1.5,2,4").unwrap(),
        17,
    )
    .unwrap();
    let mut uploaded = std::collections::HashSet::new();
    for (hash, bytes) in plan.weights_blobs.iter().chain(plan.chol_blobs.iter()) {
        if uploaded.insert(hash.clone()) {
            client.upload_blob(hash, bytes.clone()).await.unwrap();
        }
    }
    let created = client.create_job(&plan.create_request).await.unwrap();
    let job_id = created.job.id.clone();

    let mut stops = Vec::new();
    let mut handles = Vec::new();
    for i in 0..2 {
        let cfg = WorkerConfig {
            coordinator_url: base.clone(),
            key_file: root.join(format!("w{i}.key")),
            label: format!("pub-worker-{i}"),
            backend: BackendKind::Cpu,
            max_batch_units: 4,
            unit_concurrency: 2,
            lease_poll_interval: Duration::from_millis(25),
            heartbeat_interval: Duration::from_millis(100),
            allow_insecure_loopback: true,
            ..Default::default()
        };
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        stops.push(tx);
        handles.push(tokio::spawn(async move {
            run_until_shutdown(cfg, async move {
                let _ = rx.await;
            })
            .await
        }));
    }

    let deadline = std::time::Instant::now() + Duration::from_secs(120);
    loop {
        let p = client.job_progress(&job_id).await.unwrap();
        if p.total_units > 0 && p.verified_units >= p.total_units {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "job did not finish: {}/{}",
            p.verified_units,
            p.total_units
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    for tx in stops {
        let _ = tx.send(());
    }
    for h in handles {
        let _ = h.await.unwrap();
    }

    let out_dir = root.join("published-out");
    let with_slash = format!("{base}/");
    let output = tokio::process::Command::new(env!("CARGO_BIN_EXE_lattica"))
        .args([
            "publish",
            "--coordinator",
            &with_slash,
            "--job-id",
            job_id.as_str(),
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .await
        .unwrap();
    assert!(
        output.status.success(),
        "remote publish with trailing slash failed:\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(out_dir.join("receipts.json").is_file());
    let report = lattica_cli::verify_release_dir(&out_dir, Some(&root_pk)).unwrap();
    assert!(report.ok);

    let _ = stop_tx.send(());
    let _ = server_task.await;
    let _ = std::fs::remove_dir_all(&root);
}
