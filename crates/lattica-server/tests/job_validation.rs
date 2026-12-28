use std::time::Duration;

use lattica_core::{AlgorithmId, Bpw, ProjectionKind, SliceRange, Unit, sha256_hex};
use lattica_crypto::{KeyPair, generate_keypair, sign};
use lattica_proto::{
    Client, CreateJobRequest, CreateUnitSpec, JobConfigFields, ProtoError, RegisterWorkerRequest,
    VerifyChallengeRequest, WorkerCaps,
};
use lattica_server::{Coordinator, ServerConfig};

async fn register(client: &Client, kp: &KeyPair) -> String {
    let reg = client
        .register_worker(&RegisterWorkerRequest {
            public_key: kp.public_key.clone(),
            sig_alg: kp.alg,
            label: Some("job-validator".to_owned()),
            caps: WorkerCaps::default(),
        })
        .await
        .unwrap();
    let signature = sign(kp.alg, &kp.secret_key, &reg.challenge).unwrap();
    let session = client
        .verify_challenge(&VerifyChallengeRequest {
            worker_id: reg.worker_id,
            challenge_id: reg.challenge_id,
            signature,
        })
        .await
        .unwrap();
    session.session_token
}

fn sample_request(unit: Unit, wk: String, hk: String, input_dim: usize) -> CreateJobRequest {
    let rows = unit.rows.len();
    let cols = unit.cols;
    CreateJobRequest {
        job: JobConfigFields {
            repo: "test/validation".to_owned(),
            revision: "rev123".to_owned(),
            calibration_hash: "cal".to_owned(),
            widths: vec![Bpw::new(2.0).unwrap()],
            redundancy_percent: 0,
            canary_percent: 0,
        },
        units: vec![CreateUnitSpec {
            unit,
            weights_blob: wk,
            hessian_blob: hk,
            weights_bytes: (rows * cols * 2) as u64,
            hessian_bytes: (cols * cols * 4) as u64,
            input_dim,
            baseline_proxy_error: None,
            known_codes_sha256: None,
        }],
    }
}

#[tokio::test]
async fn create_job_rejects_dimension_and_blob_length_mismatches() {
    let root = std::env::temp_dir().join(format!(
        "lattica-job-val-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let coord = Coordinator::new(ServerConfig {
        bind_addr: listener.local_addr().unwrap(),
        database_url: format!("sqlite:{}", root.join("db.sqlite").display()),
        store_dir: root.clone(),
        public_base_url: Some(base.clone()),
        ..Default::default()
    })
    .await
    .unwrap();
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let handle = tokio::spawn(coord.serve_with_shutdown(listener, async move {
        let _ = stop_rx.await;
    }));
    let anon = Client::new(&base).unwrap();
    for _ in 0..100 {
        if anon.download_blob("/api/server-key").await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let kp = generate_keypair(AlgorithmId::MlDsa65).unwrap();
    let token = register(&anon, &kp).await;
    let client = Client::new(&base).unwrap().with_bearer_token(token);

    let w_bytes = vec![0u8; 16 * 16 * 2];
    let h_bytes = vec![0u8; 16 * 16 * 4];
    let wk = sha256_hex(&w_bytes);
    let hk = sha256_hex(&h_bytes);
    client.upload_blob(&wk, w_bytes).await.unwrap();
    client.upload_blob(&hk, h_bytes).await.unwrap();

    let unit = Unit {
        id: lattica_core::UnitId::new(),
        layer: 0,
        tensor_name: "t.weight".to_owned(),
        rows: SliceRange { start: 0, end: 16 },
        cols: 16,
        projection: ProjectionKind::Dense,
        expert: None,
        width: Bpw::new(2.0).unwrap(),
        calibration_hash: "cal".to_owned(),
        seed: 1,
        canary: false,
    };

    let bad_input_dim = client
        .create_job(&sample_request(unit.clone(), wk.clone(), hk.clone(), 8))
        .await;
    assert!(
        matches!(bad_input_dim, Err(ProtoError::Api { status: 400, .. })),
        "mismatched input_dim must be 400, got {bad_input_dim:?}"
    );

    // Upload a too-small weights blob whose hash is valid (16 bytes instead of 512).
    let short_w = vec![0u8; 16];
    let short_wk = sha256_hex(&short_w);
    client.upload_blob(&short_wk, short_w).await.unwrap();
    let mut u2 = unit.clone();
    u2.id = lattica_core::UnitId::new();
    let bad_w_len = client
        .create_job(&sample_request(u2, short_wk, hk.clone(), 16))
        .await;
    assert!(
        matches!(bad_w_len, Err(ProtoError::Api { status: 400, .. })),
        "wrong weights blob length must be 400, got {bad_w_len:?}"
    );

    let short_h = vec![0u8; 8];
    let short_hk = sha256_hex(&short_h);
    client.upload_blob(&short_hk, short_h).await.unwrap();
    let mut u3 = unit.clone();
    u3.id = lattica_core::UnitId::new();
    let bad_h_len = client
        .create_job(&sample_request(u3, wk, short_hk, 16))
        .await;
    assert!(
        matches!(bad_h_len, Err(ProtoError::Api { status: 400, .. })),
        "wrong hessian blob length must be 400, got {bad_h_len:?}"
    );

    let _ = stop_tx.send(());
    handle.await.unwrap().unwrap();
    let _ = std::fs::remove_dir_all(&root);
}
