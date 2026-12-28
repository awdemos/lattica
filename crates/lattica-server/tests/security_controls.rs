use std::time::Duration;

use lattica_compute::{Backend, CpuBackend};
use lattica_core::{AlgorithmId, Bpw, ProjectionKind, Tensor, sha256_hex};
use lattica_crypto::{KeyPair, generate_keypair, sign};
use lattica_proto::{
    Client, CreateJobRequest, CreateUnitSpec, JobConfigFields, LeaseRequest, ProtoError,
    RegisterWorkerRequest, VerifyChallengeRequest, WorkerCaps,
};
use lattica_quant::cholesky;
use lattica_server::{Coordinator, ServerConfig};

struct Harness {
    base: String,
    coord: Coordinator,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    task: tokio::task::JoinHandle<Result<(), lattica_server::ServerError>>,
    root: std::path::PathBuf,
}

impl Drop for Harness {
    fn drop(&mut self) {
        if let Some(tx) = self.stop.take() {
            let _ = tx.send(());
        }
        self.task.abort();
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

async fn start() -> Harness {
    let root = std::env::temp_dir().join(format!(
        "lattica-sec-test-{}",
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
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let task = tokio::spawn(coord.clone().serve_with_shutdown(listener, async move {
        let _ = rx.await;
    }));
    let probe = Client::new(&base).unwrap();
    for _ in 0..100 {
        if probe.download_blob("/api/server-key").await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    Harness {
        base,
        coord,
        stop: Some(tx),
        task,
        root,
    }
}

async fn register(client: &Client, kp: &KeyPair, label: &str) -> (lattica_core::WorkerId, String) {
    let reg = client
        .register_worker(&RegisterWorkerRequest {
            public_key: kp.public_key.clone(),
            sig_alg: kp.alg,
            label: Some(label.to_owned()),
            caps: WorkerCaps::default(),
        })
        .await
        .unwrap();
    let signature = sign(kp.alg, &kp.secret_key, &reg.challenge).unwrap();
    let session = client
        .verify_challenge(&VerifyChallengeRequest {
            worker_id: reg.worker_id.clone(),
            challenge_id: reg.challenge_id,
            signature,
        })
        .await
        .unwrap();
    (reg.worker_id, session.session_token)
}

async fn seed_job(client: &Client, token: &str) -> (lattica_core::JobId, lattica_core::Unit) {
    let unit = lattica_core::Unit {
        id: lattica_core::UnitId::new(),
        layer: 0,
        tensor_name: "t".to_owned(),
        rows: lattica_core::SliceRange { start: 0, end: 16 },
        cols: 16,
        projection: ProjectionKind::Dense,
        expert: None,
        width: Bpw::new(2.0).unwrap(),
        calibration_hash: "cal".to_owned(),
        seed: 1,
        canary: false,
    };
    let w = Tensor::new(vec![16, 16], vec![0.5; 256]).unwrap();
    let mut h = Tensor::zeros(vec![16, 16]);
    for i in 0..16 {
        h.data[i * 16 + i] = 2.0;
    }
    let chol = cholesky(&h, 0.5).unwrap();
    let wb = w.to_bf16_bytes();
    let mut hb = Vec::new();
    for v in &chol.data {
        hb.extend_from_slice(&v.to_le_bytes());
    }
    let wk = sha256_hex(&wb);
    let hk = sha256_hex(&hb);
    let auth = Client::new(client.base_url())
        .unwrap()
        .with_bearer_token(token.to_owned());
    auth.upload_blob(&wk, wb).await.unwrap();
    auth.upload_blob(&hk, hb).await.unwrap();
    let created = auth
        .create_job(&CreateJobRequest {
            job: JobConfigFields {
                repo: "sec/test".to_owned(),
                revision: "rev1".to_owned(),
                calibration_hash: "cal".to_owned(),
                widths: vec![Bpw::new(2.0).unwrap()],
                redundancy_percent: 0,
                canary_percent: 0,
            },
            units: vec![CreateUnitSpec {
                unit: unit.clone(),
                weights_blob: wk,
                hessian_blob: hk,
                weights_bytes: 512,
                hessian_bytes: 1024,
                input_dim: 16,
                baseline_proxy_error: None,
                known_codes_sha256: None,
            }],
        })
        .await
        .unwrap();
    (created.job.id, unit)
}

#[tokio::test]
async fn revoked_worker_cannot_lease_and_cannot_self_revoke_fleet() {
    let h = start().await;
    let anon = Client::new(&h.base).unwrap();
    let kp = generate_keypair(AlgorithmId::MlDsa65).unwrap();
    let (wid, token) = register(&anon, &kp, "victim").await;
    let _ = seed_job(&anon, &token).await;

    // Any ordinary worker session must NOT be able to revoke arbitrary keys.
    let worker_post = reqwest::Client::new()
        .post(format!("{}/api/revocations", h.base))
        .bearer_auth(&token)
        .json(&serde_json::json!({"key_id": lattica_crypto::key_id(AlgorithmId::MlDsa65, &kp.public_key), "reason": "test"}))
        .send()
        .await
        .unwrap();
    assert_eq!(
        worker_post.status().as_u16(),
        403,
        "worker session must not revoke keys"
    );

    // Revocation done with operator authority must block leasing server-side.
    let op_token = h.coord.operator_token().to_owned();
    let op_post = reqwest::Client::new()
        .post(format!("{}/api/revocations", h.base))
        .bearer_auth(&op_token)
        .json(&serde_json::json!({"key_id": lattica_crypto::key_id(AlgorithmId::MlDsa65, &kp.public_key), "reason": "admin"}))
        .send()
        .await
        .unwrap();
    assert!(
        op_post.status().is_success(),
        "operator revoke failed: {:?}",
        op_post.status()
    );

    let lease = anon
        .lease_units(&LeaseRequest {
            worker_id: wid,
            session_token: token,
            max_units: 1,
            max_bpw: Bpw::new(4.0).unwrap(),
            caps: WorkerCaps::default(),
        })
        .await;
    assert!(
        matches!(
            lease,
            Err(ProtoError::Api {
                status: 401 | 403,
                ..
            })
        ),
        "revoked worker still leased: {lease:?}"
    );
}

#[tokio::test]
async fn piece_header_key_id_must_match_session_worker_key() {
    let h = start().await;
    let anon = Client::new(&h.base).unwrap();
    let kp = generate_keypair(AlgorithmId::MlDsa65).unwrap();
    let (wid, token) = register(&anon, &kp, "signer").await;
    let (_, unit) = seed_job(&anon, &token).await;
    let lease = anon
        .lease_units(&LeaseRequest {
            worker_id: wid,
            session_token: token.clone(),
            max_units: 1,
            max_bpw: Bpw::new(4.0).unwrap(),
            caps: WorkerCaps::default(),
        })
        .await
        .unwrap();
    let lu = &lease.units[0];
    let wb = anon.download_blob(&lu.weights_url).await.unwrap();
    let hb = anon.download_blob(&lu.hessian_url).await.unwrap();
    let w = Tensor::from_bf16_bytes(unit.shape(), &wb).unwrap();
    let vals: Vec<f32> = hb
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let chol = Tensor::new(vec![16, 16], vals).unwrap();
    let mut piece = CpuBackend::new().encode_unit(&unit, &w, &chol).unwrap();
    piece.header.key_id = "spoofed-wrong-key-id".to_owned();
    piece.recompute_digests();
    piece.signature = sign(AlgorithmId::MlDsa65, &kp.secret_key, &piece.signing_bytes()).unwrap();
    let resp = anon
        .upload_piece(&unit.id, &token, &lease.lease.lease_id, &piece)
        .await
        .unwrap();
    assert!(
        !resp.accepted,
        "piece with spoofed key_id was accepted: {resp:?}"
    );
}
