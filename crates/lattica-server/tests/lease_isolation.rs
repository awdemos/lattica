//! Regression tests: closing or finishing one lease must not deactivate other
//! active leases, and closing a lease releases its unaccepted units.

use std::time::Duration;

use lattica_compute::{Backend, CpuBackend};
use lattica_core::{AlgorithmId, Bpw, ProjectionKind, SliceRange, Tensor, Unit, sha256_hex};
use lattica_crypto::{KeyPair, generate_keypair, sign};
use lattica_proto::{
    Client, CreateJobRequest, CreateUnitSpec, HeartbeatRequest, JobConfigFields, LeaseRequest,
    RegisterWorkerRequest, VerifyChallengeRequest, WorkerCaps,
};
use lattica_quant::cholesky;
use lattica_server::{Coordinator, ServerConfig};

const DIM: usize = 16;

fn worker_caps() -> WorkerCaps {
    WorkerCaps {
        backend: "cpu".to_owned(),
        memory_bytes: 4 << 30,
        max_bpw: Bpw::new(4.0).unwrap(),
        features: Vec::new(),
    }
}

async fn register(client: &Client, kp: &KeyPair, label: &str) -> (lattica_core::WorkerId, String) {
    let reg = client
        .register_worker(&RegisterWorkerRequest {
            public_key: kp.public_key.clone(),
            sig_alg: kp.alg,
            label: Some(label.to_owned()),
            caps: worker_caps(),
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

async fn lease(
    client: &Client,
    worker_id: &lattica_core::WorkerId,
    token: &str,
    max_units: u32,
) -> lattica_proto::LeaseResponse {
    client
        .lease_units(&LeaseRequest {
            worker_id: worker_id.clone(),
            session_token: token.to_owned(),
            max_units,
            max_bpw: Bpw::new(4.0).unwrap(),
            caps: worker_caps(),
        })
        .await
        .unwrap()
}

async fn encode_for_unit(
    client: &Client,
    backend: &CpuBackend,
    lease_unit: &lattica_proto::LeaseUnit,
    kp: &KeyPair,
) -> lattica_core::Piece {
    let w_bytes = client.download_blob(&lease_unit.weights_url).await.unwrap();
    let h_bytes = client.download_blob(&lease_unit.hessian_url).await.unwrap();
    let w = Tensor::from_bf16_bytes(lease_unit.unit.shape(), &w_bytes).unwrap();
    let vals = h_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect::<Vec<_>>();
    let chol = Tensor::new(vec![lease_unit.unit.cols, lease_unit.unit.cols], vals).unwrap();
    let mut piece = backend.encode_unit(&lease_unit.unit, &w, &chol).unwrap();
    piece.header.key_id = lattica_crypto::key_id(AlgorithmId::MlDsa65, &kp.public_key);
    piece.recompute_digests();
    piece.signature = sign(kp.alg, &kp.secret_key, &piece.signing_bytes()).unwrap();
    piece
}

#[tokio::test]
async fn completing_one_lease_leaves_other_leases_active() {
    let root = std::env::temp_dir().join(format!(
        "lattica-lease-iso-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let config = ServerConfig {
        bind_addr: listener.local_addr().unwrap(),
        database_url: format!("sqlite:{}", root.join("db.sqlite").display()),
        store_dir: root.clone(),
        public_base_url: Some(base.clone()),
        ..Default::default()
    };
    let coord = Coordinator::new(config).await.unwrap();
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let task = tokio::spawn(coord.serve_with_shutdown(listener, async move {
        let _ = stop_rx.await;
    }));

    let anon = Client::new(&base).unwrap();
    for _ in 0..100 {
        if anon.download_blob("/api/server-key").await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }

    let kp_a = generate_keypair(AlgorithmId::MlDsa65).unwrap();
    let kp_b = generate_keypair(AlgorithmId::MlDsa65).unwrap();
    let (wid_a, tok_a) = register(&anon, &kp_a, "worker-a").await;
    let (wid_b, tok_b) = register(&anon, &kp_b, "worker-b").await;
    let auth_a = Client::new(&base).unwrap().with_bearer_token(tok_a.clone());

    let h = Tensor::new(
        vec![DIM, DIM],
        (0..DIM * DIM)
            .map(|i| if i % (DIM + 1) == 0 { 4.0 } else { 0.05 })
            .collect(),
    )
    .unwrap();
    let chol = cholesky(&h, 0.5).unwrap();
    let mut h_bytes = Vec::new();
    for v in &chol.data {
        h_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let chol_key = sha256_hex(&h_bytes);
    auth_a.upload_blob(&chol_key, h_bytes).await.unwrap();

    let mut specs = Vec::new();
    for idx in 0..6usize {
        let w = Tensor::new(
            vec![DIM, DIM],
            (0..DIM * DIM)
                .map(|i| ((i * 13 + idx * 7) % 19) as f32 * 0.08 - 0.7)
                .collect(),
        )
        .unwrap();
        let wb = w.to_bf16_bytes();
        let wk = sha256_hex(&wb);
        auth_a.upload_blob(&wk, wb).await.unwrap();
        let unit = Unit {
            id: lattica_core::UnitId::new(),
            layer: 0,
            tensor_name: format!("layer{idx}.weight"),
            rows: SliceRange { start: 0, end: DIM },
            cols: DIM,
            projection: ProjectionKind::Dense,
            expert: None,
            width: Bpw::new(2.0).unwrap(),
            calibration_hash: "cal".to_owned(),
            seed: idx as u64,
            canary: false,
        };
        specs.push(CreateUnitSpec {
            unit,
            weights_blob: wk,
            hessian_blob: chol_key.clone(),
            weights_bytes: (DIM * DIM * 2) as u64,
            hessian_bytes: (DIM * DIM * 4) as u64,
            input_dim: DIM,
            baseline_proxy_error: None,
            known_codes_sha256: None,
        });
    }
    let created = auth_a
        .create_job(&CreateJobRequest {
            job: JobConfigFields {
                repo: "test/lease-isolation".to_owned(),
                revision: "abc123def456".to_owned(),
                calibration_hash: "cal".to_owned(),
                widths: vec![Bpw::new(2.0).unwrap()],
                redundancy_percent: 0,
                canary_percent: 0,
            },
            units: specs,
        })
        .await
        .unwrap();

    let lease_a = lease(&anon, &wid_a, &tok_a, 2).await;
    assert!(lease_a.units.len() >= 2);
    let lease_b = lease(&anon, &wid_b, &tok_b, 2).await;
    assert!(lease_b.units.len() >= 2);

    let backend = CpuBackend::new();
    for lu in &lease_a.units {
        let piece = encode_for_unit(&anon, &backend, lu, &kp_a).await;
        let resp = anon
            .upload_piece(&lu.unit.id, &tok_a, &lease_a.lease.lease_id, &piece)
            .await
            .unwrap();
        assert!(resp.accepted, "worker A upload rejected: {resp:?}");
    }
    let closed = anon
        .close_lease(&lease_a.lease.lease_id, &tok_a)
        .await
        .unwrap();
    assert_eq!(closed.lease_id, lease_a.lease.lease_id);

    // Worker B's lease must remain active and able to upload and heartbeat.
    anon.heartbeat(
        &lease_b.lease.lease_id,
        &HeartbeatRequest {
            worker_id: wid_b.clone(),
            session_token: tok_b.clone(),
            progress: 0.2,
            processed_units: 1,
        },
    )
    .await
    .expect("lease B heartbeat must still succeed");

    for lu in &lease_b.units {
        let piece = encode_for_unit(&anon, &backend, lu, &kp_b).await;
        let resp = anon
            .upload_piece(&lu.unit.id, &tok_b, &lease_b.lease.lease_id, &piece)
            .await
            .unwrap();
        assert!(
            resp.accepted,
            "worker B upload rejected after A closed lease: {resp:?}"
        );
    }

    let progress = anon.job_progress(&created.job.id).await.unwrap();
    assert!(progress.verified_units >= 2);

    let _ = stop_tx.send(());
    task.await.unwrap().unwrap();
    let _ = std::fs::remove_dir_all(&root);
}
