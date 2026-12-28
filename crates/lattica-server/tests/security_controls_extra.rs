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

async fn start_cfg(
    mutate: impl FnOnce(&mut ServerConfig),
) -> (
    String,
    Coordinator,
    tokio::task::JoinHandle<Result<(), lattica_server::ServerError>>,
    std::path::PathBuf,
    tokio::sync::oneshot::Sender<()>,
) {
    let root = std::env::temp_dir().join(format!(
        "lattica-sec-extra-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let mut cfg = ServerConfig {
        bind_addr: listener.local_addr().unwrap(),
        database_url: format!("sqlite:{}", root.join("db.sqlite").display()),
        store_dir: root.clone(),
        public_base_url: Some(base.clone()),
        ..Default::default()
    };
    mutate(&mut cfg);
    let coord = Coordinator::new(cfg).await.unwrap();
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
    (base, coord, task, root, tx)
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
            challenge_id: reg.challenge_id.clone(),
            signature,
        })
        .await
        .unwrap();
    (reg.worker_id, session.session_token)
}

async fn seed_job(client: &Client, token: &str) -> (lattica_core::JobId, lattica_core::Unit) {
    let (job_id, mut units) = seed_jobs(client, token, 1).await;
    (job_id, units.pop().unwrap())
}

async fn seed_jobs(
    client: &Client,
    token: &str,
    n: usize,
) -> (lattica_core::JobId, Vec<lattica_core::Unit>) {
    let mut h = Tensor::zeros(vec![16, 16]);
    for i in 0..16 {
        h.data[i * 16 + i] = 2.0;
    }
    let chol = cholesky(&h, 0.5).unwrap();
    let mut hb = Vec::new();
    for v in &chol.data {
        hb.extend_from_slice(&v.to_le_bytes());
    }
    let hk = sha256_hex(&hb);
    let auth = Client::new(client.base_url())
        .unwrap()
        .with_bearer_token(token.to_owned());
    auth.upload_blob(&hk, hb).await.unwrap();

    let mut units = Vec::new();
    let mut specs = Vec::new();
    for idx in 0..n {
        let mut unit = lattica_core::Unit {
            id: lattica_core::UnitId::new(),
            layer: idx,
            tensor_name: format!("t{idx}"),
            rows: lattica_core::SliceRange { start: 0, end: 16 },
            cols: 16,
            projection: ProjectionKind::Dense,
            expert: None,
            width: Bpw::new(2.0).unwrap(),
            calibration_hash: "cal".to_owned(),
            seed: idx as u64 + 1,
            canary: false,
        };
        unit.id = lattica_core::UnitId::new();
        let w = Tensor::new(vec![16, 16], vec![0.5; 256]).unwrap();
        let wb = w.to_bf16_bytes();
        let wk = sha256_hex(&wb);
        auth.upload_blob(&wk, wb).await.unwrap();
        specs.push(CreateUnitSpec {
            unit: unit.clone(),
            weights_blob: wk,
            hessian_blob: hk.clone(),
            weights_bytes: 512,
            hessian_bytes: 1024,
            input_dim: 16,
            baseline_proxy_error: None,
            known_codes_sha256: None,
        });
        units.push(unit);
    }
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
            units: specs,
        })
        .await
        .unwrap();
    (created.job.id, units)
}

fn lease_req(wid: &lattica_core::WorkerId, token: &str) -> LeaseRequest {
    LeaseRequest {
        worker_id: wid.clone(),
        session_token: token.to_owned(),
        max_units: 1,
        max_bpw: Bpw::new(4.0).unwrap(),
        caps: WorkerCaps::default(),
    }
}

#[tokio::test]
async fn anonymous_job_and_publish_require_auth_and_revoked_cannot_reregister() {
    let (base, coord, _task, root, stop) = start_cfg(|_| {}).await;
    let anon = Client::new(&base).unwrap();
    let kp = generate_keypair(AlgorithmId::MlDsa65).unwrap();
    let (wid, token) = register(&anon, &kp, "w").await;
    let (job_id, _) = seed_job(&anon, &token).await;

    let anon_create = anon
        .create_job(&CreateJobRequest {
            job: JobConfigFields {
                repo: "anon".to_owned(),
                revision: "rev".to_owned(),
                calibration_hash: "cal".to_owned(),
                widths: vec![Bpw::new(2.0).unwrap()],
                redundancy_percent: 0,
                canary_percent: 0,
            },
            units: vec![],
        })
        .await;
    assert!(
        matches!(anon_create, Err(ProtoError::Api { status: 401, .. })),
        "anonymous create_job must be 401: {anon_create:?}"
    );
    let anon_pub = anon.publish_release(&job_id).await;
    assert!(
        matches!(anon_pub, Err(ProtoError::Api { status: 401, .. })),
        "anonymous publish must be 401: {anon_pub:?}"
    );

    // Revoke key with operator token; re-registration and challenge verify must fail 403.
    let op = reqwest::Client::new()
        .post(format!("{base}/api/revocations"))
        .bearer_auth(coord.operator_token())
        .json(&serde_json::json!({"key_id": lattica_crypto::key_id(AlgorithmId::MlDsa65, &kp.public_key), "reason": "banned"}))
        .send().await.unwrap();
    assert!(op.status().is_success());
    let reg2 = anon
        .register_worker(&RegisterWorkerRequest {
            public_key: kp.public_key.clone(),
            sig_alg: kp.alg,
            label: Some("re-register".to_owned()),
            caps: WorkerCaps::default(),
        })
        .await;
    assert!(
        matches!(reg2, Err(ProtoError::Api { status: 403, .. })),
        "revoked key re-registration must be 403: {reg2:?}"
    );

    let _ = wid;
    let _ = stop.send(());
    let _ = tokio::time::timeout(Duration::from_secs(5), _task).await;
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn rejected_uploads_capped_and_not_written_to_disk() {
    let (base, coord, _task, root, stop) = start_cfg(|_| {}).await;
    let anon = Client::new(&base).unwrap();
    let kp = generate_keypair(AlgorithmId::MlDsa65).unwrap();
    let (wid, token) = register(&anon, &kp, "bad-uploader").await;
    let (_, units) = seed_jobs(&anon, &token, 2).await;
    let unit = units[0].clone();
    let mut lreq = lease_req(&wid, &token);
    lreq.max_units = 2;
    let lease = anon.lease_units(&lreq).await.unwrap();

    let mut tampered = lattica_core::Piece::new(
        AlgorithmId::MlDsa65,
        lattica_crypto::key_id(AlgorithmId::MlDsa65, &kp.public_key),
        unit.id.clone(),
        unit.shape(),
        unit.width,
        lattica_quant::TrellisConfig::for_bpw(unit.width)
            .unwrap()
            .codebook_id,
        16,
        vec![1, 2, 3],
        vec![0.5],
        vec![0],
    )
    .unwrap();
    let mut statuses = Vec::new();
    for i in 0..3u32 {
        tampered.codes[0] = i + 1;
        tampered.recompute_digests();
        tampered.signature = vec![0xAB; 64];
        let r = anon
            .upload_piece(&unit.id, &token, &lease.lease.lease_id, &tampered)
            .await;
        match r {
            Ok(resp) => statuses.push(format!("ok:{}", resp.accepted)),
            Err(ProtoError::Api { status, .. }) => statuses.push(format!("err:{status}")),
            Err(e) => statuses.push(format!("other:{e}")),
        }
    }
    assert_eq!(statuses[0], "ok:false", "1st reject: {statuses:?}");
    assert_eq!(statuses[1], "ok:false", "2nd reject: {statuses:?}");
    assert_eq!(
        statuses[2], "err:429",
        "3rd reject must be 429 capped: {statuses:?}"
    );

    // No rejected piece .bin files should exist in the piece store (nothing was accepted).
    let pieces_root = coord.store_dir().join("objects").join("pieces");
    let file_count = walk_files(&pieces_root);
    assert_eq!(
        file_count, 0,
        "rejected pieces must never write files to disk (found {file_count})"
    );

    let _ = stop.send(());
    let _ = tokio::time::timeout(Duration::from_secs(5), _task).await;
    let _ = std::fs::remove_dir_all(root);
}

fn walk_files(dir: &std::path::Path) -> usize {
    let mut n = 0;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            if e.path().is_dir() {
                n += walk_files(&e.path());
            } else {
                n += 1;
            }
        }
    }
    n
}

#[tokio::test]
async fn rate_limit_per_worker_isolated() {
    let (base, _coord, _task, root, stop) = start_cfg(|cfg| cfg.rate_limit_per_minute = 3).await;
    let anon = Client::new(&base).unwrap();
    let kp_a = generate_keypair(AlgorithmId::MlDsa65).unwrap();
    let kp_b = generate_keypair(AlgorithmId::MlDsa65).unwrap();
    let (wa, ta) = register(&anon, &kp_a, "a").await;
    let (wb, tb) = register(&anon, &kp_b, "b").await;
    // Note registration itself is rate-limited under scope "register" with limit 3 -> 2 registrations fine.
    for i in 0..3 {
        let r = anon.lease_units(&lease_req(&wa, &ta)).await;
        assert!(r.is_ok(), "lease {i} within limit should pass: {r:?}");
    }
    let fourth = anon.lease_units(&lease_req(&wa, &ta)).await;
    assert!(
        matches!(fourth, Err(ProtoError::Api { status: 429, .. })),
        "4th lease over limit must be 429: {fourth:?}"
    );
    let other_worker = anon.lease_units(&lease_req(&wb, &tb)).await;
    assert!(
        other_worker.is_ok(),
        "other worker unaffected: {other_worker:?}"
    );
    let _ = stop.send(());
    let _ = tokio::time::timeout(Duration::from_secs(5), _task).await;
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn bad_challenge_attempt_does_not_consume_challenge() {
    let (base, _coord, _task, root, stop) = start_cfg(|_| {}).await;
    let anon = Client::new(&base).unwrap();
    let kp = generate_keypair(AlgorithmId::MlDsa65).unwrap();
    let reg = anon
        .register_worker(&RegisterWorkerRequest {
            public_key: kp.public_key.clone(),
            sig_alg: kp.alg,
            label: Some("challenge".to_owned()),
            caps: WorkerCaps::default(),
        })
        .await
        .unwrap();
    let bad = anon
        .verify_challenge(&VerifyChallengeRequest {
            worker_id: lattica_core::WorkerId::from("wrong-worker-id"),
            challenge_id: reg.challenge_id.clone(),
            signature: vec![1, 2, 3],
        })
        .await;
    assert!(bad.is_err());
    let sig = sign(kp.alg, &kp.secret_key, &reg.challenge).unwrap();
    let good = anon
        .verify_challenge(&VerifyChallengeRequest {
            worker_id: reg.worker_id,
            challenge_id: reg.challenge_id,
            signature: sig,
        })
        .await;
    assert!(
        good.is_ok(),
        "original challenge must still be usable after mismatched attempt: {good:?}"
    );
    let _ = stop.send(());
    let _ = tokio::time::timeout(Duration::from_secs(5), _task).await;
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn concurrent_duplicate_piece_uploads_count_once() {
    let (base, _coord, _task, root, stop) = start_cfg(|_| {}).await;
    let anon = Client::new(&base).unwrap();
    let kp = generate_keypair(AlgorithmId::MlDsa65).unwrap();
    let (wid, token) = register(&anon, &kp, "dupe").await;
    let (_, unit) = seed_job(&anon, &token).await;
    let lease = anon.lease_units(&lease_req(&wid, &token)).await.unwrap();
    let lu = lease.units.iter().find(|l| l.unit.id == unit.id).unwrap();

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
    piece.header.key_id = lattica_crypto::key_id(AlgorithmId::MlDsa65, &kp.public_key);
    piece.recompute_digests();
    piece.signature = sign(kp.alg, &kp.secret_key, &piece.signing_bytes()).unwrap();

    let u1 = anon.upload_piece(&unit.id, &token, &lease.lease.lease_id, &piece);
    let u2 = anon.upload_piece(&unit.id, &token, &lease.lease.lease_id, &piece);
    let (r1, r2) = tokio::join!(u1, u2);
    assert!(
        r1.is_ok() && r2.is_ok(),
        "both uploads should get non-error responses: {r1:?} {r2:?}"
    );

    let p = anon.job_progress(&lease.lease.job_id).await.unwrap();
    let me = p.leaderboard.iter().find(|l| l.worker_id == wid).unwrap();
    assert_eq!(
        me.completed_units, 1,
        "duplicate uploads must credit completed_units once: {me:?}"
    );

    let _ = stop.send(());
    let _ = tokio::time::timeout(Duration::from_secs(5), _task).await;
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn blob_uploads_are_rate_limited() {
    let (base, _coord, _task, root, stop) = start_cfg(|cfg| cfg.rate_limit_per_minute = 3).await;
    let anon = Client::new(&base).unwrap();
    let kp = generate_keypair(AlgorithmId::MlDsa65).unwrap();
    let (_, token) = register(&anon, &kp, "blob-rate-fresh").await;
    let auth = Client::new(&base).unwrap().with_bearer_token(token);
    for i in 0..3u8 {
        let bytes = vec![i, 1, 2, 3];
        auth.upload_blob(&sha256_hex(&bytes), bytes).await.unwrap();
    }
    let bytes4 = vec![9, 9, 9, 9];
    let fourth = auth.upload_blob(&sha256_hex(&bytes4), bytes4).await;
    assert!(
        matches!(fourth, Err(ProtoError::Api { status: 429, .. })),
        "4th blob upload must be 429: {fourth:?}"
    );
    let _ = stop.send(());
    let _ = tokio::time::timeout(Duration::from_secs(5), _task).await;
    let _ = std::fs::remove_dir_all(root);
}
