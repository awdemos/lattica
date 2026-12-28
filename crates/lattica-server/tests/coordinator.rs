//! End-to-end coordinator test: two workers register, lease units, upload
//! pieces (including rejected and canary-mismatch paths), publish a signed
//! release, and the coordinator restarts with stable identity.

use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use lattica_compute::{Backend, CpuBackend};
use lattica_core::{
    AlgorithmId, Bpw, JobStatus, Manifest, Piece, ProjectionKind, SliceRange, Tensor, Unit, UnitId,
    codes_sha256_hex, sha256_hex,
};
use lattica_crypto::{KeyPair, generate_keypair, key_id, sign, verify};
use lattica_proto::{
    Client, CreateJobRequest, CreateUnitSpec, HeartbeatRequest, JobConfigFields, LeaseRequest,
    RegisterWorkerRequest, VerifyChallengeRequest, WorkerCaps, attestation_message,
    certificate_message,
};
use lattica_quant::cholesky;
use lattica_server::{Coordinator, ServerConfig};

const COLS: usize = 32;

fn lcg(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = (x >> 33) as f32 / (1i32 << 31) as f32 - 1.0;
            v * scale
        })
        .collect()
}

fn worker_caps() -> WorkerCaps {
    WorkerCaps {
        backend: "cpu".into(),
        memory_bytes: 16 << 30,
        max_bpw: Bpw::new(4.0).unwrap(),
        features: Vec::new(),
    }
}

async fn register_worker(
    client: &Client,
    kp: &KeyPair,
    label: &str,
) -> (lattica_core::WorkerId, String) {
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

fn sign_piece(piece: &mut Piece, kid: &str, kp: &KeyPair) {
    piece.header.key_id = kid.to_owned();
    piece.signature = sign(kp.alg, &kp.secret_key, &piece.signing_bytes()).unwrap();
}

struct UnitPlan {
    unit: Unit,
    weights: Tensor,
    piece: Piece,
}

#[tokio::test]
async fn coordinator_end_to_end() {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root: PathBuf = std::env::temp_dir().join(format!("lattica-e2e-{stamp}"));
    let db_path = root.join("lattica.db");
    let store_dir = root.join("store");

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}");

    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
    let config = ServerConfig {
        bind_addr: addr,
        database_url: format!("sqlite:{}", db_path.display()),
        store_dir: store_dir.clone(),
        public_base_url: Some(base.clone()),
        blob_url_secret: [7u8; 32].to_vec(),
        ..Default::default()
    };
    let coordinator = Coordinator::new(config).await.unwrap();
    let handle = tokio::spawn(coordinator.serve_with_shutdown(listener, async move {
        let _ = shutdown_rx.await;
    }));

    // Wait for the server to accept connections.
    let probe = Client::new(&base).unwrap();
    for _ in 0..100 {
        if probe.download_blob("/dashboard").await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    // Server identity snapshot (lease key signs leases).
    let key_raw = probe.download_blob("/api/server-key").await.unwrap();
    let key_doc: serde_json::Value = serde_json::from_slice(&key_raw).unwrap();
    let lease_alg: AlgorithmId = key_doc["lease"]["alg"].as_str().unwrap().parse().unwrap();
    let lease_pk = hex::decode(key_doc["lease"]["public_key"].as_str().unwrap()).unwrap();
    let lease_key_id = key_doc["lease"]["key_id"].as_str().unwrap().to_owned();
    assert!(!lease_pk.is_empty());

    // Keys and workers.
    let kp_a = generate_keypair(AlgorithmId::MlDsa65).unwrap();
    let kp_b = generate_keypair(AlgorithmId::MlDsa65).unwrap();
    let kp_c = generate_keypair(AlgorithmId::Ed25519).unwrap();
    let kid_a = key_id(kp_a.alg, &kp_a.public_key);
    let kid_b = key_id(kp_b.alg, &kp_b.public_key);

    let client_a = Client::new(&base).unwrap();
    let (worker_a, token_a) = register_worker(&client_a, &kp_a, "alpha").await;
    let client_a = client_a.with_bearer_token(token_a.clone());
    let client_b = Client::new(&base).unwrap();
    let (worker_b, token_b) = register_worker(&client_b, &kp_b, "beta").await;
    let client_b = client_b.with_bearer_token(token_b.clone());

    // Hessian: H = A A^T + 32 I, blob carries the Cholesky factor L.
    let a = Tensor::new(vec![COLS, COLS], lcg(1, COLS * COLS, 1.0)).unwrap();
    let mut h = vec![0f32; COLS * COLS];
    for i in 0..COLS {
        for j in 0..COLS {
            let mut acc = 0f64;
            for k in 0..COLS {
                acc += f64::from(a.data[i * COLS + k]) * f64::from(a.data[j * COLS + k]);
            }
            h[i * COLS + j] = (acc + if i == j { 32.0 } else { 0.0 }) as f32;
        }
    }
    let hessian = Tensor::new(vec![COLS, COLS], h).unwrap();
    let l_chol = cholesky(&hessian, 1e-3).unwrap();
    let mut hessian_bytes = Vec::with_capacity(COLS * COLS * 4);
    for v in &l_chol.data {
        hessian_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let hessian_key = sha256_hex(&hessian_bytes);
    client_a
        .upload_blob(&hessian_key, hessian_bytes.clone())
        .await
        .unwrap();

    // Fifteen units across two layers and three projections.
    let backend = CpuBackend::new();
    let mut plans: Vec<UnitPlan> = Vec::new();
    let mut idx = 0usize;
    let widths = [1.5f32, 2.0, 4.0];
    let mut push_unit = |layer: usize,
                         name: &str,
                         proj: ProjectionKind,
                         start: usize,
                         end: usize,
                         width: f32,
                         canary: bool,
                         plans: &mut Vec<UnitPlan>| {
        let id = UnitId::from(format!("unit-{idx:02}").as_str());
        idx += 1;
        let unit = Unit {
            id,
            layer,
            tensor_name: name.to_owned(),
            rows: SliceRange { start, end },
            cols: COLS,
            projection: proj,
            expert: None,
            width: Bpw::new(width).unwrap(),
            calibration_hash: "calib-test".into(),
            seed: 42,
            canary,
        };
        let rows = end - start;
        let weights =
            Tensor::new(vec![rows, COLS], lcg(1000 + idx as u64, rows * COLS, 0.1)).unwrap();
        let mut piece = backend.encode_unit(&unit, &weights, &l_chol).unwrap();
        sign_piece(&mut piece, &kid_a, &kp_a);
        plans.push(UnitPlan {
            unit,
            weights,
            piece,
        });
    };
    for &w in &widths {
        push_unit(
            0,
            "mlp.gate_proj",
            ProjectionKind::Gate,
            0,
            4,
            w,
            false,
            &mut plans,
        );
        push_unit(
            0,
            "mlp.gate_proj",
            ProjectionKind::Gate,
            4,
            8,
            w,
            false,
            &mut plans,
        );
        push_unit(
            0,
            "mlp.up_proj",
            ProjectionKind::Up,
            0,
            3,
            w,
            false,
            &mut plans,
        );
        push_unit(
            0,
            "mlp.up_proj",
            ProjectionKind::Up,
            3,
            6,
            w,
            false,
            &mut plans,
        );
    }
    push_unit(
        0,
        "mlp.down_proj",
        ProjectionKind::Down,
        0,
        8,
        4.0,
        false,
        &mut plans,
    );
    let d0 = plans.last().unwrap().unit.id.clone();
    push_unit(
        1,
        "mlp.gate_proj",
        ProjectionKind::Gate,
        0,
        2,
        4.0,
        true,
        &mut plans,
    );
    let canary_id = plans.last().unwrap().unit.id.clone();
    let canary_codes_hash = codes_sha256_hex(&plans.last().unwrap().piece.codes);
    push_unit(
        1,
        "mlp.gate_proj",
        ProjectionKind::Gate,
        2,
        4,
        4.0,
        false,
        &mut plans,
    );
    assert_eq!(plans.len(), 15);

    // Upload per-unit weight blobs, then create the job.
    let mut specs = Vec::new();
    for plan in &plans {
        let bytes = plan.weights.to_bf16_bytes();
        let key = sha256_hex(&bytes);
        client_a.upload_blob(&key, bytes).await.unwrap();
        specs.push(CreateUnitSpec {
            unit: plan.unit.clone(),
            weights_blob: key,
            hessian_blob: hessian_key.clone(),
            weights_bytes: (plan.unit.rows.len() * COLS * 2) as u64,
            hessian_bytes: (COLS * COLS * 4) as u64,
            input_dim: COLS,
            baseline_proxy_error: Some(0.01),
            known_codes_sha256: if plan.unit.canary {
                Some(canary_codes_hash.clone())
            } else {
                None
            },
        });
    }
    let created = client_a
        .create_job(&CreateJobRequest {
            job: JobConfigFields {
                repo: "https://example.test/model".into(),
                revision: "deadbeef".into(),
                calibration_hash: "calib-test".into(),
                widths: widths.iter().map(|w| Bpw::new(*w).unwrap()).collect(),
                redundancy_percent: 100,
                canary_percent: 0,
            },
            units: specs,
        })
        .await
        .unwrap();
    let job_id = created.job.id.clone();
    assert_eq!(created.unit_count, 15);

    // Worker A leases everything and verifies the lease signature.
    let lease_a = client_a
        .lease_units(&LeaseRequest {
            worker_id: worker_a.clone(),
            session_token: token_a.clone(),
            max_units: 20,
            max_bpw: Bpw::new(4.0).unwrap(),
            caps: worker_caps(),
        })
        .await
        .unwrap();
    assert_eq!(lease_a.lease.unit_ids.len(), 15);
    assert_eq!(lease_a.lease.key_id, lease_key_id);
    verify(
        lease_alg,
        &lease_pk,
        &lease_a.lease.signing_bytes(),
        &lease_a.lease.signature,
    )
    .unwrap();
    // Tampered lease bytes must not verify.
    let mut tampered = lease_a.lease.signing_bytes();
    tampered[0] ^= 0xFF;
    assert!(verify(lease_alg, &lease_pk, &tampered, &lease_a.lease.signature).is_err());

    // Signed blob URLs serve the exact weight bytes.
    let first = &lease_a.units[0];
    let downloaded = client_a.download_blob(&first.weights_url).await.unwrap();
    let want = plans
        .iter()
        .find(|p| p.unit.id == first.unit.id)
        .unwrap()
        .weights
        .to_bf16_bytes();
    assert_eq!(downloaded, want);

    // A uploads every unit; down_proj (d0) gets a bad-signature piece first.
    let mut bad = plans
        .iter()
        .find(|p| p.unit.id == d0)
        .unwrap()
        .piece
        .clone();
    bad.signature = sign(kp_c.alg, &kp_c.secret_key, &bad.signing_bytes()).unwrap();
    bad.header.key_id = key_id(kp_c.alg, &kp_c.public_key);
    let resp = client_a
        .upload_piece(&d0, &token_a, &lease_a.lease.lease_id, &bad)
        .await
        .unwrap();
    assert!(!resp.accepted);
    assert_eq!(resp.status, "rejected");

    let mut heartbeat_done = false;
    for (i, plan) in plans.iter().enumerate() {
        if plan.unit.id == d0 {
            continue;
        }
        let resp = client_a
            .upload_piece(
                &plan.unit.id,
                &token_a,
                &lease_a.lease.lease_id,
                &plan.piece,
            )
            .await
            .unwrap();
        assert!(
            resp.accepted,
            "unit {} rejected: {:?}",
            plan.unit.id, resp.message
        );
        if i == 5 && !heartbeat_done {
            heartbeat_done = true;
            client_a
                .heartbeat(
                    &lease_a.lease.lease_id,
                    &HeartbeatRequest {
                        worker_id: worker_a.clone(),
                        session_token: token_a.clone(),
                        progress: 0.4,
                        processed_units: 6,
                    },
                )
                .await
                .unwrap();
        }
    }

    // Worker B leases the remaining redundancy targets.
    let lease_b = client_b
        .lease_units(&LeaseRequest {
            worker_id: worker_b.clone(),
            session_token: token_b.clone(),
            max_units: 20,
            max_bpw: Bpw::new(4.0).unwrap(),
            caps: worker_caps(),
        })
        .await
        .unwrap();
    let leased_by_b: Vec<UnitId> = lease_b.lease.unit_ids.clone();
    assert!(leased_by_b.contains(&canary_id));
    assert!(leased_by_b.contains(&d0));
    assert!(leased_by_b.len() >= 13);

    // B uploads a corrupted canary piece: structurally valid, wrong codes.
    let mut corrupt = plans
        .iter()
        .find(|p| p.unit.id == canary_id)
        .unwrap()
        .piece
        .clone();
    let first = corrupt.codes[0];
    corrupt.codes[0] = if first == 0 { 1 } else { first - 1 };
    corrupt.recompute_digests();
    sign_piece(&mut corrupt, &kid_b, &kp_b);
    let resp = client_b
        .upload_piece(&canary_id, &token_b, &lease_b.lease.lease_id, &corrupt)
        .await
        .unwrap();
    assert!(!resp.accepted);
    assert_eq!(resp.status, "canary-mismatch");

    // B uploads corroborating copies of every other unit A already covered.
    let d0_plan = plans.iter().find(|p| p.unit.id == d0).unwrap();
    let mut d0_b = d0_plan.piece.clone();
    sign_piece(&mut d0_b, &kid_b, &kp_b);
    let resp = client_b
        .upload_piece(&d0, &token_b, &lease_b.lease.lease_id, &d0_b)
        .await
        .unwrap();
    assert!(resp.accepted, "{:?}", resp.message);
    for plan in &plans {
        if plan.unit.id == d0 || plan.unit.id == canary_id {
            continue;
        }
        let mut copy = plan.piece.clone();
        sign_piece(&mut copy, &kid_b, &kp_b);
        let resp = client_b
            .upload_piece(&plan.unit.id, &token_b, &lease_b.lease.lease_id, &copy)
            .await
            .unwrap();
        assert!(resp.accepted, "{}: {:?}", plan.unit.id, resp.message);
    }

    // B re-leases (rejection released the canary assignment) and seals it.
    let lease_b2 = client_b
        .lease_units(&LeaseRequest {
            worker_id: worker_b.clone(),
            session_token: token_b.clone(),
            max_units: 20,
            max_bpw: Bpw::new(4.0).unwrap(),
            caps: worker_caps(),
        })
        .await
        .unwrap();
    assert!(lease_b2.lease.unit_ids.contains(&canary_id));
    let canary_plan = plans.iter().find(|p| p.unit.id == canary_id).unwrap();
    let mut canary_b = canary_plan.piece.clone();
    sign_piece(&mut canary_b, &kid_b, &kp_b);
    let resp = client_b
        .upload_piece(&canary_id, &token_b, &lease_b2.lease.lease_id, &canary_b)
        .await
        .unwrap();
    assert!(resp.accepted, "{:?}", resp.message);

    // A re-leases for the d0 redundancy copy.
    let lease_a2 = client_a
        .lease_units(&LeaseRequest {
            worker_id: worker_a.clone(),
            session_token: token_a.clone(),
            max_units: 20,
            max_bpw: Bpw::new(4.0).unwrap(),
            caps: worker_caps(),
        })
        .await
        .unwrap();
    assert!(lease_a2.lease.unit_ids.contains(&d0));
    let mut d0_a = d0_plan.piece.clone();
    sign_piece(&mut d0_a, &kid_a, &kp_a);
    let resp = client_a
        .upload_piece(&d0, &token_a, &lease_a2.lease.lease_id, &d0_a)
        .await
        .unwrap();
    assert!(resp.accepted, "{:?}", resp.message);

    // Publish and audit the release.
    let info = client_a.publish_release(&job_id).await.unwrap();
    let att = &info.attestation;
    verify(
        att.release_alg,
        &att.release_public_key,
        &attestation_message(att),
        &att.release_signature,
    )
    .unwrap();
    let mut bad_msg = attestation_message(att);
    let last = bad_msg.len() - 1;
    bad_msg[last] ^= 0x01;
    assert!(
        verify(
            att.release_alg,
            &att.release_public_key,
            &bad_msg,
            &att.release_signature
        )
        .is_err()
    );
    verify(
        att.root_alg,
        &att.root_public_key,
        &certificate_message(
            att.release_alg,
            &att.release_public_key,
            &att.release_key_id,
            &att.merkle_root,
        ),
        &att.root_certificate_signature,
    )
    .unwrap();

    // Manifest endpoint matches the attested digest and parses to the DTO.
    let manifest_bytes = client_a
        .download_blob(&format!("/api/jobs/{job_id}/manifest.json"))
        .await
        .unwrap();
    assert_eq!(
        sha256_hex(&manifest_bytes),
        hex::encode(&att.manifest_sha256)
    );
    let manifest: Manifest = serde_json::from_slice(&manifest_bytes).unwrap();
    assert_eq!(manifest, info.manifest);
    // 15 units pack into 7 (layer, tensor, row-range) groups.
    assert_eq!(manifest.units.len(), 7);
    assert_eq!(manifest.merkle_root, att.merkle_root);

    // Every shard downloads, matches its digest, and starts with the magic.
    assert!(!manifest.shards.is_empty());
    for shard in &manifest.shards {
        let bytes = client_a
            .download_blob(&format!("/api/jobs/{job_id}/shards/{}", shard.file))
            .await
            .unwrap();
        assert_eq!(bytes.len() as u64, shard.byte_length);
        assert_eq!(sha256_hex(&bytes), hex::encode(shard.sha256));
        assert_eq!(&bytes[..8], b"LATSHRD1");
        let disk = std::fs::read(
            store_dir
                .join("objects")
                .join("releases")
                .join(job_id.as_str())
                .join("shards")
                .join(&shard.file),
        )
        .unwrap();
        assert_eq!(disk, bytes);
    }

    // Width selection picks the best variant within budget.
    for budget in [1.5f32, 2.0, 4.0] {
        let selected = manifest.select(Bpw::new(budget).unwrap()).unwrap();
        // One selected variant per manifest unit (packed group).
        assert_eq!(selected.units.len(), manifest.units.len());
        assert!(selected.shard_bytes > 0);
    }

    // Publishing again is idempotent.
    let info2 = client_a.publish_release(&job_id).await.unwrap();
    assert_eq!(info2.manifest, info.manifest);
    assert_eq!(info2.attestation.release_signature, att.release_signature);
    assert_eq!(info2.attestation.merkle_root, att.merkle_root);

    // Progress reports completion with a non-empty leaderboard.
    let progress = client_a.job_progress(&job_id).await.unwrap();
    assert_eq!(progress.status, JobStatus::Completed);
    assert_eq!(progress.verified_units, 15);
    assert!(progress.release.is_some());
    assert!(!progress.leaderboard.is_empty());

    // Static endpoints and OpenAPI document respond.
    let openapi = client_a.openapi_document().await.unwrap();
    assert_eq!(openapi["openapi"], "3.1.0");
    assert!(client_a.download_blob("/metrics").await.is_ok());
    assert!(client_a.download_blob("/dashboard").await.is_ok());

    // Restart: identity, release state, and shards all survive.
    shutdown_tx.send(()).unwrap();
    handle.await.unwrap().unwrap();

    let listener2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr2 = listener2.local_addr().unwrap();
    let base2 = format!("http://{addr2}");
    let (tx2, rx2) = tokio::sync::oneshot::channel::<()>();
    let config2 = ServerConfig {
        bind_addr: addr2,
        database_url: format!("sqlite:{}", db_path.display()),
        store_dir: store_dir.clone(),
        public_base_url: Some(base2.clone()),
        blob_url_secret: [7u8; 32].to_vec(),
        ..Default::default()
    };
    let coordinator2 = Coordinator::new(config2).await.unwrap();
    let handle2 = tokio::spawn(coordinator2.serve_with_shutdown(listener2, async move {
        let _ = rx2.await;
    }));
    let client2 = Client::new(&base2).unwrap();
    for _ in 0..100 {
        if client2.download_blob("/dashboard").await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let key_raw2 = client2.download_blob("/api/server-key").await.unwrap();
    let key_doc2: serde_json::Value = serde_json::from_slice(&key_raw2).unwrap();
    assert_eq!(key_doc2, key_doc);
    let progress2 = client2.job_progress(&job_id).await.unwrap();
    assert_eq!(progress2.status, JobStatus::Completed);
    assert!(progress2.release.is_some());
    assert_eq!(progress2.release.unwrap().manifest, info.manifest);

    tx2.send(()).unwrap();
    handle2.await.unwrap().unwrap();
    let _ = std::fs::remove_dir_all(&root);
}
