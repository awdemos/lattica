//! HTTP Range support for blob downloads: 206 slices, open/suffix ranges,
//! 416 responses, `accept-ranges` advertisement, and Range requests through
//! signed blob URLs without any auth header.

use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use lattica_core::Bpw;
use lattica_crypto::{KeyPair, generate_keypair, hmac_sha256, sign};
use lattica_proto::{
    Client, ProtoError, RegisterWorkerRequest, VerifyChallengeRequest, WorkerCaps,
};
use lattica_server::{Coordinator, ServerConfig};

fn worker_caps() -> WorkerCaps {
    WorkerCaps {
        backend: "cpu".into(),
        memory_bytes: 16 << 30,
        max_bpw: Bpw::new(4.0).unwrap(),
        features: Vec::new(),
    }
}

struct Harness {
    base: String,
    token: String,
    blob_key: String,
    blob: Vec<u8>,
    shutdown: tokio::sync::oneshot::Sender<()>,
}

async fn harness() -> Harness {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root: PathBuf = std::env::temp_dir().join(format!("lattica-range-{stamp}"));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}");

    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
    let config = ServerConfig {
        bind_addr: addr,
        database_url: format!("sqlite:{}", root.join("lattica.db").display()),
        store_dir: root.join("store"),
        public_base_url: Some(base.clone()),
        blob_url_secret: [7u8; 32].to_vec(),
        ..Default::default()
    };
    let coordinator = Coordinator::new(config).await.unwrap();
    tokio::spawn(coordinator.serve_with_shutdown(listener, async move {
        let _ = shutdown_rx.await;
    }));

    let probe = Client::new(&base).unwrap();
    for _ in 0..100 {
        if probe.download_blob("/dashboard").await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    // One registered worker so we can upload with a session bearer.
    let kp: KeyPair = generate_keypair(lattica_core::AlgorithmId::MlDsa65).unwrap();
    let reg = probe
        .register_worker(&RegisterWorkerRequest {
            public_key: kp.public_key.clone(),
            sig_alg: kp.alg,
            label: Some("range-test".into()),
            caps: worker_caps(),
        })
        .await
        .unwrap();
    let signature = sign(kp.alg, &kp.secret_key, &reg.challenge).unwrap();
    let session = probe
        .verify_challenge(&VerifyChallengeRequest {
            worker_id: reg.worker_id.clone(),
            challenge_id: reg.challenge_id,
            signature,
        })
        .await
        .unwrap();
    let worker_client = Client::new(&base)
        .unwrap()
        .with_bearer_token(&session.session_token);

    let blob: Vec<u8> = (0..64u32).map(|i| (i % 251) as u8).collect();
    let blob_key = lattica_core::sha256_hex(&blob);
    worker_client
        .upload_blob(&blob_key, blob.clone())
        .await
        .unwrap();

    Harness {
        base,
        token: session.session_token,
        blob_key,
        blob,
        shutdown: shutdown_tx,
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        let shutdown = std::mem::replace(&mut self.shutdown, tokio::sync::oneshot::channel().0);
        let _ = shutdown.send(());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn blob_range_requests() {
    let h = harness().await;
    let client = Client::new(&h.base).unwrap().with_bearer_token(&h.token);
    let path = format!("/api/blobs/{}", h.blob_key);
    let blob = h.blob.clone();

    // Inclusive middle range returns exactly that slice (206).
    let got = client.download_blob_range(&path, 10, 19).await.unwrap();
    assert_eq!(got, blob[10..=19].to_vec());

    // Open-ended range returns the tail.
    let got = client
        .download_blob_range(&path, 56, 1_000_000)
        .await
        .unwrap();
    assert_eq!(got, blob[56..].to_vec());

    // Unsatisfiable range maps to a 416 api error.
    let err = client
        .download_blob_range(&path, 999, 1000)
        .await
        .expect_err("416 expected");
    match err {
        ProtoError::Api { status, .. } => assert_eq!(status, 416),
        other => panic!("unexpected error {other:?}"),
    }

    // Plain download still works.
    let got = client.download_blob(&path).await.unwrap();
    assert_eq!(got, blob);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn blob_range_via_signed_url_without_auth() {
    let h = harness().await;
    // Sign manually with the same HMAC over "key:expires" (test holds the
    // blob_url_secret), then fetch with a bearer-less client.
    let expires = std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64
        + 3600;
    let mac = hmac_sha256(&[7u8; 32], format!("{}:{expires}", h.blob_key).as_bytes());
    let url = format!(
        "{}/api/blobs/{}?expires={expires}&sig={}",
        h.base,
        h.blob_key,
        hex::encode(mac)
    );
    let anon = Client::new(&h.base).unwrap();
    let got = anon.download_blob_range(&url, 0, 7).await.unwrap();
    assert_eq!(got, h.blob[..8].to_vec());
}
