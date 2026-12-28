use std::sync::Arc;
use std::time::Duration;

use lattica_worker::{WorkerConfig, preflight_tls_policy};
use rustls::ServerConfig;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use tokio::net::TcpListener;
use tokio_rustls::TlsAcceptor;

fn test_cert() -> (CertificateDer<'static>, PrivateKeyDer<'static>) {
    let certified = rcgen::generate_simple_self_signed(vec!["localhost".to_owned()])
        .expect("self signed certificate");
    (
        CertificateDer::from(certified.cert.der().to_vec()),
        PrivateKeyDer::Pkcs8(certified.key_pair.serialize_der().into()),
    )
}

async fn spawn_tls_server(
    config: Arc<ServerConfig>,
    accepts: usize,
) -> (u16, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind tls listener");
    let port = listener.local_addr().expect("local addr").port();
    let acceptor = TlsAcceptor::from(config);
    let handle = tokio::spawn(async move {
        for _ in 0..accepts {
            let Ok(Ok((stream, _))) =
                tokio::time::timeout(Duration::from_secs(5), listener.accept()).await
            else {
                break;
            };
            let acceptor = acceptor.clone();
            tokio::spawn(async move {
                if let Ok(Ok(tls)) =
                    tokio::time::timeout(Duration::from_secs(5), acceptor.accept(stream)).await
                {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    drop(tls);
                }
            });
        }
    });
    (port, handle)
}

fn base_config(port: u16, cert_der: &[u8]) -> WorkerConfig {
    WorkerConfig {
        coordinator_url: format!("https://localhost:{port}"),
        ca_cert_der: Some(cert_der.to_vec()),
        ..Default::default()
    }
}

#[tokio::test]
async fn worker_refuses_x25519_only_and_accepts_hybrid_tls() {
    let (cert, key) = test_cert();
    let cert_bytes = cert.to_vec();

    let mut classical_provider = rustls::crypto::aws_lc_rs::default_provider();
    classical_provider.kx_groups = vec![rustls::crypto::aws_lc_rs::kx_group::X25519];
    let classical_server = ServerConfig::builder_with_provider(Arc::new(classical_provider))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .expect("tls13")
        .with_no_client_auth()
        .with_single_cert(vec![cert.clone()], key.clone_key())
        .expect("classical server config");
    let (port, server_task) = spawn_tls_server(Arc::new(classical_server), 2).await;

    let strict = base_config(port, &cert_bytes);
    let strict_result = preflight_tls_policy(&strict).await;
    assert!(
        strict_result.is_err(),
        "strict worker must reject X25519-only TLS: {strict_result:?}"
    );

    let mut relaxed = base_config(port, &cert_bytes);
    relaxed.allow_non_hybrid_tls = true;
    preflight_tls_policy(&relaxed)
        .await
        .expect("debug override accepts X25519");
    let _ = server_task.await;

    let hybrid_cfg = lattica_crypto::hybrid_tls_server_config(
        vec![CertificateDer::from(cert_bytes.clone())],
        key.clone_key(),
    )
    .expect("hybrid server config");
    let (hybrid_port, hybrid_task) = spawn_tls_server(hybrid_cfg, 1).await;
    let mut hybrid_worker = base_config(hybrid_port, &cert_bytes);
    hybrid_worker.coordinator_url = format!("https://localhost:{hybrid_port}");
    preflight_tls_policy(&hybrid_worker)
        .await
        .expect("strict worker accepts X25519MLKEM768");
    let _ = hybrid_task.await;
}
