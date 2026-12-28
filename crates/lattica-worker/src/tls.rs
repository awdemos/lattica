//! Coordinator URL policy and TLS preflight: loopback-only plain HTTP, and
//! hybrid X25519MLKEM768 TLS 1.3 for HTTPS with a real pre-handshake.

use std::net::IpAddr;
use std::sync::{Arc, Once};

use rustls::ClientConfig;
use rustls::pki_types::{CertificateDer, ServerName};
use tokio::net::TcpStream;

use crate::config::{WorkerConfig, WorkerError};

/// reqwest is built with `rustls-tls-manual-roots-no-provider`, so a rustls
/// crypto provider must be installed process-wide before any reqwest client
/// is constructed. Safe to call repeatedly.
pub(crate) fn ensure_crypto_provider() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    });
}

fn parse_coordinator_url(config: &WorkerConfig) -> Result<reqwest::Url, WorkerError> {
    reqwest::Url::parse(config.coordinator_url.trim()).map_err(|e| {
        WorkerError::TlsPolicy(format!(
            "invalid coordinator url {:?}: {e}",
            config.coordinator_url
        ))
    })
}

fn is_loopback_host(host: &str) -> bool {
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

fn check_http_policy(config: &WorkerConfig, url: &reqwest::Url) -> Result<(), WorkerError> {
    let host = url
        .host_str()
        .ok_or_else(|| WorkerError::TlsPolicy("coordinator url has no host".to_owned()))?;
    if !config.allow_insecure_loopback {
        return Err(WorkerError::TlsPolicy(format!(
            "plain HTTP coordinator {host} requires allow_insecure_loopback"
        )));
    }
    if !is_loopback_host(host) {
        return Err(WorkerError::TlsPolicy(format!(
            "plain HTTP coordinator host {host} is not a loopback address"
        )));
    }
    Ok(())
}

fn collect_roots(config: &WorkerConfig) -> Result<Vec<CertificateDer<'static>>, WorkerError> {
    let native = rustls_native_certs::load_native_certs();
    if !native.errors.is_empty() {
        tracing::warn!(
            errors = native.errors.len(),
            "some native root certificates could not be loaded"
        );
    }
    let mut certs = native.certs;
    if let Some(der) = &config.ca_cert_der {
        certs.push(CertificateDer::from(der.clone()));
    }
    if certs.is_empty() {
        return Err(WorkerError::TlsPolicy(
            "no root certificates available for HTTPS preflight".to_owned(),
        ));
    }
    Ok(certs)
}

/// Client config for the coordinator: hybrid-pinned unless
/// `allow_non_hybrid_tls` is set, in which case the default aws-lc-rs
/// provider key exchange groups are used so non-hybrid servers work.
fn https_client_config(config: &WorkerConfig) -> Result<Arc<ClientConfig>, WorkerError> {
    let roots = collect_roots(config)?;
    if config.allow_non_hybrid_tls {
        let mut root_store = rustls::RootCertStore::empty();
        for cert in roots {
            root_store.add(cert).map_err(|e| {
                WorkerError::TlsPolicy(format!("failed to add root certificate: {e}"))
            })?;
        }
        let cfg = ClientConfig::builder_with_provider(Arc::new(
            rustls::crypto::aws_lc_rs::default_provider(),
        ))
        .with_safe_default_protocol_versions()
        .map_err(|e| WorkerError::TlsPolicy(e.to_string()))?
        .with_root_certificates(root_store)
        .with_no_client_auth();
        Ok(Arc::new(cfg))
    } else {
        Ok(lattica_crypto::hybrid_tls_client_config(roots)?)
    }
}

fn server_name(host: &str) -> Result<ServerName<'static>, WorkerError> {
    if let Ok(ip) = host.parse::<IpAddr>() {
        Ok(ServerName::from(ip))
    } else {
        ServerName::try_from(host.to_owned())
            .map_err(|e| WorkerError::TlsPolicy(format!("invalid server name {host}: {e}")))
    }
}

/// Enforce the coordinator URL policy before any worker network traffic.
///
/// - `http` requires `allow_insecure_loopback` and a loopback host.
/// - `https` performs a real `tokio-rustls` handshake to host:port with the
///   configured roots and asserts the negotiated key exchange group is
///   X25519MLKEM768 unless `allow_non_hybrid_tls` is set.
/// - Any other scheme is rejected.
pub async fn preflight_tls_policy(config: &WorkerConfig) -> Result<(), WorkerError> {
    let url = parse_coordinator_url(config)?;
    match url.scheme() {
        "http" => check_http_policy(config, &url),
        "https" => {
            let host = url
                .host_str()
                .ok_or_else(|| WorkerError::TlsPolicy("coordinator url has no host".to_owned()))?
                .to_owned();
            let port = url
                .port_or_known_default()
                .ok_or_else(|| WorkerError::TlsPolicy("coordinator url has no port".to_owned()))?;
            let tls = https_client_config(config)?;
            let name = server_name(&host)?;
            let tcp = TcpStream::connect((host.as_str(), port))
                .await
                .map_err(|e| {
                    WorkerError::TlsPolicy(format!("connect to {host}:{port} failed: {e}"))
                })?;
            let connector = tokio_rustls::TlsConnector::from(Arc::clone(&tls));
            let stream = connector.connect(name, tcp).await.map_err(|e| {
                WorkerError::TlsPolicy(format!("TLS handshake with {host}:{port} failed: {e}"))
            })?;
            let group = lattica_crypto::negotiated_group_name(stream.get_ref().1);
            if config.allow_non_hybrid_tls {
                tracing::info!(
                    group = ?group,
                    "TLS preflight passed without hybrid group enforcement"
                );
            } else {
                lattica_crypto::assert_hybrid_negotiated(group)?;
            }
            Ok(())
        }
        other => Err(WorkerError::TlsPolicy(format!(
            "unsupported coordinator URL scheme {other:?}"
        ))),
    }
}

/// Redirect policy for coordinator traffic: at most 5 hops, never downgrade
/// from an https hop to plaintext http, and only ever follow http/https.
pub(crate) fn allow_worker_redirect(previous: &[reqwest::Url], next: &reqwest::Url) -> bool {
    if previous.len() >= 5 {
        return false;
    }
    match next.scheme() {
        "http" => !previous.iter().any(|u| u.scheme() == "https"),
        "https" => true,
        _ => false,
    }
}

fn worker_redirect_policy() -> reqwest::redirect::Policy {
    reqwest::redirect::Policy::custom(|attempt| {
        if allow_worker_redirect(attempt.previous(), attempt.url()) {
            attempt.follow()
        } else {
            attempt.stop()
        }
    })
}

/// Build the reqwest client used for all coordinator traffic. HTTPS clients
/// are preconfigured with the same rustls config used for preflight so the
/// real HTTP traffic negotiates the same hybrid PQ TLS 1.3.
pub async fn build_http_client(config: &WorkerConfig) -> Result<reqwest::Client, WorkerError> {
    ensure_crypto_provider();
    let url = parse_coordinator_url(config)?;
    match url.scheme() {
        "http" => {
            check_http_policy(config, &url)?;
            Ok(reqwest::Client::builder()
                .redirect(worker_redirect_policy())
                .build()?)
        }
        "https" => {
            let tls = https_client_config(config)?;
            Ok(reqwest::Client::builder()
                .redirect(worker_redirect_policy())
                .use_preconfigured_tls((*tls).clone())
                .build()?)
        }
        other => Err(WorkerError::TlsPolicy(format!(
            "unsupported coordinator URL scheme {other:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn url(s: &str) -> reqwest::Url {
        reqwest::Url::parse(s).expect("parse url")
    }

    #[test]
    fn refuses_https_to_http_downgrade() {
        let previous = vec![url("https://coordinator.example/blob")];
        assert!(!allow_worker_redirect(
            &previous,
            &url("http://coordinator.example/blob")
        ));
    }

    #[test]
    fn allows_https_to_https() {
        let previous = vec![url("https://coordinator.example/a")];
        assert!(allow_worker_redirect(
            &previous,
            &url("https://coordinator.example/b")
        ));
    }

    #[test]
    fn refuses_http_after_any_earlier_https_hop() {
        let previous = vec![
            url("https://coordinator.example/a"),
            url("http://mirror.example/b"),
        ];
        assert!(!allow_worker_redirect(
            &previous,
            &url("http://mirror.example/c")
        ));
    }

    #[test]
    fn refuses_more_than_five_hops() {
        let previous: Vec<reqwest::Url> = (0..5).map(|_| url("http://127.0.0.1/a")).collect();
        assert!(!allow_worker_redirect(
            &previous,
            &url("http://127.0.0.1/b")
        ));
    }

    #[test]
    fn allows_http_loopback_chain() {
        let previous = vec![url("http://127.0.0.1:8080/api")];
        assert!(allow_worker_redirect(
            &previous,
            &url("http://127.0.0.1:8080/api/next")
        ));
    }

    #[test]
    fn refuses_non_http_schemes() {
        let previous = vec![url("http://127.0.0.1/a")];
        assert!(!allow_worker_redirect(&previous, &url("ftp://127.0.0.1/b")));
        assert!(!allow_worker_redirect(
            &previous,
            &url("file:///etc/passwd")
        ));
    }

    #[tokio::test]
    async fn blocked_redirect_surfaces_3xx_instead_of_following() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let server = tokio::spawn(async move {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            let mut buf = [0u8; 4096];
            let _ = socket.read(&mut buf).await;
            let body = "blocked";
            let resp = format!(
                "HTTP/1.1 302 Found\r\nlocation: ftp://{addr}/target\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = socket.write_all(resp.as_bytes()).await;
            let _ = socket.shutdown().await;
        });
        let config = WorkerConfig {
            coordinator_url: format!("http://{addr}"),
            allow_insecure_loopback: true,
            ..Default::default()
        };
        let client = build_http_client(&config).await.expect("client");
        // The policy refuses the ftp target, so the client must receive the
        // 302 itself rather than erroring while chasing an unfollowable hop.
        let resp = client
            .get(format!("http://{addr}/start"))
            .send()
            .await
            .expect("send");
        assert_eq!(resp.status().as_u16(), 302);
        server.await.expect("server task");
    }
}
