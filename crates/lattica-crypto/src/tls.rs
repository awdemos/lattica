//! Hybrid post-quantum TLS: rustls configured so that the only key
//! exchange group offered is X25519MLKEM768, and helpers to assert a
//! connection actually negotiated it.

use std::sync::Arc;

use rustls::crypto::SupportedKxGroup;
use rustls::crypto::aws_lc_rs;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::{ClientConfig, NamedGroup, RootCertStore, ServerConfig};

pub use rustls;
pub use rustls_pki_types;

use crate::error::CryptoError;

/// A [`rustls::CryptoProvider`] based on aws-lc-rs whose only supported
/// key-exchange group is X25519MLKEM768.
pub fn hybrid_provider() -> Result<Arc<rustls::crypto::CryptoProvider>, CryptoError> {
    let mut provider = aws_lc_rs::default_provider();
    provider.kx_groups = vec![aws_lc_rs::kx_group::X25519MLKEM768];
    if !provider
        .kx_groups
        .iter()
        .any(|g| g.name() == NamedGroup::X25519MLKEM768)
    {
        return Err(CryptoError::Tls(
            "aws-lc-rs provider lacks X25519MLKEM768".to_string(),
        ));
    }
    Ok(Arc::new(provider))
}

/// Client config pinned to the hybrid provider and TLS 1.3, trusting only
/// `extra_roots`.
pub fn hybrid_tls_client_config(
    extra_roots: Vec<CertificateDer<'static>>,
) -> Result<Arc<ClientConfig>, CryptoError> {
    let mut roots = RootCertStore::empty();
    for cert in extra_roots {
        roots
            .add(cert)
            .map_err(|e| CryptoError::Tls(format!("failed to add root certificate: {e}")))?;
    }
    let config = ClientConfig::builder_with_provider(hybrid_provider()?)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| CryptoError::Tls(e.to_string()))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(Arc::new(config))
}

/// Server config pinned to the hybrid provider and TLS 1.3, no client auth.
pub fn hybrid_tls_server_config(
    certs: Vec<CertificateDer<'static>>,
    key: PrivateKeyDer<'static>,
) -> Result<Arc<ServerConfig>, CryptoError> {
    if certs.is_empty() {
        return Err(CryptoError::Tls(
            "server config requires certificates".to_string(),
        ));
    }
    let config = ServerConfig::builder_with_provider(hybrid_provider()?)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| CryptoError::Tls(e.to_string()))?
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .map_err(|e| CryptoError::Tls(format!("failed to build server config: {e}")))?;
    Ok(Arc::new(config))
}

/// True when the key-exchange group is the hybrid X25519MLKEM768 group.
pub fn is_hybrid_group(group: &dyn SupportedKxGroup) -> bool {
    group.name() == NamedGroup::X25519MLKEM768
}

/// Accept only a negotiated X25519MLKEM768 group; anything else (including
/// no group at all) is an error.
pub fn assert_hybrid_negotiated(group: Option<NamedGroup>) -> Result<(), CryptoError> {
    match group {
        Some(NamedGroup::X25519MLKEM768) => Ok(()),
        other => Err(CryptoError::Tls(format!(
            "hybrid TLS required X25519MLKEM768 but negotiated {other:?}"
        ))),
    }
}

/// The key-exchange group a client connection negotiated, if any.
pub fn negotiated_group_name(conn: &rustls::ClientConnection) -> Option<NamedGroup> {
    conn.negotiated_key_exchange_group().map(|g| g.name())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assert_hybrid_group_policy() {
        assert!(assert_hybrid_negotiated(Some(NamedGroup::X25519MLKEM768)).is_ok());
        assert!(assert_hybrid_negotiated(Some(NamedGroup::X25519)).is_err());
        assert!(assert_hybrid_negotiated(None).is_err());
    }
}
