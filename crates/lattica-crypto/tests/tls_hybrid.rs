//! End-to-end hybrid TLS handshake over a duplex pipe: a real rustls client
//! and server must negotiate X25519MLKEM768 and exchange bytes.

use lattica_crypto::tls::{
    assert_hybrid_negotiated, hybrid_tls_client_config, hybrid_tls_server_config,
    negotiated_group_name,
};
use rustls::NamedGroup;
use rustls::pki_types::{PrivateKeyDer, ServerName};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio_rustls::client::TlsStream;

fn self_signed() -> (
    rustls::pki_types::CertificateDer<'static>,
    PrivateKeyDer<'static>,
) {
    let certified = rcgen::generate_simple_self_signed(vec!["localhost".to_string()]).unwrap();
    (
        rustls::pki_types::CertificateDer::from(certified.cert.der().to_vec()),
        PrivateKeyDer::Pkcs8(certified.key_pair.serialize_der().into()),
    )
}

#[tokio::test]
async fn hybrid_handshake_negotiates_mlkem768() {
    let (cert, key) = self_signed();

    let server_cfg = hybrid_tls_server_config(vec![cert.clone()], key).unwrap();
    let client_cfg = hybrid_tls_client_config(vec![cert]).unwrap();

    let (client_io, server_io) = tokio::io::duplex(1 << 20);

    let server = tokio::spawn(async move {
        let acceptor = tokio_rustls::TlsAcceptor::from(server_cfg);
        let mut rw = acceptor.accept(server_io).await.unwrap();
        let mut buf = [0u8; 5];
        rw.read_exact(&mut buf).await.unwrap();
        assert_eq!(&buf, b"ping\n");
        rw.write_all(b"pong\n").await.unwrap();
        rw.flush().await.unwrap();
        let group = rw
            .get_ref()
            .1
            .negotiated_key_exchange_group()
            .map(|g| g.name());
        assert_eq!(group, Some(NamedGroup::X25519MLKEM768));
    });

    let client = tokio::spawn(async move {
        let connector = tokio_rustls::client::TlsConnector::from(client_cfg);
        let name = ServerName::try_from("localhost").unwrap();
        let mut rw: TlsStream<tokio::io::DuplexStream> =
            connector.connect(name, client_io).await.unwrap();
        rw.write_all(b"ping\n").await.unwrap();
        rw.flush().await.unwrap();
        let mut buf = [0u8; 5];
        rw.read_exact(&mut buf).await.unwrap();
        assert_eq!(&buf, b"pong\n");
        let group = negotiated_group_name(rw.get_ref().1);
        assert_eq!(group, Some(NamedGroup::X25519MLKEM768));
        assert!(assert_hybrid_negotiated(group).is_ok());
    });

    server.await.unwrap();
    client.await.unwrap();
}
