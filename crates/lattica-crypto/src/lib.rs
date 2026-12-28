//! Lattica crypto crate.
//!
//! Post-quantum and hybrid cryptographic services for the Lattica
//! distributed quantization pipeline:
//!
//! - signature and KEM key management with an algorithm allowlist
//!   ([`sign`], [`kem`]),
//! - ML-KEM-768 based wrapping of AEAD data-encryption keys ([`kem`]),
//! - hybrid TLS 1.3 pinned to X25519MLKEM768 ([`tls`]),
//! - HMAC-SHA256 ([`mac`]).
//!
//! Nothing in this crate panics on malformed key material, signatures, or
//! ciphertexts; all failures surface as [`CryptoError`].

pub mod error;
pub mod kem;
pub mod mac;
pub mod sign;
pub mod tls;

pub use error::CryptoError;
pub use kem::{
    WrappedKey, decrypt_with_dek, encrypt_with_dek, generate_ml_kem_keypair, unwrap_aead_key,
    wrap_aead_key,
};
pub use mac::hmac_sha256;
pub use sign::{
    KeyAllowlist, KeyPair, generate_keypair, key_id, public_key_from_secret, sign, verify,
    verify_with_allowlist,
};
pub use tls::{
    assert_hybrid_negotiated, hybrid_provider, hybrid_tls_client_config, hybrid_tls_server_config,
    is_hybrid_group, negotiated_group_name,
};
