//! ML-KEM-768 key encapsulation plus AEAD wrapping of symmetric DEKs.
//!
//! The wrap protocol is:
//!
//! 1. Encapsulate against the recipient's ML-KEM-768 public key to obtain a
//!    shared secret and its encapsulation.
//! 2. Derive a wrapping key as `SHA-256("lattica/ml-kem-768/aead-wrap/v1" ||
//!    shared_secret)`.
//! 3. AEAD-encrypt the 32-byte DEK under that wrapping key with the supplied
//!    AAD and a fresh random nonce.
//!
//! Unwrapping reverses the steps: decapsulate, re-derive the wrapping key,
//! and AEAD-decrypt.

use lattica_core::{AeadAlgorithm, AlgorithmId};
use ml_kem::kem::{Decapsulate, Encapsulate, Kem, KeyExport, KeyInit};
use ml_kem::{DecapsulationKey, EncapsulationKey, MlKem768};

use crate::error::CryptoError;
use crate::sign::KeyPair;

/// Domain-separation tag mixed into the wrap-key derivation.
const WRAP_KDF_TAG: &[u8] = b"lattica/ml-kem-768/aead-wrap/v1";

/// A DEK sealed to an ML-KEM-768 recipient, with the AEAD parameters needed
/// to open it again.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WrappedKey {
    pub kem_alg: AlgorithmId,
    pub aead_alg: AeadAlgorithm,
    pub ciphertext: Vec<u8>,
    pub encapsulated_key: Vec<u8>,
    pub nonce: Vec<u8>,
}

fn random_bytes(n: usize) -> Result<Vec<u8>, CryptoError> {
    let mut buf = vec![0u8; n];
    getrandom::fill(&mut buf).map_err(|e| CryptoError::Random(format!("getrandom failed: {e}")))?;
    Ok(buf)
}

/// Generate a fresh ML-KEM-768 keypair. `secret_key` is the 64-byte
/// decapsulation seed; `public_key` is the encapsulation key.
pub fn generate_ml_kem_keypair() -> Result<KeyPair, CryptoError> {
    let (dk, ek) = MlKem768::generate_keypair();
    let seed: ml_kem::Seed = dk.to_bytes();
    Ok(KeyPair {
        alg: AlgorithmId::MlKem768,
        public_key: ek.to_bytes().as_slice().to_vec(),
        secret_key: seed.as_slice().to_vec(),
    })
}

fn derive_wrap_key(shared_key: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(WRAP_KDF_TAG);
    h.update(shared_key);
    h.finalize().into()
}

fn nonce_len(alg: AeadAlgorithm) -> usize {
    match alg {
        AeadAlgorithm::XChaCha20Poly1305 => 24,
        AeadAlgorithm::Aes256Gcm => 12,
    }
}

/// Shared AEAD primitive. AES-GCM output is ciphertext||16-byte tag with the
/// tag trailing; XChaCha20-Poly1305 likewise appends its 16-byte tag.
pub(crate) fn aead_encrypt(
    alg: AeadAlgorithm,
    key: &[u8; 32],
    nonce: &[u8],
    data: &[u8],
    aad: &[u8],
) -> Result<Vec<u8>, CryptoError> {
    match alg {
        AeadAlgorithm::XChaCha20Poly1305 => {
            use chacha20poly1305::aead::{Aead as _, Payload};
            let cipher = chacha20poly1305::XChaCha20Poly1305::new(
                &chacha20poly1305::Key::try_from(key.as_slice())
                    .map_err(|_| CryptoError::bad_encoding("chacha20 key", "wrong length"))?,
            );
            let n = chacha20poly1305::XNonce::try_from(nonce)
                .map_err(|_| CryptoError::bad_encoding("chacha20 nonce", "wrong length"))?;
            cipher
                .encrypt(&n, Payload { msg: data, aad })
                .map_err(|e| CryptoError::Aead(e.to_string()))
        }
        AeadAlgorithm::Aes256Gcm => {
            use aes_gcm::aead::generic_array::GenericArray;
            use aes_gcm::aead::{Aead as AeadGcm, KeyInit as _, Payload as GcmPayload};
            let cipher = aes_gcm::Aes256Gcm::new(GenericArray::<u8, _>::from_slice(key));
            let n = GenericArray::<u8, _>::from_slice(nonce);
            cipher
                .encrypt(n, GcmPayload { msg: data, aad })
                .map_err(|e| CryptoError::Aead(e.to_string()))
        }
    }
}

pub(crate) fn aead_decrypt(
    alg: AeadAlgorithm,
    key: &[u8; 32],
    nonce: &[u8],
    data: &[u8],
    aad: &[u8],
) -> Result<Vec<u8>, CryptoError> {
    match alg {
        AeadAlgorithm::XChaCha20Poly1305 => {
            use chacha20poly1305::aead::{Aead as _, Payload};
            let cipher = chacha20poly1305::XChaCha20Poly1305::new(
                &chacha20poly1305::Key::try_from(key.as_slice())
                    .map_err(|_| CryptoError::bad_encoding("chacha20 key", "wrong length"))?,
            );
            let n = chacha20poly1305::XNonce::try_from(nonce)
                .map_err(|_| CryptoError::bad_encoding("chacha20 nonce", "wrong length"))?;
            cipher
                .decrypt(&n, Payload { msg: data, aad })
                .map_err(|e| CryptoError::Aead(e.to_string()))
        }
        AeadAlgorithm::Aes256Gcm => {
            use aes_gcm::aead::generic_array::GenericArray;
            use aes_gcm::aead::{Aead as AeadGcm, KeyInit as _, Payload as GcmPayload};
            if nonce.len() != 12 {
                return Err(CryptoError::invalid_len("AES-GCM nonce", 12, nonce.len()));
            }
            let cipher = aes_gcm::Aes256Gcm::new(GenericArray::<u8, _>::from_slice(key));
            let n = GenericArray::<u8, _>::from_slice(nonce);
            cipher
                .decrypt(n, GcmPayload { msg: data, aad })
                .map_err(|e| CryptoError::Aead(e.to_string()))
        }
    }
}

/// Seal a 32-byte DEK to a recipient ML-KEM-768 public key under `aead_alg`,
/// binding `aad` into the AEAD authentication.
pub fn wrap_aead_key(
    recipient_pk: &[u8],
    dek: &[u8; 32],
    aad: &[u8],
    aead_alg: AeadAlgorithm,
) -> Result<WrappedKey, CryptoError> {
    let ek_bytes: ml_kem::kem::Key<EncapsulationKey<MlKem768>> = recipient_pk
        .try_into()
        .map_err(|_| CryptoError::invalid_len("ML-KEM-768 public key", 1184, recipient_pk.len()))?;
    let ek = EncapsulationKey::<MlKem768>::new(&ek_bytes)
        .map_err(|_| CryptoError::bad_encoding("ML-KEM-768 public key", "failed validation"))?;
    let (ct_kem, shared_key) = ek.encapsulate();
    let wrap_key = derive_wrap_key(shared_key.as_slice());
    let nonce = random_bytes(nonce_len(aead_alg))?;
    let ciphertext = aead_encrypt(aead_alg, &wrap_key, &nonce, dek, aad)?;
    Ok(WrappedKey {
        kem_alg: AlgorithmId::MlKem768,
        aead_alg,
        ciphertext,
        encapsulated_key: ct_kem.as_slice().to_vec(),
        nonce,
    })
}

/// Recover the DEK from a [`WrappedKey`] using the recipient secret key
/// (the 64-byte decapsulation seed) and the AAD used at wrap time.
pub fn unwrap_aead_key(
    recipient_sk: &[u8],
    wrapped: &WrappedKey,
    aad: &[u8],
) -> Result<[u8; 32], CryptoError> {
    if wrapped.kem_alg != AlgorithmId::MlKem768 {
        return Err(CryptoError::UnsupportedAlgorithm(wrapped.kem_alg));
    }
    if recipient_sk.len() != 64 {
        return Err(CryptoError::invalid_len(
            "ML-KEM-768 secret key",
            64,
            recipient_sk.len(),
        ));
    }
    let seed: ml_kem::Seed = recipient_sk
        .try_into()
        .map_err(|_| CryptoError::invalid_len("ML-KEM-768 secret key", 64, recipient_sk.len()))?;
    let dk = DecapsulationKey::<MlKem768>::new(&seed);
    let ct_bytes: ml_kem::kem::Ciphertext<MlKem768> = wrapped
        .encapsulated_key
        .as_slice()
        .try_into()
        .map_err(|_| {
            CryptoError::invalid_len(
                "ML-KEM-768 encapsulated key",
                1088,
                wrapped.encapsulated_key.len(),
            )
        })?;
    let shared_key = dk.decapsulate(&ct_bytes);
    let wrap_key = derive_wrap_key(shared_key.as_slice());
    let plain = aead_decrypt(
        wrapped.aead_alg,
        &wrap_key,
        &wrapped.nonce,
        &wrapped.ciphertext,
        aad,
    )?;
    if plain.len() != 32 {
        return Err(CryptoError::invalid_len("wrapped DEK", 32, plain.len()));
    }
    let mut dek = [0u8; 32];
    dek.copy_from_slice(&plain);
    Ok(dek)
}

/// Encrypt `plaintext` directly under a DEK (no KEM involved), returning
/// `(ciphertext_with_trailing_tag, nonce)`.
pub fn encrypt_with_dek(
    dek: &[u8; 32],
    plaintext: &[u8],
    aad: &[u8],
    aead_alg: AeadAlgorithm,
) -> Result<(Vec<u8>, Vec<u8>), CryptoError> {
    let nonce = random_bytes(nonce_len(aead_alg))?;
    let ciphertext = aead_encrypt(aead_alg, dek, &nonce, plaintext, aad)?;
    Ok((ciphertext, nonce))
}

/// Decrypt the output of [`encrypt_with_dek`].
pub fn decrypt_with_dek(
    dek: &[u8; 32],
    ciphertext: &[u8],
    nonce: &[u8],
    aad: &[u8],
    aead_alg: AeadAlgorithm,
) -> Result<Vec<u8>, CryptoError> {
    aead_decrypt(aead_alg, dek, nonce, ciphertext, aad)
}

#[cfg(test)]
mod tests {
    use lattica_core::AeadAlgorithm;
    use lattica_core::AlgorithmId;

    use super::*;

    #[test]
    fn kem_keypair_sizes_and_roundtrip() {
        let kp = generate_ml_kem_keypair().unwrap();
        assert_eq!(kp.alg, AlgorithmId::MlKem768);
        assert_eq!(kp.secret_key.len(), 64);
        // ML-KEM-768 encapsulation key is 1184 bytes, ciphertext 1088.
        assert_eq!(kp.public_key.len(), 1184);
        let wrapped = wrap_aead_key(
            &kp.public_key,
            b"0123456789abcdef0123456789abcdef",
            b"context",
            AeadAlgorithm::XChaCha20Poly1305,
        )
        .unwrap();
        let dek = unwrap_aead_key(&kp.secret_key, &wrapped, b"context").unwrap();
        assert_eq!(&dek, b"0123456789abcdef0123456789abcdef");
    }

    #[test]
    fn wrap_unwrap_roundtrip_both_aeads() {
        for alg in [AeadAlgorithm::XChaCha20Poly1305, AeadAlgorithm::Aes256Gcm] {
            let kp = generate_ml_kem_keypair().unwrap();
            let dek = [7u8; 32];
            let wrapped = wrap_aead_key(&kp.public_key, &dek, b"aad", alg).unwrap();
            assert_eq!(wrapped.kem_alg, AlgorithmId::MlKem768);
            assert_eq!(wrapped.aead_alg, alg);
            assert_eq!(
                wrapped.nonce.len(),
                if alg == AeadAlgorithm::Aes256Gcm {
                    12
                } else {
                    24
                }
            );
            let out = unwrap_aead_key(&kp.secret_key, &wrapped, b"aad").unwrap();
            assert_eq!(out, dek);
        }
    }

    #[test]
    fn wrap_wrong_aad_fails() {
        let kp = generate_ml_kem_keypair().unwrap();
        let wrapped =
            wrap_aead_key(&kp.public_key, &[3u8; 32], b"aad", AeadAlgorithm::Aes256Gcm).unwrap();
        assert!(unwrap_aead_key(&kp.secret_key, &wrapped, b"wrong").is_err());
    }

    #[test]
    fn wrap_wrong_recipient_fails() {
        let kp1 = generate_ml_kem_keypair().unwrap();
        let kp2 = generate_ml_kem_keypair().unwrap();
        let wrapped = wrap_aead_key(
            &kp1.public_key,
            &[4u8; 32],
            b"",
            AeadAlgorithm::XChaCha20Poly1305,
        )
        .unwrap();
        assert!(unwrap_aead_key(&kp2.secret_key, &wrapped, b"").is_err());
    }

    #[test]
    fn bad_key_lengths_error_not_panic() {
        let wrapped = WrappedKey {
            kem_alg: AlgorithmId::MlKem768,
            aead_alg: AeadAlgorithm::Aes256Gcm,
            ciphertext: vec![0; 48],
            encapsulated_key: vec![0; 1088],
            nonce: vec![0; 12],
        };
        assert!(unwrap_aead_key(&[0u8; 7], &wrapped, b"").is_err());
        assert!(unwrap_aead_key(&[0u8; 64], &wrapped, b"").is_err());
    }

    #[test]
    fn encrypt_decrypt_with_dek_roundtrip() {
        let dek = [9u8; 32];
        for alg in [AeadAlgorithm::XChaCha20Poly1305, AeadAlgorithm::Aes256Gcm] {
            let (ct, nonce) = encrypt_with_dek(&dek, b"secret payload", b"aad", alg).unwrap();
            let pt = decrypt_with_dek(&dek, &ct, &nonce, b"aad", alg).unwrap();
            assert_eq!(pt, b"secret payload");
            assert!(decrypt_with_dek(&dek, &ct, &nonce, b"wrong", alg).is_err());
        }
    }

    #[test]
    fn wrapped_key_serde_roundtrip() {
        let kp = generate_ml_kem_keypair().unwrap();
        let wrapped = wrap_aead_key(
            &kp.public_key,
            &[5u8; 32],
            b"ctx",
            AeadAlgorithm::XChaCha20Poly1305,
        )
        .unwrap();
        let json = serde_json::to_string(&wrapped).unwrap();
        let back: WrappedKey = serde_json::from_str(&json).unwrap();
        assert_eq!(wrapped, back);
    }
}
