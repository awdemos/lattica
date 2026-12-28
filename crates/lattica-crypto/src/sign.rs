//! Signature and KEM key management: keypair generation, deterministic
//! signing, verification, algorithm allowlisting, and key identifiers.
//!
//! # Composite scheme layout
//!
//! `CompositeEd25519MlDsa65` concatenates the two schemes with fixed halves:
//!
//! - secret key: `ed25519_seed (32 bytes) || ml_dsa65_seed (32 bytes)`
//! - public key: `ed25519_vk (32 bytes) || ml_dsa65_pk (1952 bytes)`
//! - signature:  `ed25519_sig (64 bytes) || ml_dsa65_sig (3309 bytes)`
//!
//! Verification checks both halves; either failure rejects the signature.

use std::collections::HashSet;

use ed25519_dalek::{
    Signature as EdSignature, SigningKey as EdSigningKey, VerifyingKey as EdVerifyingKey,
};
use lattica_core::AlgorithmId;
use ml_dsa::{
    Generate, KeyExport, KeyInit, Keypair, MlDsa65, MlDsa87, Signer, SigningKey, Verifier,
};

use slh_dsa::{Shake128f, SigningKey as SlhSigningKey, VerifyingKey as SlhVerifyingKey};

use crate::error::CryptoError;
use crate::kem::generate_ml_kem_keypair;

/// Size of an ML-DSA-65 public key in bytes.
const ML_DSA65_PK_LEN: usize = 1952;
/// Size of an ML-DSA-65 signature in bytes.
const ML_DSA65_SIG_LEN: usize = 3309;
/// Size of an ML-DSA-87 public key in bytes.
const ML_DSA87_PK_LEN: usize = 2592;
/// Size of an ML-DSA-87 signature in bytes.
const ML_DSA87_SIG_LEN: usize = 4627;
/// Size of an SLH-DSA-SHAKE-128f public key in bytes.
const SLH_SHAKE128F_PK_LEN: usize = 32;
/// Size of an SLH-DSA-SHAKE-128f signature in bytes.
const SLH_SHAKE128F_SIG_LEN: usize = 17088;
/// Size of an Ed25519 public key in bytes.
const ED25519_PK_LEN: usize = 32;
/// Size of an Ed25519 signature in bytes.
const ED25519_SIG_LEN: usize = 64;

/// A generated keypair with its algorithm tag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyPair {
    pub alg: AlgorithmId,
    pub public_key: Vec<u8>,
    pub secret_key: Vec<u8>,
}

/// Policy control over which algorithms may sign and which have been retired.
///
/// The default allowlist is the Lattica baseline: ML-DSA-65, ML-DSA-87,
/// SLH-DSA-SHAKE-128f, Ed25519, and Composite Ed25519+ML-DSA-65.
/// ML-KEM-768 is a KEM, not a signature scheme, and is not on it.
#[derive(Debug, Clone)]
pub struct KeyAllowlist {
    allowed: HashSet<AlgorithmId>,
    retired: HashSet<AlgorithmId>,
}

impl KeyAllowlist {
    /// Empty allowlist: nothing is allowed and nothing is retired.
    pub fn new() -> Self {
        Self::default_empty()
    }

    fn default_empty() -> Self {
        Self {
            allowed: HashSet::new(),
            retired: HashSet::new(),
        }
    }

    /// Allow an algorithm. Also removes it from the retired set if present.
    pub fn allow(&mut self, alg: AlgorithmId) {
        self.allowed.insert(alg);
        self.retired.remove(&alg);
    }

    /// Retire an algorithm: `check` will report [`CryptoError::AlgorithmDisabled`]
    /// even if the algorithm is still in the allowed set.
    pub fn retire(&mut self, alg: AlgorithmId) {
        self.retired.insert(alg);
    }

    /// Check whether `alg` may currently sign.
    pub fn check(&self, alg: AlgorithmId) -> Result<(), CryptoError> {
        if self.retired.contains(&alg) {
            return Err(CryptoError::AlgorithmDisabled(alg));
        }
        if self.allowed.contains(&alg) {
            Ok(())
        } else {
            Err(CryptoError::AlgorithmNotAllowed(alg))
        }
    }
}

impl Default for KeyAllowlist {
    fn default() -> Self {
        let mut me = Self::default_empty();
        me.allow(AlgorithmId::MlDsa65);
        me.allow(AlgorithmId::MlDsa87);
        me.allow(AlgorithmId::SlhDsaShake128f);
        me.allow(AlgorithmId::Ed25519);
        me.allow(AlgorithmId::CompositeEd25519MlDsa65);
        me
    }
}

/// Stable identifier for a public key: BLAKE3 over the algorithm name, a
/// zero separator byte, and the key bytes, hex-encoded. The algorithm is
/// mixed in so distinct algorithms over equal key bytes cannot collide.
pub fn key_id(alg: AlgorithmId, public_key: &[u8]) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(alg.as_str().as_bytes());
    hasher.update(&[0u8]);
    hasher.update(public_key);
    hasher.finalize().to_hex().to_string()
}

/// Generate a keypair for `alg`. ML-KEM-768 produces a KEM keypair whose
/// `public_key`/`secret_key` are the encapsulation key and decapsulation seed.
pub fn generate_keypair(alg: AlgorithmId) -> Result<KeyPair, CryptoError> {
    match alg {
        AlgorithmId::MlDsa65 => {
            let sk = SigningKey::<MlDsa65>::generate();
            let seed: ml_dsa::Seed = sk.to_bytes();
            Ok(KeyPair {
                alg,
                public_key: sk.verifying_key().encode().as_slice().to_vec(),
                secret_key: seed.as_slice().to_vec(),
            })
        }
        AlgorithmId::MlDsa87 => {
            let sk = SigningKey::<MlDsa87>::generate();
            let seed: ml_dsa::Seed = sk.to_bytes();
            Ok(KeyPair {
                alg,
                public_key: sk.verifying_key().encode().as_slice().to_vec(),
                secret_key: seed.as_slice().to_vec(),
            })
        }
        AlgorithmId::SlhDsaShake128f => {
            let mut rng = rand_core::UnwrapErr(getrandom::SysRng);
            let sk = SlhSigningKey::<Shake128f>::new(&mut rng);
            Ok(KeyPair {
                alg,
                public_key: sk.verifying_key().to_bytes().to_vec(),
                secret_key: sk.to_vec(),
            })
        }
        AlgorithmId::Ed25519 => {
            let mut seed = [0u8; 32];
            getrandom::fill(&mut seed)
                .map_err(|e| CryptoError::Random(format!("getrandom failed: {e}")))?;
            let sk = EdSigningKey::from_bytes(&seed);
            Ok(KeyPair {
                alg,
                public_key: sk.verifying_key().to_bytes().to_vec(),
                secret_key: seed.to_vec(),
            })
        }
        AlgorithmId::CompositeEd25519MlDsa65 => {
            let mut seed = [0u8; 32];
            getrandom::fill(&mut seed)
                .map_err(|e| CryptoError::Random(format!("getrandom failed: {e}")))?;
            let ed_sk = EdSigningKey::from_bytes(&seed);
            let ml_sk = SigningKey::<MlDsa65>::generate();
            let ml_seed: ml_dsa::Seed = ml_sk.to_bytes();
            let mut secret_key = Vec::with_capacity(64);
            secret_key.extend_from_slice(&seed);
            secret_key.extend_from_slice(ml_seed.as_slice());
            let mut public_key = Vec::with_capacity(ED25519_PK_LEN + ML_DSA65_PK_LEN);
            public_key.extend_from_slice(&ed_sk.verifying_key().to_bytes());
            public_key.extend_from_slice(ml_sk.verifying_key().encode().as_slice());
            Ok(KeyPair {
                alg,
                public_key,
                secret_key,
            })
        }
        AlgorithmId::MlKem768 => generate_ml_kem_keypair(),
    }
}

/// Derive a public key from secret key material for `alg`.
pub fn public_key_from_secret(alg: AlgorithmId, secret_key: &[u8]) -> Result<Vec<u8>, CryptoError> {
    match alg {
        AlgorithmId::MlDsa65 => {
            let sk = ml_dsa65_sk(secret_key)?;
            Ok(sk.verifying_key().encode().as_slice().to_vec())
        }
        AlgorithmId::MlDsa87 => {
            let sk = ml_dsa87_sk(secret_key)?;
            Ok(sk.verifying_key().encode().as_slice().to_vec())
        }
        AlgorithmId::SlhDsaShake128f => {
            let sk = SlhSigningKey::<Shake128f>::try_from(secret_key).map_err(|_| {
                CryptoError::bad_encoding("SLH-DSA-SHAKE-128f secret key", "invalid bytes")
            })?;
            Ok(sk.verifying_key().to_bytes().to_vec())
        }
        AlgorithmId::Ed25519 => {
            if secret_key.len() != ED25519_PK_LEN {
                return Err(CryptoError::invalid_len(
                    "Ed25519 secret key",
                    ED25519_PK_LEN,
                    secret_key.len(),
                ));
            }
            let mut seed = [0u8; 32];
            seed.copy_from_slice(secret_key);
            Ok(EdSigningKey::from_bytes(&seed)
                .verifying_key()
                .to_bytes()
                .to_vec())
        }
        AlgorithmId::CompositeEd25519MlDsa65 => {
            if secret_key.len() != 64 {
                return Err(CryptoError::invalid_len(
                    "composite secret key",
                    64,
                    secret_key.len(),
                ));
            }
            let mut ed_seed = [0u8; 32];
            ed_seed.copy_from_slice(&secret_key[..32]);
            let ed_vk = EdSigningKey::from_bytes(&ed_seed).verifying_key();
            let ml_sk = ml_dsa65_sk(&secret_key[32..])?;
            let mut pk = Vec::with_capacity(ED25519_PK_LEN + ML_DSA65_PK_LEN);
            pk.extend_from_slice(&ed_vk.to_bytes());
            pk.extend_from_slice(ml_sk.verifying_key().encode().as_slice());
            Ok(pk)
        }
        AlgorithmId::MlKem768 => Err(CryptoError::UnsupportedAlgorithm(alg)),
    }
}

fn ml_dsa65_sk(secret_key: &[u8]) -> Result<SigningKey<MlDsa65>, CryptoError> {
    if secret_key.len() != 32 {
        return Err(CryptoError::invalid_len(
            "ML-DSA-65 seed",
            32,
            secret_key.len(),
        ));
    }
    SigningKey::<MlDsa65>::new_from_slice(secret_key)
        .map_err(|_| CryptoError::bad_encoding("ML-DSA-65 seed", "invalid"))
}

fn ml_dsa87_sk(secret_key: &[u8]) -> Result<SigningKey<MlDsa87>, CryptoError> {
    if secret_key.len() != 32 {
        return Err(CryptoError::invalid_len(
            "ML-DSA-87 seed",
            32,
            secret_key.len(),
        ));
    }
    SigningKey::<MlDsa87>::new_from_slice(secret_key)
        .map_err(|_| CryptoError::bad_encoding("ML-DSA-87 seed", "invalid"))
}

fn ml_dsa65_vk(public_key: &[u8]) -> Result<ml_dsa::VerifyingKey<MlDsa65>, CryptoError> {
    if public_key.len() != ML_DSA65_PK_LEN {
        return Err(CryptoError::invalid_len(
            "ML-DSA-65 public key",
            ML_DSA65_PK_LEN,
            public_key.len(),
        ));
    }
    ml_dsa::VerifyingKey::<MlDsa65>::new_from_slice(public_key)
        .map_err(|_| CryptoError::bad_encoding("ML-DSA-65 public key", "invalid bytes"))
}

fn ml_dsa87_vk(public_key: &[u8]) -> Result<ml_dsa::VerifyingKey<MlDsa87>, CryptoError> {
    if public_key.len() != ML_DSA87_PK_LEN {
        return Err(CryptoError::invalid_len(
            "ML-DSA-87 public key",
            ML_DSA87_PK_LEN,
            public_key.len(),
        ));
    }
    ml_dsa::VerifyingKey::<MlDsa87>::new_from_slice(public_key)
        .map_err(|_| CryptoError::bad_encoding("ML-DSA-87 public key", "invalid bytes"))
}

/// Sign `message` under `alg` with the given secret key. ML-DSA signing is
/// deterministic (RFC 9881 style hedged-free signing per the ml-dsa crate's
/// `Signer::sign`).
pub fn sign(alg: AlgorithmId, secret_key: &[u8], message: &[u8]) -> Result<Vec<u8>, CryptoError> {
    match alg {
        AlgorithmId::MlDsa65 => {
            let sk = ml_dsa65_sk(secret_key)?;
            let sig = sk.sign(message);
            Ok(sig.encode().as_slice().to_vec())
        }
        AlgorithmId::MlDsa87 => {
            let sk = ml_dsa87_sk(secret_key)?;
            let sig = sk.sign(message);
            Ok(sig.encode().as_slice().to_vec())
        }
        AlgorithmId::SlhDsaShake128f => {
            let sk = SlhSigningKey::<Shake128f>::try_from(secret_key).map_err(|_| {
                CryptoError::bad_encoding("SLH-DSA-SHAKE-128f secret key", "invalid bytes")
            })?;
            let sig = sk.sign(message);
            Ok(sig.to_bytes().to_vec())
        }
        AlgorithmId::Ed25519 => {
            if secret_key.len() != 32 {
                return Err(CryptoError::invalid_len(
                    "Ed25519 secret key",
                    32,
                    secret_key.len(),
                ));
            }
            let mut seed = [0u8; 32];
            seed.copy_from_slice(secret_key);
            Ok(EdSigningKey::from_bytes(&seed)
                .sign(message)
                .to_bytes()
                .to_vec())
        }
        AlgorithmId::CompositeEd25519MlDsa65 => {
            if secret_key.len() != 64 {
                return Err(CryptoError::invalid_len(
                    "composite secret key",
                    64,
                    secret_key.len(),
                ));
            }
            let mut ed_seed = [0u8; 32];
            ed_seed.copy_from_slice(&secret_key[..32]);
            let ed_sig = EdSigningKey::from_bytes(&ed_seed).sign(message);
            let ml_sig = ml_dsa65_sk(&secret_key[32..])?.sign(message);
            let mut out = Vec::with_capacity(ED25519_SIG_LEN + ML_DSA65_SIG_LEN);
            out.extend_from_slice(&ed_sig.to_bytes());
            out.extend_from_slice(ml_sig.encode().as_slice());
            Ok(out)
        }
        AlgorithmId::MlKem768 => Err(CryptoError::UnsupportedAlgorithm(alg)),
    }
}

/// Verify a signature under `alg`. Returns `Ok(())` only when the signature
/// is valid; malformed keys or signatures yield `Err`, never a panic.
pub fn verify(
    alg: AlgorithmId,
    public_key: &[u8],
    message: &[u8],
    signature: &[u8],
) -> Result<(), CryptoError> {
    match alg {
        AlgorithmId::MlDsa65 => {
            let vk = ml_dsa65_vk(public_key)?;
            verify_ml_dsa65_sig(&vk, message, signature)
        }
        AlgorithmId::MlDsa87 => {
            let vk = ml_dsa87_vk(public_key)?;
            verify_ml_dsa87_sig(&vk, message, signature)
        }
        AlgorithmId::SlhDsaShake128f => {
            if public_key.len() != SLH_SHAKE128F_PK_LEN {
                return Err(CryptoError::invalid_len(
                    "SLH-DSA-SHAKE-128f public key",
                    SLH_SHAKE128F_PK_LEN,
                    public_key.len(),
                ));
            }
            let vk = SlhVerifyingKey::<Shake128f>::try_from(public_key).map_err(|_| {
                CryptoError::bad_encoding("SLH-DSA-SHAKE-128f public key", "invalid bytes")
            })?;
            if signature.len() != SLH_SHAKE128F_SIG_LEN {
                return Err(CryptoError::invalid_len(
                    "SLH-DSA-SHAKE-128f signature",
                    SLH_SHAKE128F_SIG_LEN,
                    signature.len(),
                ));
            }
            let sig = slh_dsa::Signature::<Shake128f>::try_from(signature).map_err(|_| {
                CryptoError::bad_encoding("SLH-DSA-SHAKE-128f signature", "invalid bytes")
            })?;
            vk.verify(message, &sig)
                .map_err(|e| CryptoError::Verification(format!("SLH-DSA: {e}")))?;
            Ok(())
        }
        AlgorithmId::Ed25519 => {
            if public_key.len() != ED25519_PK_LEN {
                return Err(CryptoError::invalid_len(
                    "Ed25519 public key",
                    ED25519_PK_LEN,
                    public_key.len(),
                ));
            }
            if signature.len() != ED25519_SIG_LEN {
                return Err(CryptoError::invalid_len(
                    "Ed25519 signature",
                    ED25519_SIG_LEN,
                    signature.len(),
                ));
            }
            let mut vk_bytes = [0u8; 32];
            vk_bytes.copy_from_slice(public_key);
            let vk = EdVerifyingKey::from_bytes(&vk_bytes)
                .map_err(|_| CryptoError::bad_encoding("Ed25519 public key", "invalid point"))?;
            let mut sig_bytes = [0u8; 64];
            sig_bytes.copy_from_slice(signature);
            let sig = EdSignature::from_bytes(&sig_bytes);
            vk.verify_strict(message, &sig)
                .map_err(|e| CryptoError::Verification(format!("Ed25519: {e}")))
        }
        AlgorithmId::CompositeEd25519MlDsa65 => {
            if public_key.len() != ED25519_PK_LEN + ML_DSA65_PK_LEN {
                return Err(CryptoError::invalid_len(
                    "composite public key",
                    ED25519_PK_LEN + ML_DSA65_PK_LEN,
                    public_key.len(),
                ));
            }
            if signature.len() != ED25519_SIG_LEN + ML_DSA65_SIG_LEN {
                return Err(CryptoError::invalid_len(
                    "composite signature",
                    ED25519_SIG_LEN + ML_DSA65_SIG_LEN,
                    signature.len(),
                ));
            }
            let mut ed_vk_bytes = [0u8; 32];
            ed_vk_bytes.copy_from_slice(&public_key[..32]);
            let ed_vk = EdVerifyingKey::from_bytes(&ed_vk_bytes).map_err(|_| {
                CryptoError::bad_encoding("composite Ed25519 half", "invalid point")
            })?;
            let ml_vk = ml_dsa65_vk(&public_key[32..])?;
            let mut ed_sig_bytes = [0u8; 64];
            ed_sig_bytes.copy_from_slice(&signature[..64]);
            let ed_sig = EdSignature::from_bytes(&ed_sig_bytes);
            ed_vk
                .verify_strict(message, &ed_sig)
                .map_err(|e| CryptoError::Verification(format!("composite Ed25519 half: {e}")))?;
            verify_ml_dsa65_sig(&ml_vk, message, &signature[64..])
        }
        AlgorithmId::MlKem768 => Err(CryptoError::UnsupportedAlgorithm(alg)),
    }
}

fn verify_ml_dsa65_sig(
    vk: &ml_dsa::VerifyingKey<MlDsa65>,
    message: &[u8],
    signature: &[u8],
) -> Result<(), CryptoError> {
    if signature.len() != ML_DSA65_SIG_LEN {
        return Err(CryptoError::invalid_len(
            "ML-DSA-65 signature",
            ML_DSA65_SIG_LEN,
            signature.len(),
        ));
    }
    let sig = <ml_dsa::Signature<MlDsa65>>::decode(
        &signature
            .try_into()
            .map_err(|_| CryptoError::bad_encoding("ML-DSA-65 signature", "invalid bytes"))?,
    )
    .ok_or_else(|| CryptoError::bad_encoding("ML-DSA-65 signature", "invalid encoding"))?;
    vk.verify(message, &sig)
        .map_err(|e| CryptoError::Verification(format!("ML-DSA-65: {e}")))
}

fn verify_ml_dsa87_sig(
    vk: &ml_dsa::VerifyingKey<MlDsa87>,
    message: &[u8],
    signature: &[u8],
) -> Result<(), CryptoError> {
    if signature.len() != ML_DSA87_SIG_LEN {
        return Err(CryptoError::invalid_len(
            "ML-DSA-87 signature",
            ML_DSA87_SIG_LEN,
            signature.len(),
        ));
    }
    let sig = <ml_dsa::Signature<MlDsa87>>::decode(
        &signature
            .try_into()
            .map_err(|_| CryptoError::bad_encoding("ML-DSA-87 signature", "invalid bytes"))?,
    )
    .ok_or_else(|| CryptoError::bad_encoding("ML-DSA-87 signature", "invalid encoding"))?;
    vk.verify(message, &sig)
        .map_err(|e| CryptoError::Verification(format!("ML-DSA-87: {e}")))
}

/// Verify under an explicit [`KeyAllowlist`]: retired algorithms are
/// rejected with `AlgorithmDisabled`, unlisted ones with `AlgorithmNotAllowed`,
/// then the signature itself is checked.
pub fn verify_with_allowlist(
    allowlist: &KeyAllowlist,
    alg: AlgorithmId,
    public_key: &[u8],
    message: &[u8],
    signature: &[u8],
) -> Result<(), CryptoError> {
    allowlist.check(alg)?;
    verify(alg, public_key, message, signature)
}

#[cfg(test)]
mod tests {
    use lattica_core::AlgorithmId;

    use super::*;

    const SIG_ALGS: [AlgorithmId; 5] = [
        AlgorithmId::MlDsa65,
        AlgorithmId::MlDsa87,
        AlgorithmId::SlhDsaShake128f,
        AlgorithmId::Ed25519,
        AlgorithmId::CompositeEd25519MlDsa65,
    ];

    #[test]
    fn sign_verify_roundtrip_all_signature_algs() {
        let msg = b"lattica quantization checkpoint 42";
        for alg in SIG_ALGS {
            let kp = generate_keypair(alg).unwrap();
            let sig = sign(alg, &kp.secret_key, msg).unwrap();
            verify(alg, &kp.public_key, msg, &sig).unwrap_or_else(|e| panic!("{alg:?}: {e}"));
            let mut bad = msg.to_vec();
            bad[0] ^= 1;
            assert!(
                verify(alg, &kp.public_key, &bad, &sig).is_err(),
                "{alg:?} bad msg"
            );
            let mut bad_sig = sig.clone();
            bad_sig[0] ^= 1;
            assert!(
                verify(alg, &kp.public_key, msg, &bad_sig).is_err(),
                "{alg:?} bad sig"
            );
        }
    }

    #[test]
    fn public_key_from_secret_matches() {
        for alg in SIG_ALGS {
            let kp = generate_keypair(alg).unwrap();
            let derived = public_key_from_secret(alg, &kp.secret_key).unwrap();
            assert_eq!(derived, kp.public_key, "{alg:?}");
        }
    }

    #[test]
    fn ml_dsa_signing_is_deterministic() {
        for alg in [AlgorithmId::MlDsa65, AlgorithmId::MlDsa87] {
            let kp = generate_keypair(alg).unwrap();
            let s1 = sign(alg, &kp.secret_key, b"determinism").unwrap();
            let s2 = sign(alg, &kp.secret_key, b"determinism").unwrap();
            assert_eq!(s1, s2, "{alg:?} not deterministic");
        }
    }

    #[test]
    fn bad_lengths_error_not_panic() {
        for alg in SIG_ALGS {
            assert!(sign(alg, &[], b"m").is_err(), "{alg:?} empty sk");
            assert!(sign(alg, &[0u8; 13], b"m").is_err(), "{alg:?} short sk");
            assert!(
                verify(alg, &[], b"m", &[0u8; 3]).is_err(),
                "{alg:?} empty pk"
            );
            assert!(
                verify(alg, &[0u8; 5], b"m", &[0u8; 3]).is_err(),
                "{alg:?} junk pk"
            );
            assert!(
                public_key_from_secret(alg, &[0u8; 1]).is_err(),
                "{alg:?} short sk to pk"
            );
        }
        assert!(sign(AlgorithmId::MlKem768, &[], b"m").is_err());
        assert!(verify(AlgorithmId::MlKem768, &[], b"m", &[]).is_err());
        assert!(public_key_from_secret(AlgorithmId::MlKem768, &[]).is_err());
    }

    #[test]
    fn key_id_stable_and_distinct() {
        let pk = b"same bytes".to_vec();
        let a = key_id(AlgorithmId::MlDsa65, &pk);
        assert_eq!(a, key_id(AlgorithmId::MlDsa65, &pk));
        assert_ne!(a, key_id(AlgorithmId::MlDsa87, &pk));
        assert_ne!(a, key_id(AlgorithmId::Ed25519, &pk));
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn allowlist_default_policy() {
        let al = KeyAllowlist::default();
        for alg in SIG_ALGS {
            assert!(
                al.check(alg).is_ok(),
                "{alg:?} should be allowed by default"
            );
        }
        assert!(matches!(
            al.check(AlgorithmId::MlKem768),
            Err(CryptoError::AlgorithmNotAllowed(AlgorithmId::MlKem768))
        ));
        let mut al = KeyAllowlist::new();
        assert!(matches!(
            al.check(AlgorithmId::MlDsa65),
            Err(CryptoError::AlgorithmNotAllowed(_))
        ));
        al.allow(AlgorithmId::MlDsa65);
        assert!(al.check(AlgorithmId::MlDsa65).is_ok());
        al.retire(AlgorithmId::MlDsa65);
        assert!(matches!(
            al.check(AlgorithmId::MlDsa65),
            Err(CryptoError::AlgorithmDisabled(AlgorithmId::MlDsa65))
        ));
        // allow() un-retires.
        al.allow(AlgorithmId::MlDsa65);
        assert!(al.check(AlgorithmId::MlDsa65).is_ok());
    }

    #[test]
    fn verify_with_allowlist_blocks_retired() {
        let kp = generate_keypair(AlgorithmId::MlDsa65).unwrap();
        let sig = sign(AlgorithmId::MlDsa65, &kp.secret_key, b"m").unwrap();
        let mut al = KeyAllowlist::default();
        al.retire(AlgorithmId::MlDsa65);
        assert!(matches!(
            verify_with_allowlist(&al, AlgorithmId::MlDsa65, &kp.public_key, b"m", &sig),
            Err(CryptoError::AlgorithmDisabled(AlgorithmId::MlDsa65))
        ));
        let al2 = KeyAllowlist::default();
        verify_with_allowlist(&al2, AlgorithmId::MlDsa65, &kp.public_key, b"m", &sig).unwrap();
    }

    #[test]
    fn kem_keypair_dispatch() {
        let kp = generate_keypair(AlgorithmId::MlKem768).unwrap();
        assert_eq!(kp.alg, AlgorithmId::MlKem768);
        assert_eq!(kp.secret_key.len(), 64);
        assert_eq!(kp.public_key.len(), 1184);
    }
}
