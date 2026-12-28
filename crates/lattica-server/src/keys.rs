use std::path::Path;

use lattica_core::AlgorithmId;
use lattica_crypto::{KeyPair, generate_keypair, key_id, public_key_from_secret};
use serde::{Deserialize, Serialize};

use crate::error::{Result, ServerError};

/// A keypair in its on-disk JSON representation.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredKeyPair {
    alg: AlgorithmId,
    public_key: Vec<u8>,
    secret_key: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredKeys {
    lease: StoredKeyPair,
    release: StoredKeyPair,
    root: StoredKeyPair,
}

/// The coordinator's three signing identities:
///
/// - `lease`: ML-DSA-65, signs leases and revocation lists.
/// - `release`: ML-DSA-87, signs release attestations.
/// - `root`: SLH-DSA-SHAKE-128f, the offline-style root that certifies the
///   release key against a manifest Merkle root.
#[derive(Debug, Clone)]
pub struct ServerKeys {
    pub lease: KeyPair,
    pub release: KeyPair,
    pub root: KeyPair,
    pub lease_key_id: String,
    pub release_key_id: String,
    pub root_key_id: String,
}

impl ServerKeys {
    /// Load keys from `<store_dir>/keys.json` or generate them.
    ///
    /// When `release_secret` or `release_root_secret` are supplied they seed
    /// the release and root keypairs deterministically; otherwise fresh
    /// keypairs are generated. The file is written with mode 0600 via an
    /// atomic temp-file rename so restarts keep stable key ids.
    pub fn load_or_create(
        store_dir: &Path,
        release_secret: Option<&[u8]>,
        root_secret: Option<&[u8]>,
    ) -> Result<Self> {
        let path = store_dir.join("keys.json");
        let keys = if path.exists() {
            let raw = std::fs::read(&path)?;
            let stored: StoredKeys = serde_json::from_slice(&raw)
                .map_err(|e| ServerError::Config(format!("keys.json is corrupt: {e}")))?;
            StoredKeys {
                lease: stored.lease,
                release: stored.release,
                root: stored.root,
            }
        } else {
            let lease = generate_keypair(AlgorithmId::MlDsa65)?;
            let release = match release_secret {
                Some(secret) => KeyPair {
                    alg: AlgorithmId::MlDsa87,
                    public_key: public_key_from_secret(AlgorithmId::MlDsa87, secret)?,
                    secret_key: secret.to_vec(),
                },
                None => generate_keypair(AlgorithmId::MlDsa87)?,
            };
            let root = match root_secret {
                Some(secret) => KeyPair {
                    alg: AlgorithmId::SlhDsaShake128f,
                    public_key: public_key_from_secret(AlgorithmId::SlhDsaShake128f, secret)?,
                    secret_key: secret.to_vec(),
                },
                None => generate_keypair(AlgorithmId::SlhDsaShake128f)?,
            };
            let stored = StoredKeys {
                lease: StoredKeyPair {
                    alg: lease.alg,
                    public_key: lease.public_key.clone(),
                    secret_key: lease.secret_key.clone(),
                },
                release: StoredKeyPair {
                    alg: release.alg,
                    public_key: release.public_key.clone(),
                    secret_key: release.secret_key.clone(),
                },
                root: StoredKeyPair {
                    alg: root.alg,
                    public_key: root.public_key.clone(),
                    secret_key: root.secret_key.clone(),
                },
            };
            write_private_json(&path, &stored)?;
            stored
        };
        let mut result = Self::from_pairs(
            KeyPair {
                alg: keys.lease.alg,
                public_key: keys.lease.public_key,
                secret_key: keys.lease.secret_key,
            },
            KeyPair {
                alg: keys.release.alg,
                public_key: keys.release.public_key,
                secret_key: keys.release.secret_key,
            },
            KeyPair {
                alg: keys.root.alg,
                public_key: keys.root.public_key,
                secret_key: keys.root.secret_key,
            },
        );
        result.lease_key_id = key_id(result.lease.alg, &result.lease.public_key);
        result.release_key_id = key_id(result.release.alg, &result.release.public_key);
        result.root_key_id = key_id(result.root.alg, &result.root.public_key);
        Ok(result)
    }

    fn from_pairs(lease: KeyPair, release: KeyPair, root: KeyPair) -> Self {
        Self {
            lease_key_id: String::new(),
            release_key_id: String::new(),
            root_key_id: String::new(),
            lease,
            release,
            root,
        }
    }
}

fn write_private_json(path: &Path, value: &impl Serialize) -> Result<()> {
    use std::io::Write;
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|e| ServerError::Config(format!("serialize keys: {e}")))?;
    let tmp = path.with_extension("json.tmp");
    {
        use std::os::unix::fs::OpenOptionsExt;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}
