//! Persistent ML-DSA-65 worker identity with a secret-redacting Debug impl.

use std::fmt;
use std::fs::{OpenOptions, Permissions};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use lattica_core::AlgorithmId;
use serde::{Deserialize, Serialize};

use crate::config::WorkerError;

const KEY_FILE_ALG: AlgorithmId = AlgorithmId::MlDsa65;
const KEY_FILE_MODE: u32 = 0o600;
pub const WORKER_KEY_MAX_AGE: std::time::Duration =
    std::time::Duration::from_secs(90 * 24 * 60 * 60);

#[derive(Serialize, Deserialize)]
struct KeyFileDoc {
    alg: AlgorithmId,
    secret_key: Vec<u8>,
    public_key: Vec<u8>,
}

/// A worker signing identity stored as JSON on disk.
pub struct WorkerIdentity {
    secret_key: Vec<u8>,
    public_key: Vec<u8>,
}

/// Redacts the secret key: only lengths, the algorithm, and the key id are
/// printed.
impl fmt::Debug for WorkerIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkerIdentity")
            .field("alg", &KEY_FILE_ALG.as_str())
            .field("key_id", &self.key_id())
            .field("public_key_len", &self.public_key.len())
            .field("secret_key", &"<redacted>")
            .finish()
    }
}

impl WorkerIdentity {
    /// Load the identity from `path`, or generate and atomically create it.
    ///
    /// The file is JSON `{alg, secret_key, public_key}` with `alg` fixed to
    /// `ml-dsa-65`. On creation the parent directory is made, the file is
    /// written through a temp file plus rename, and the mode is forced to
    /// 0600 on Unix (both at creation and after rename, so the umask can
    /// never leave the key group-readable). If a stored public key does not
    /// match the one derived from the stored secret, the file is rewritten
    /// with the derived key.
    pub fn load_or_create(path: &Path) -> Result<Self, WorkerError> {
        if path.exists() && key_older_than(path, WORKER_KEY_MAX_AGE) {
            tracing::info!(path = %path.display(), "worker key older than 90 days; rotating ML-DSA identity");
            return Self::rotate_at(path);
        }
        if path.exists() {
            let raw = std::fs::read(path)?;
            let doc: KeyFileDoc = serde_json::from_slice(&raw)?;
            if doc.alg != KEY_FILE_ALG {
                return Err(WorkerError::Protocol(format!(
                    "worker key file {} uses algorithm {}, expected {}",
                    path.display(),
                    doc.alg,
                    KEY_FILE_ALG
                )));
            }
            let derived = lattica_crypto::public_key_from_secret(KEY_FILE_ALG, &doc.secret_key)?;
            if derived != doc.public_key {
                tracing::warn!(
                    path = %path.display(),
                    "stored worker public key does not match secret; rewriting key file"
                );
                write_key_file(
                    path,
                    &KeyFileDoc {
                        alg: KEY_FILE_ALG,
                        secret_key: doc.secret_key.clone(),
                        public_key: derived.clone(),
                    },
                )?;
            }
            return Ok(Self {
                secret_key: doc.secret_key,
                public_key: derived,
            });
        }

        Self::rotate_at(path)
    }

    /// Generate a fresh ML-DSA-65 identity and overwrite `path` atomically at mode 0600.
    pub fn rotate_at(path: &Path) -> Result<Self, WorkerError> {
        let keypair = lattica_crypto::generate_keypair(KEY_FILE_ALG)?;
        let doc = KeyFileDoc {
            alg: KEY_FILE_ALG,
            secret_key: keypair.secret_key,
            public_key: keypair.public_key.clone(),
        };
        write_key_file(path, &doc)?;
        Ok(Self {
            secret_key: doc.secret_key,
            public_key: keypair.public_key,
        })
    }

    pub fn public_key(&self) -> Vec<u8> {
        self.public_key.clone()
    }

    pub fn secret_key(&self) -> Vec<u8> {
        self.secret_key.clone()
    }

    /// Sign `message` with ML-DSA-65.
    pub fn sign(&self, message: &[u8]) -> Result<Vec<u8>, WorkerError> {
        Ok(lattica_crypto::sign(
            KEY_FILE_ALG,
            &self.secret_key,
            message,
        )?)
    }

    /// BLAKE3-hex key identifier over the algorithm name and public key.
    pub fn key_id(&self) -> String {
        lattica_crypto::key_id(KEY_FILE_ALG, &self.public_key)
    }
}

fn key_older_than(path: &Path, max_age: std::time::Duration) -> bool {
    std::fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|mtime| mtime.elapsed().ok())
        .is_some_and(|age| age > max_age)
}

fn write_key_file(path: &Path, doc: &KeyFileDoc) -> Result<(), WorkerError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let bytes = serde_json::to_string_pretty(doc)?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = path.with_extension(format!("tmp-{}-{nanos}", std::process::id()));
    {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(KEY_FILE_MODE)
            .open(&tmp)?;
        use std::io::Write;
        file.write_all(bytes.as_bytes())?;
        file.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    std::fs::set_permissions(path, Permissions::from_mode(KEY_FILE_MODE))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_path(name: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        std::env::temp_dir().join(format!("lattica-worker-unit-{name}-{nanos}.json"))
    }

    #[test]
    fn create_load_roundtrip_and_redaction() {
        let path = tmp_path("roundtrip");
        let identity = WorkerIdentity::load_or_create(&path).expect("create");
        let mode = std::fs::metadata(&path)
            .expect("metadata")
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600);

        let reloaded = WorkerIdentity::load_or_create(&path).expect("reload");
        assert_eq!(reloaded.public_key(), identity.public_key());
        assert_eq!(reloaded.key_id(), identity.key_id());

        let debug = format!("{identity:?}");
        assert!(debug.contains("<redacted>"), "debug was {debug}");
        assert!(!debug.contains(&hex::encode(identity.secret_key())));

        let sig = identity.sign(b"hello lattica").expect("sign");
        lattica_crypto::verify(
            AlgorithmId::MlDsa65,
            &identity.public_key(),
            b"hello lattica",
            &sig,
        )
        .expect("verify");

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn corrupt_key_file_errors_not_panics() {
        let path = tmp_path("corrupt");
        std::fs::write(&path, b"not json at all").expect("write");
        assert!(WorkerIdentity::load_or_create(&path).is_err());

        std::fs::write(
            &path,
            br#"{"alg":"ml-dsa-87","secret_key":[1,2,3],"public_key":[4,5,6]}"#,
        )
        .expect("write");
        assert!(WorkerIdentity::load_or_create(&path).is_err());

        std::fs::write(
            &path,
            br#"{"alg":"ml-dsa-65","secret_key":[1,2,3],"public_key":[4,5,6]}"#,
        )
        .expect("write");
        assert!(WorkerIdentity::load_or_create(&path).is_err());

        std::fs::remove_file(&path).ok();
    }
}

#[cfg(test)]
mod rotation_tests {
    use super::*;

    #[test]
    fn key_rotation_replaces_identity_and_keeps_0600() {
        let dir = std::env::temp_dir().join(format!("lattica-key-rot-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("worker.json");
        let first = WorkerIdentity::load_or_create(&path).unwrap();
        assert!(!key_older_than(&path, std::time::Duration::from_secs(3600)));
        assert!(key_older_than(&path, std::time::Duration::ZERO));
        let second = WorkerIdentity::rotate_at(&path).unwrap();
        assert_ne!(first.key_id(), second.key_id());
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        let loaded = WorkerIdentity::load_or_create(&path).unwrap();
        assert_eq!(loaded.key_id(), second.key_id());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
