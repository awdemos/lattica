use std::path::{Path, PathBuf};

use lattica_core::{UnitId, sha256_hex};

use crate::error::{Result, ServerError};

/// Content-addressed object storage on disk:
///
/// - blobs at `<root>/blobs/<sha256-hex>`
/// - pieces at `<root>/pieces/<unit-id>/<blake3-hex>.bin`
/// - releases at `<root>/releases/<job-id>/`
#[derive(Debug, Clone)]
pub struct ObjectStore {
    root: PathBuf,
}

impl ObjectStore {
    pub fn new(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        std::fs::create_dir_all(root.join("blobs"))?;
        std::fs::create_dir_all(root.join("pieces"))?;
        std::fs::create_dir_all(root.join("releases"))?;
        Ok(Self { root })
    }

    /// Store a blob under its SHA-256 key. Returns the key.
    pub fn put_blob(&self, bytes: &[u8]) -> Result<String> {
        let key = sha256_hex(bytes);
        validate_component(&key)?;
        let path = self.root.join("blobs").join(&key);
        write_atomic(&path, bytes)?;
        Ok(key)
    }

    pub fn get_blob(&self, key: &str) -> Result<Option<Vec<u8>>> {
        validate_component(key)?;
        let path = self.root.join("blobs").join(key);
        if !path.is_file() {
            return Ok(None);
        }
        Ok(Some(std::fs::read(&path)?))
    }

    /// Store canonical piece bytes under the unit and piece BLAKE3.
    /// Returns the absolute path.
    pub fn put_piece(
        &self,
        unit_id: &UnitId,
        piece_blake3: [u8; 32],
        bytes: &[u8],
    ) -> Result<PathBuf> {
        validate_component(unit_id.as_str())?;
        let dir = self.root.join("pieces").join(unit_id.as_str());
        std::fs::create_dir_all(&dir)?;
        let path = dir.join(format!("{}.bin", hex::encode(piece_blake3)));
        write_atomic(&path, bytes)?;
        Ok(path)
    }

    pub fn release_dir(&self, job_id: &str) -> PathBuf {
        self.root.join("releases").join(job_id)
    }

    pub fn put_release_file(&self, job_id: &str, name: &str, bytes: &[u8]) -> Result<()> {
        validate_component(job_id)?;
        validate_component(name)?;
        let dir = self.release_dir(job_id);
        std::fs::create_dir_all(&dir)?;
        write_atomic(&dir.join(name), bytes)
    }

    pub fn put_shard(&self, job_id: &str, file: &str, bytes: &[u8]) -> Result<()> {
        validate_component(job_id)?;
        validate_component(file)?;
        let dir = self.release_dir(job_id).join("shards");
        std::fs::create_dir_all(&dir)?;
        write_atomic(&dir.join(file), bytes)
    }

    pub fn read_shard(&self, job_id: &str, file: &str) -> Result<Option<Vec<u8>>> {
        validate_component(job_id)?;
        validate_component(file)?;
        let path = self.release_dir(job_id).join("shards").join(file);
        if !path.is_file() {
            return Ok(None);
        }
        Ok(Some(std::fs::read(&path)?))
    }

    pub fn read_release_file(&self, job_id: &str, name: &str) -> Result<Option<Vec<u8>>> {
        validate_component(job_id)?;
        validate_component(name)?;
        let path = self.release_dir(job_id).join(name);
        if !path.is_file() {
            return Ok(None);
        }
        Ok(Some(std::fs::read(&path)?))
    }
}

/// Path components are restricted to a conservative allowlist so nothing can
/// escape the store root.
fn validate_component(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > 255 || name == "." || name == ".." || name.contains("..") {
        return Err(ServerError::BadRequest(format!(
            "invalid path component: {name:?}"
        )));
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(ServerError::BadRequest(format!(
            "invalid path component: {name:?}"
        )));
    }
    Ok(())
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_TMP: AtomicU64 = AtomicU64::new(1);
    let nonce = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_file_name(format!(
        ".tmp-{}-{nonce}-{}.part",
        std::process::id(),
        path.file_name().and_then(|n| n.to_str()).unwrap_or("blob")
    ));
    let result = (|| {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result.map_err(Into::into)
}
