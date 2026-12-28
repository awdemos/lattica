use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::{Bpw, JobId, MANIFEST_FORMAT_VERSION, ProjectionKind, UnitId};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestVariant {
    pub width: Bpw,
    pub shard: String,
    pub byte_offset: u64,
    pub byte_length: u64,
    pub piece_blake3: [u8; 32],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManifestUnit {
    pub unit_id: UnitId,
    pub layer: usize,
    pub tensor_name: String,
    pub projection: ProjectionKind,
    pub expert: Option<usize>,
    pub row_start: usize,
    pub row_end: usize,
    pub variants: Vec<ManifestVariant>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardDigest {
    pub file: String,
    pub sha256: [u8; 32],
    pub blake3: [u8; 32],
    pub byte_length: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReproducibilityInfo {
    pub encoder_id: String,
    pub trellis_codebook_id: u64,
    pub rounding: String,
    pub accumulation: String,
}

impl Default for ReproducibilityInfo {
    fn default() -> Self {
        Self {
            encoder_id: concat!("lattica-", env!("CARGO_PKG_VERSION")).to_owned(),
            trellis_codebook_id: 0,
            rounding: "deterministic-viterbi-f64-canonical".to_owned(),
            accumulation: "fixed-order-row-major-f64".to_owned(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub format_version: u32,
    pub job_id: JobId,
    pub upstream_repo: String,
    pub upstream_revision: String,
    pub calibration_hash: String,
    pub units: Vec<ManifestUnit>,
    pub shards: Vec<ShardDigest>,
    pub merkle_root: [u8; 32],
    pub reproducibility: ReproducibilityInfo,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectedManifest {
    pub source_job_id: JobId,
    pub budget_bpw: Bpw,
    pub units: Vec<(UnitId, ManifestVariant)>,
    pub shard_bytes: u64,
    /// Group unit IDs where the smallest encoded variant still exceeds
    /// `budget_bpw` (for example single-width down projections).
    pub over_budget_units: Vec<UnitId>,
}

impl Manifest {
    pub fn new(
        job_id: JobId,
        upstream_repo: impl Into<String>,
        upstream_revision: impl Into<String>,
        calibration_hash: impl Into<String>,
        mut units: Vec<ManifestUnit>,
    ) -> Self {
        units.sort_by_key(|u| u.unit_id.clone());
        for unit in &mut units {
            unit.variants.sort_by_key(|v| v.width);
        }
        Self {
            format_version: MANIFEST_FORMAT_VERSION,
            job_id,
            upstream_repo: upstream_repo.into(),
            upstream_revision: upstream_revision.into(),
            calibration_hash: calibration_hash.into(),
            units,
            shards: Vec::new(),
            merkle_root: [0; 32],
            reproducibility: ReproducibilityInfo::default(),
        }
    }

    pub fn compute_merkle_root(&mut self) {
        self.shards.sort_by(|a, b| a.file.cmp(&b.file));
        let leaves: Vec<[u8; 32]> = self.shards.iter().map(|s| s.blake3).collect();
        self.merkle_root = crate::merkle_root_blake3(&leaves);
    }

    pub fn shard_map(&self) -> BTreeMap<&str, &ShardDigest> {
        self.shards.iter().map(|s| (s.file.as_str(), s)).collect()
    }

    /// Select the largest encoded width not exceeding `budget_bpw` per unit.
    ///
    /// When a group has no variant within budget (e.g. a down projection only
    /// encoded at one width), the smallest variant is selected so mixed-width
    /// manifests remain loadable and its group ID is recorded in
    /// `SelectedManifest::over_budget_units`. Returns `CoreError::Integrity`
    /// only if a unit has no variants at all.
    pub fn select(&self, budget_bpw: Bpw) -> Result<SelectedManifest, crate::CoreError> {
        let mut units = Vec::with_capacity(self.units.len());
        let mut over_budget_units = Vec::new();
        let mut shard_bytes = 0u64;
        for unit in &self.units {
            if unit.variants.is_empty() {
                return Err(crate::CoreError::Integrity(format!(
                    "unit {} has no encoded variants",
                    unit.unit_id
                )));
            }
            let fitting = unit
                .variants
                .iter()
                .filter(|v| v.width <= budget_bpw)
                .max_by_key(|v| v.width);
            let chosen = match fitting {
                Some(v) => v.clone(),
                None => {
                    over_budget_units.push(unit.unit_id.clone());
                    unit.variants
                        .iter()
                        .min_by_key(|v| v.width)
                        .expect("variants non-empty checked above")
                        .clone()
                }
            };
            shard_bytes = shard_bytes.saturating_add(chosen.byte_length);
            units.push((unit.unit_id.clone(), chosen));
        }
        Ok(SelectedManifest {
            source_job_id: self.job_id.clone(),
            budget_bpw,
            units,
            shard_bytes,
            over_budget_units,
        })
    }
}
