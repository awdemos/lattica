//! Deterministic synthetic MoE/dense fixtures and job planning.
//!
//! [`build_job_plan`] produces a complete [`lattica_proto::CreateJobRequest`]
//! plus the deduplicated content-addressed blobs (BF16 weight slices and f32
//! little-endian Cholesky factors) needed to run the job end to end offline.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::path::Path;

use anyhow::{Context, bail};
use lattica_compute::{Backend, CpuBackend, extract_rows};
use lattica_core::{Bpw, ProjectionKind, Tensor, Unit, UnitId, codes_sha256_hex, sha256_hex};
use lattica_proto::{CreateJobRequest, CreateUnitSpec, JobConfigFields};
use lattica_quant::{cholesky, decode_piece, hessian_accum, proxy_error};
use sha2::{Digest, Sha256};

/// SplitMix64 PRNG with no external dependencies. Deterministic across runs
/// and platforms for the same seed.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[-1, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / 8_388_608.0 - 1.0
    }
}

/// One tensor of the synthetic fixture model.
#[derive(Debug, Clone, PartialEq)]
pub struct SyntheticLayer {
    pub layer: usize,
    pub tensor_name: String,
    pub projection: ProjectionKind,
    pub expert: Option<usize>,
    pub rows: usize,
    pub cols: usize,
}

/// A small MoE fixture: layer 0 is a dense gate/up/down MLP block and
/// layer 1 is a 2-expert MoE block. Every tensor is `rows x cols` (32x32 by
/// default) so trellis encoding finishes in seconds.
pub fn synthetic_layers() -> Vec<SyntheticLayer> {
    let mut out = Vec::new();
    for (name, projection) in [
        ("mlp.gate_proj", ProjectionKind::Gate),
        ("mlp.up_proj", ProjectionKind::Up),
        ("mlp.down_proj", ProjectionKind::Down),
    ] {
        out.push(SyntheticLayer {
            layer: 0,
            tensor_name: format!("model.layers.0.{name}"),
            projection,
            expert: None,
            rows: 32,
            cols: 32,
        });
    }
    for expert in 0..2 {
        for (name, projection) in [
            ("mlp.experts.{expert}.gate_proj", ProjectionKind::Gate),
            ("mlp.experts.{expert}.up_proj", ProjectionKind::Up),
            ("mlp.experts.{expert}.down_proj", ProjectionKind::Down),
        ] {
            out.push(SyntheticLayer {
                layer: 1,
                tensor_name: format!("model.layers.1.{name}"),
                projection,
                expert: Some(expert),
                rows: 32,
                cols: 32,
            });
        }
    }
    out
}

fn name_mix(name: &str) -> u64 {
    let digest = Sha256::digest(name.as_bytes());
    u64::from_le_bytes(digest[..8].try_into().expect("8 bytes"))
}

/// Deterministic smooth correlated weights (sinusoids plus small noise) so
/// trellis quantization error clearly beats uniform rounding.
pub fn synthetic_weights(meta: &SyntheticLayer, seed: u64) -> Tensor {
    let seed = seed
        ^ ((meta.layer as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ name_mix(&meta.tensor_name)
        ^ ((meta.expert.unwrap_or(usize::MAX) as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
    let mut rng = SplitMix64::new(seed);
    let mut data = Vec::with_capacity(meta.rows * meta.cols);
    for r in 0..meta.rows {
        let row_scale = 0.5 + 0.5 * ((r % 5) as f32 / 4.0);
        for c in 0..meta.cols {
            let smooth = 0.8 * f32::sin(0.35 * r as f32 + 0.21 * c as f32)
                + 0.3 * f32::sin(0.09 * (r * c) as f32 + 1.7 * r as f32);
            let noise = 0.06 * rng.next_f32();
            data.push(row_scale * smooth + noise);
        }
    }
    Tensor::new(vec![meta.rows, meta.cols], data).expect("fixture shape matches data")
}

/// Calibration metadata for one input dimension: activations, Hessian,
/// Cholesky factor with ridge, and the calibration hash used in unit specs.
#[derive(Debug, Clone)]
pub struct Calibration {
    pub dim: usize,
    pub hessian: Tensor,
    pub cholesky: Tensor,
    pub calibration_hash: String,
}

/// Deterministic seeded activation matrix `[samples, dim]` with correlated
/// features, accumulated into `H = X^T X`, then ridged Cholesky.
pub fn calibrate_for_dim(
    dim: usize,
    samples: usize,
    seed: u64,
    ridge: f32,
) -> anyhow::Result<Calibration> {
    if dim == 0 || samples == 0 {
        bail!("calibration dim and samples must be positive");
    }
    let mut rng = SplitMix64::new(seed ^ ((dim as u64) << 32) ^ samples as u64);
    let mut x = Tensor::zeros(vec![samples, dim]);
    for s in 0..samples {
        let base = rng.next_f32();
        for j in 0..dim {
            x.data[s * dim + j] =
                0.5 * base + 0.8 * f32::sin(0.4 * j as f32 + base) + 0.3 + 0.15 * rng.next_f32();
        }
    }
    let mut h = Tensor::zeros(vec![dim, dim]);
    hessian_accum(&x, &mut h).context("accumulate calibration hessian")?;
    let chol = cholesky(&h, ridge).context("cholesky calibration hessian")?;
    let mut bytes = Vec::with_capacity(chol.data.len() * 4);
    for &v in &chol.data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(Calibration {
        dim,
        calibration_hash: sha256_hex(&bytes),
        hessian: h,
        cholesky: chol,
    })
}

fn chol_f32_le_bytes(chol: &Tensor) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(chol.data.len() * 4);
    for &v in &chol.data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

/// Naive uniform rounding quantization used as the per-unit baseline proxy
/// error, so the server can require trellis pieces to beat it.
fn uniform_quantize(w: &Tensor, bpw: Bpw) -> Tensor {
    let levels = lattica_quant::levels_for_bpw(bpw);
    let half = (levels as f32 - 1.0) / 2.0;
    let max_abs = w.data.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-9);
    let scale = max_abs / half.max(1.0);
    Tensor::new(
        w.shape.clone(),
        w.data
            .iter()
            .map(|&v| {
                let idx = (v / scale + half).round().clamp(0.0, (levels - 1) as f32);
                (idx - half) * scale
            })
            .collect(),
    )
    .expect("shape preserved")
}

/// A fully planned job ready for upload and `POST /api/jobs`.
#[derive(Debug, Clone)]
pub struct PlannedJob {
    pub create_request: CreateJobRequest,
    /// `(sha256 hex, BF16 little-endian slice bytes)`, deduplicated by hash.
    pub weights_blobs: Vec<(String, Vec<u8>)>,
    /// `(sha256 hex, f32 little-endian Cholesky bytes)`, deduplicated by hash.
    pub chol_blobs: Vec<(String, Vec<u8>)>,
}

/// Parse a comma-separated width ladder like `"1.5,2,4"`.
pub fn parse_widths(spec: &str) -> anyhow::Result<Vec<Bpw>> {
    spec.split(',')
        .map(|part| {
            let part = part.trim();
            part.parse::<Bpw>()
                .with_context(|| format!("invalid width {part:?}"))
        })
        .collect()
}

/// One planned tensor with its full weights, used to share the planning path
/// between the synthetic fixture and a local tensor directory.
struct PlannedTensor {
    meta: SyntheticLayer,
    weights: Tensor,
}

fn plan_from_tensors(
    repo: &str,
    revision: &str,
    widths: &[Bpw],
    seed: u64,
    tensors: &[PlannedTensor],
) -> anyhow::Result<PlannedJob> {
    if widths.is_empty() {
        bail!("width ladder must not be empty");
    }

    // One calibration per distinct column count.
    let mut calibrations: HashMap<usize, Calibration> = HashMap::new();
    for t in tensors {
        if let Entry::Vacant(slot) = calibrations.entry(t.meta.cols) {
            slot.insert(calibrate_for_dim(t.meta.cols, 64, seed, 0.5)?);
        }
    }

    let mut specs = Vec::new();
    let mut weight_map: std::collections::BTreeMap<String, Vec<u8>> =
        std::collections::BTreeMap::new();
    let mut chol_map: std::collections::BTreeMap<String, Vec<u8>> =
        std::collections::BTreeMap::new();
    let backend = CpuBackend::new();

    let mut unit_index = 0usize;
    for t in tensors {
        let calib = &calibrations[&t.meta.cols];
        let units = Unit::plan_layer(
            t.meta.layer,
            &t.meta.tensor_name,
            t.meta.rows,
            t.meta.cols,
            t.meta.projection,
            t.meta.expert,
            widths,
            &calib.calibration_hash,
            seed,
        )
        .with_context(|| format!("planning units for {}", t.meta.tensor_name))?;

        for mut unit in units.into_iter() {
            // Deterministic canary selection: every 40th unit is a canary.
            unit.canary = unit_index.is_multiple_of(40);
            unit_index += 1;
            let slice = extract_rows(&t.weights, unit.rows)
                .with_context(|| format!("extracting rows for {}", t.meta.tensor_name))?;

            let weights_bytes = slice.to_bf16_bytes();
            // Workers only receive the BF16-encoded blob, so sealed canary
            // answers and proxy baselines must be computed from BF16-decoded
            // weights, never pre-rounding f32 weights.
            let bf16_slice = Tensor::from_bf16_bytes(unit.shape(), &weights_bytes)
                .context("decoding BF16 weights slice for reference")?;
            let baseline = proxy_error(
                &bf16_slice,
                &uniform_quantize(&bf16_slice, unit.width),
                &calib.hessian,
            )
            .context("baseline proxy error")?;
            let mut known_codes = None;
            let mut baseline_proxy_error = Some(baseline);
            if unit.canary {
                let piece = backend
                    .encode_unit(&unit, &bf16_slice, &calib.cholesky)
                    .with_context(|| format!("canary encode for {}", t.meta.tensor_name))?;
                let decoded = decode_piece(&piece).context("decode canary piece")?;
                let err = proxy_error(&bf16_slice, &decoded, &calib.hessian)
                    .context("canary proxy error")?;
                known_codes = Some(codes_sha256_hex(&piece.codes));
                baseline_proxy_error = Some(err);
            }

            let weights_blob = sha256_hex(&weights_bytes);
            weight_map
                .entry(weights_blob.clone())
                .or_insert_with(|| weights_bytes.clone());

            let chol_bytes = chol_f32_le_bytes(&calib.cholesky);
            let chol_blob = sha256_hex(&chol_bytes);
            chol_map
                .entry(chol_blob.clone())
                .or_insert_with(|| chol_bytes.clone());

            specs.push(CreateUnitSpec {
                unit,
                weights_blob,
                hessian_blob: chol_blob,
                weights_bytes: weights_bytes.len() as u64,
                hessian_bytes: chol_bytes.len() as u64,
                input_dim: t.meta.cols,
                baseline_proxy_error,
                known_codes_sha256: known_codes,
            });
        }
    }

    let first_dim = tensors.first().map(|t| t.meta.cols).unwrap_or(0);
    let calibration_hash = calibrations
        .get(&first_dim)
        .map(|c| c.calibration_hash.clone())
        .unwrap_or_default();

    Ok(PlannedJob {
        create_request: CreateJobRequest {
            job: JobConfigFields {
                repo: repo.to_owned(),
                revision: revision.to_owned(),
                calibration_hash,
                widths: widths.to_vec(),
                redundancy_percent: 5,
                canary_percent: 2,
            },
            units: specs,
        },
        weights_blobs: weight_map.into_iter().collect(),
        chol_blobs: chol_map.into_iter().collect(),
    })
}

/// Build a deterministic plan for the synthetic MoE fixture.
pub fn build_job_plan(
    repo: &str,
    revision: &str,
    widths: Vec<Bpw>,
    seed: u64,
) -> anyhow::Result<PlannedJob> {
    let tensors: Vec<PlannedTensor> = synthetic_layers()
        .into_iter()
        .map(|meta| PlannedTensor {
            weights: synthetic_weights(&meta, seed),
            meta,
        })
        .collect();
    plan_from_tensors(repo, revision, &widths, seed, &tensors)
}

/// Build a plan from a directory of JSON `Tensor` files (sorted by file name;
/// each file is one tensor, treated as layer = file index, projection inferred
/// from the tensor name).
pub fn build_job_plan_from_tensor_dir(
    repo: &str,
    revision: &str,
    widths: Vec<Bpw>,
    seed: u64,
    dir: &Path,
) -> anyhow::Result<PlannedJob> {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("reading tensor dir {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|ext| ext == "json"))
        .collect();
    entries.sort();
    if entries.is_empty() {
        bail!("no JSON tensor files found in {}", dir.display());
    }
    let mut tensors = Vec::new();
    for (idx, path) in entries.iter().enumerate() {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let weights: Tensor = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing {}", path.display()))?;
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("tensor")
            .to_owned();
        let (rows, cols) = weights.rows_cols()?;
        tensors.push(PlannedTensor {
            meta: SyntheticLayer {
                layer: idx,
                tensor_name: name.clone(),
                projection: ProjectionKind::from_tensor_name(&name),
                expert: None,
                rows,
                cols,
            },
            weights,
        });
    }
    plan_from_tensors(repo, revision, &widths, seed, &tensors)
}

/// Trellis encode a unit slice locally (used by tests and canary answers).
pub fn local_encode_unit(
    unit: &Unit,
    slice: &Tensor,
    chol: &Tensor,
) -> anyhow::Result<lattica_core::Piece> {
    Ok(CpuBackend::new().encode_unit(unit, slice, chol)?)
}

/// Build a deterministic unit id for tests.
pub fn fixed_unit_id(tag: &str) -> UnitId {
    UnitId::from(format!("unit-{tag}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_matches_reference_values() {
        let mut rng = SplitMix64::new(0);
        assert_eq!(rng.next_u64(), 0xE220_A839_7B1D_CDAF);
        let mut rng2 = SplitMix64::new(42);
        for _ in 0..1000 {
            let v = rng2.next_f32();
            assert!((-1.0..1.0).contains(&v));
        }
    }

    #[test]
    fn synthetic_layers_cover_dense_and_moe() {
        let layers = synthetic_layers();
        assert_eq!(layers.len(), 9);
        assert_eq!(layers.iter().filter(|l| l.layer == 0).count(), 3);
        assert_eq!(layers.iter().filter(|l| l.layer == 1).count(), 6);
        assert!(layers.iter().all(|l| l.rows == 32 && l.cols == 32));
    }

    #[test]
    fn weights_and_calibration_are_deterministic() {
        let meta = &synthetic_layers()[0];
        let a = synthetic_weights(meta, 7);
        let b = synthetic_weights(meta, 7);
        assert_eq!(a.data, b.data);
        let c1 = calibrate_for_dim(32, 64, 7, 0.5).expect("calibrate");
        let c2 = calibrate_for_dim(32, 64, 7, 0.5).expect("calibrate");
        assert_eq!(c1.calibration_hash, c2.calibration_hash);
    }

    #[test]
    fn plan_structure_and_blob_hashes() {
        let widths = parse_widths("1.5,2,4").expect("widths");
        let plan = build_job_plan("lattica/synthetic-moe", "rev", widths.clone(), 7).expect("plan");
        assert_eq!(plan.create_request.job.widths, widths);
        let units = &plan.create_request.units;
        let gates = units
            .iter()
            .filter(|u| u.unit.projection == ProjectionKind::Gate)
            .count();
        let downs = units
            .iter()
            .filter(|u| u.unit.projection == ProjectionKind::Down)
            .count();
        // 3 gate tensors * 2 row halves * 3 widths, 3 down tensors * 1 width.
        assert_eq!(gates, 18);
        assert_eq!(downs, 3);
        assert!(units.iter().any(|u| u.unit.expert == Some(1)));
        assert!(units.iter().any(|u| u.known_codes_sha256.is_some()));
        assert!(units.iter().all(|u| u.baseline_proxy_error.is_some()));

        let mut seen = std::collections::HashSet::new();
        for (hash, bytes) in plan.weights_blobs.iter().chain(plan.chol_blobs.iter()) {
            assert_eq!(sha256_hex(bytes), *hash);
            assert!(seen.insert(hash.clone()));
        }
    }

    #[test]
    fn uniform_baseline_scales_with_target_bit_width() {
        let w = Tensor::new(vec![2, 4], vec![-1.0, -0.2, 0.3, 1.0, 0.7, -0.4, 0.9, -0.8]).unwrap();
        let q15 = uniform_quantize(&w, Bpw::new(1.5).unwrap());
        let q20 = uniform_quantize(&w, Bpw::new(2.0).unwrap());
        assert_ne!(q15.data, q20.data);
    }

    #[test]
    fn sealed_canaries_match_worker_bf16_decoded_weights() {
        for seed in [3u64, 7, 11] {
            let widths = parse_widths("1.5,2,3,4").expect("widths");
            let plan = build_job_plan("lattica/bf16-test", "rev123", widths, seed).expect("plan");
            let mut checked = 0usize;
            for spec in &plan.create_request.units {
                if let Some(known) = &spec.known_codes_sha256 {
                    let wb = plan
                        .weights_blobs
                        .iter()
                        .find(|(h, _)| *h == spec.weights_blob)
                        .map(|(_, b)| b.as_slice())
                        .expect("weight blob present");
                    let hb = plan
                        .chol_blobs
                        .iter()
                        .find(|(h, _)| *h == spec.hessian_blob)
                        .map(|(_, b)| b.as_slice())
                        .expect("chol blob present");
                    let bf16_w =
                        Tensor::from_bf16_bytes(spec.unit.shape(), wb).expect("bf16 decode");
                    let cols = spec.unit.cols;
                    let vals: Vec<f32> = hb
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let chol = Tensor::new(vec![cols, cols], vals).expect("chol shape");
                    let piece = CpuBackend::new()
                        .encode_unit(&spec.unit, &bf16_w, &chol)
                        .expect("worker encode");
                    assert_eq!(
                        codes_sha256_hex(&piece.codes),
                        *known,
                        "canary known-answer mismatch for unit {} at seed {seed}",
                        spec.unit.id
                    );
                    checked += 1;
                }
            }
            assert!(checked > 0, "expected canary units in plan");
        }
    }

    #[test]
    fn planned_blob_vectors_sorted_by_hash() {
        for seed in [1u64, 2, 99] {
            let plan = build_job_plan(
                "lattica/sort",
                "rev",
                parse_widths("1.5,2,4").unwrap(),
                seed,
            )
            .unwrap();
            assert!(
                plan.weights_blobs.windows(2).all(|w| w[0].0 <= w[1].0),
                "weights_blobs not sorted"
            );
            assert!(
                plan.chol_blobs.windows(2).all(|w| w[0].0 <= w[1].0),
                "chol_blobs not sorted"
            );
        }
    }
}
