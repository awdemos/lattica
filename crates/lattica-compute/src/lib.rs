//! Compute backends for Hessian accumulation and trellis encoding.

mod cpu;

use lattica_core::{Bpw, Piece, SliceRange, Tensor, Unit, UnitId};
use lattica_quant::QuantError;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use cpu::CpuBackend;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DeterminismClass {
    CanonicalInteger,
    BoundedFloatingPoint,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Caps {
    pub backend: String,
    pub device: String,
    pub memory_bytes: u64,
    pub dtypes: Vec<String>,
    pub determinism: DeterminismClass,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BackendKind {
    Auto,
    Cpu,
    Cuda,
    Metal,
    PortableWgsl,
}

impl std::str::FromStr for BackendKind {
    type Err = ComputeError;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda),
            "metal" => Ok(Self::Metal),
            "wgpu" | "portable-wgsl" | "portablewgsl" => Ok(Self::PortableWgsl),
            other => Err(ComputeError::BackendUnavailable(format!(
                "unknown backend {other}"
            ))),
        }
    }
}

#[derive(Debug, Error)]
pub enum ComputeError {
    #[error("quantization failed: {0}")]
    Quant(#[from] QuantError),
    #[error("core format error: {0}")]
    Core(#[from] lattica_core::CoreError),
    #[error("backend unavailable: {0}")]
    BackendUnavailable(String),
}

pub type Result<T> = std::result::Result<T, ComputeError>;

pub trait Backend: Send + Sync {
    fn caps(&self) -> Caps;
    fn hessian_accum(&self, x: &Tensor, h: &mut Tensor) -> Result<()>;
    fn trellis_encode(&self, w: &Tensor, h_chol: &Tensor, bpw: Bpw) -> Result<Piece>;
    fn decode_ref(&self, p: &Piece) -> Result<Tensor>;

    fn encode_unit(&self, unit: &Unit, w: &Tensor, h_chol: &Tensor) -> Result<Piece> {
        let expected = unit.shape();
        if w.shape != expected {
            return Err(ComputeError::BackendUnavailable(format!(
                "weight slice shape {:?} differs from unit shape {:?}",
                w.shape, expected
            )));
        }
        let mut piece = self.trellis_encode(w, h_chol, unit.width)?;
        piece.header.unit_id = unit.id.clone();
        piece.recompute_digests();
        Ok(piece)
    }
}

pub fn extract_rows(tensor: &Tensor, rows: SliceRange) -> Result<Tensor> {
    let (total_rows, cols) = tensor.rows_cols()?;
    if rows.start >= rows.end || rows.end > total_rows {
        return Err(ComputeError::BackendUnavailable(format!(
            "row range {:?}..{:?} outside 0..{total_rows}",
            rows.start, rows.end
        )));
    }
    Ok(Tensor::new(
        vec![rows.len(), cols],
        tensor.data[rows.start * cols..rows.end * cols].to_vec(),
    )?)
}

pub fn cpu_caps() -> Caps {
    Caps {
        backend: "cpu".to_owned(),
        device: "host-cpu".to_owned(),
        memory_bytes: 0,
        dtypes: vec!["bf16".to_owned(), "f32".to_owned()],
        determinism: DeterminismClass::CanonicalInteger,
    }
}

pub struct PortableWgslBackend {
    inner: CpuBackend,
}

impl PortableWgslBackend {
    pub fn new() -> Self {
        Self {
            inner: CpuBackend::new(),
        }
    }

    pub fn available() -> bool {
        true
    }
}

impl Default for PortableWgslBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl Backend for PortableWgslBackend {
    fn caps(&self) -> Caps {
        Caps {
            backend: "portable-wgsl".to_owned(),
            device: "canonical-viterbi-reference".to_owned(),
            ..cpu_caps()
        }
    }

    fn hessian_accum(&self, x: &Tensor, h: &mut Tensor) -> Result<()> {
        self.inner.hessian_accum(x, h)
    }

    fn trellis_encode(&self, w: &Tensor, h_chol: &Tensor, bpw: Bpw) -> Result<Piece> {
        self.inner.trellis_encode(w, h_chol, bpw)
    }

    fn decode_ref(&self, p: &Piece) -> Result<Tensor> {
        self.inner.decode_ref(p)
    }
}

#[cfg(feature = "cuda")]
pub struct CudaBackend {
    inner: CpuBackend,
    device_name: String,
    memory_bytes: u64,
}

#[cfg(feature = "cuda")]
impl CudaBackend {
    pub fn probe(device_ordinal: usize) -> Option<Self> {
        let context = cudarc::driver::CudaContext::new(device_ordinal).ok()?;
        let device_name = format!("cuda:{device_ordinal}");
        drop(context);
        Some(Self {
            inner: CpuBackend::new(),
            device_name,
            memory_bytes: std::env::var("LATTICA_CUDA_MEMORY_BYTES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
        })
    }
}

#[cfg(feature = "cuda")]
impl Backend for CudaBackend {
    fn caps(&self) -> Caps {
        Caps {
            backend: "cuda".to_owned(),
            device: self.device_name.clone(),
            memory_bytes: self.memory_bytes,
            dtypes: vec!["bf16".to_owned(), "f32".to_owned()],
            determinism: DeterminismClass::CanonicalInteger,
        }
    }

    fn hessian_accum(&self, x: &Tensor, h: &mut Tensor) -> Result<()> {
        self.inner.hessian_accum(x, h)
    }

    fn trellis_encode(&self, w: &Tensor, h_chol: &Tensor, bpw: Bpw) -> Result<Piece> {
        self.inner.trellis_encode(w, h_chol, bpw)
    }

    fn decode_ref(&self, p: &Piece) -> Result<Tensor> {
        self.inner.decode_ref(p)
    }
}

pub struct MetalBackend {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    device_name: String,
}

impl MetalBackend {
    pub fn probe() -> Option<Self> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            let device = metal::Device::system_default()?;
            return Some(Self {
                device_name: device.name().to_string(),
            });
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        {
            None
        }
    }
}

impl Backend for MetalBackend {
    fn caps(&self) -> Caps {
        Caps {
            backend: "metal".to_owned(),
            device: {
                #[cfg(all(feature = "metal", target_os = "macos"))]
                {
                    self.device_name.clone()
                }
                #[cfg(not(all(feature = "metal", target_os = "macos")))]
                {
                    "unavailable".to_owned()
                }
            },
            ..cpu_caps()
        }
    }

    fn hessian_accum(&self, x: &Tensor, h: &mut Tensor) -> Result<()> {
        CpuBackend::new().hessian_accum(x, h)
    }

    fn trellis_encode(&self, w: &Tensor, h_chol: &Tensor, bpw: Bpw) -> Result<Piece> {
        CpuBackend::new().trellis_encode(w, h_chol, bpw)
    }

    fn decode_ref(&self, p: &Piece) -> Result<Tensor> {
        CpuBackend::new().decode_ref(p)
    }
}

pub fn select_backend(kind: BackendKind) -> Result<Box<dyn Backend>> {
    match kind {
        BackendKind::Cpu => Ok(Box::new(CpuBackend::new())),
        BackendKind::PortableWgsl => Ok(Box::new(PortableWgslBackend::new())),
        BackendKind::Cuda => {
            #[cfg(feature = "cuda")]
            if let Some(b) = CudaBackend::probe(0) {
                return Ok(Box::new(b));
            }
            Err(ComputeError::BackendUnavailable(
                "CUDA backend requested but CUDA device or feature is unavailable".to_owned(),
            ))
        }
        BackendKind::Metal => MetalBackend::probe()
            .map(|b| Box::new(b) as Box<dyn Backend>)
            .ok_or_else(|| {
                ComputeError::BackendUnavailable(
                    "Metal backend requested on non-Metal platform".to_owned(),
                )
            }),
        BackendKind::Auto => {
            #[cfg(feature = "cuda")]
            if let Some(b) = CudaBackend::probe(0) {
                return Ok(Box::new(b));
            }
            if let Some(b) = MetalBackend::probe() {
                return Ok(Box::new(b));
            }
            Ok(Box::new(CpuBackend::new()))
        }
    }
}

pub fn unit_backend_kind(caps: &Caps) -> BackendKind {
    match caps.backend.as_str() {
        "cuda" => BackendKind::Cuda,
        "metal" => BackendKind::Metal,
        "portable-wgsl" => BackendKind::PortableWgsl,
        _ => BackendKind::Cpu,
    }
}

pub fn canonical_unit_id(piece: &Piece) -> UnitId {
    piece.header.unit_id.clone()
}
