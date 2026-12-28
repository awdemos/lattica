use lattica_core::{Bpw, Piece, Tensor};
use lattica_quant::{decode_piece, hessian_accum, trellis_encode};

use crate::{Backend, Caps, DeterminismClass, Result, cpu_caps};

#[derive(Debug, Default)]
pub struct CpuBackend {
    unit_id: Option<lattica_core::UnitId>,
}

impl CpuBackend {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_unit_id(unit_id: lattica_core::UnitId) -> Self {
        Self {
            unit_id: Some(unit_id),
        }
    }
}

impl Backend for CpuBackend {
    fn caps(&self) -> Caps {
        Caps {
            determinism: DeterminismClass::CanonicalInteger,
            ..cpu_caps()
        }
    }

    fn hessian_accum(&self, x: &Tensor, h: &mut Tensor) -> Result<()> {
        hessian_accum(x, h)?;
        Ok(())
    }

    fn trellis_encode(&self, w: &Tensor, h_chol: &Tensor, bpw: Bpw) -> Result<Piece> {
        let mut piece = trellis_encode(w, h_chol, bpw)?;
        if let Some(id) = &self.unit_id {
            piece.header.unit_id = id.clone();
            piece.recompute_digests();
        }
        Ok(piece)
    }

    fn decode_ref(&self, p: &Piece) -> Result<Tensor> {
        Ok(decode_piece(p)?)
    }
}
