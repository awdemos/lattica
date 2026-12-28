use serde::{Deserialize, Serialize};

use crate::{Bpw, CoreError, UnitId};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SliceRange {
    pub start: usize,
    pub end: usize,
}

impl SliceRange {
    pub fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    pub fn is_empty(&self) -> bool {
        self.start >= self.end
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProjectionKind {
    Gate,
    Up,
    Down,
    Dense,
    Other,
}

impl ProjectionKind {
    pub fn from_tensor_name(name: &str) -> Self {
        let lower = name.to_ascii_lowercase();
        if lower.contains("gate_proj") || lower.ends_with(".gate") || lower.contains("w1") {
            Self::Gate
        } else if lower.contains("up_proj") || lower.ends_with(".up") || lower.contains("w3") {
            Self::Up
        } else if lower.contains("down_proj") || lower.ends_with(".down") || lower.contains("w2") {
            Self::Down
        } else {
            Self::Dense
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Unit {
    pub id: UnitId,
    pub layer: usize,
    pub tensor_name: String,
    pub rows: SliceRange,
    pub cols: usize,
    pub projection: ProjectionKind,
    pub expert: Option<usize>,
    pub width: Bpw,
    pub calibration_hash: String,
    pub seed: u64,
    pub canary: bool,
}

impl Unit {
    pub fn shape(&self) -> Vec<usize> {
        vec![self.rows.len(), self.cols]
    }

    pub fn allow_widths(&self, max_bpw: Bpw) -> bool {
        self.width <= max_bpw
    }

    #[allow(clippy::too_many_arguments)]
    pub fn plan_layer(
        layer: usize,
        tensor_name: &str,
        total_rows: usize,
        cols: usize,
        projection: ProjectionKind,
        expert: Option<usize>,
        widths: &[Bpw],
        calibration_hash: &str,
        seed: u64,
    ) -> Result<Vec<Self>, CoreError> {
        if total_rows == 0 || cols == 0 || widths.is_empty() {
            return Err(CoreError::InvalidUnit(
                "rows, columns, and width ladder must be non-empty".to_owned(),
            ));
        }
        let slices = match projection {
            ProjectionKind::Gate | ProjectionKind::Up => {
                let mid = total_rows / 2;
                if mid == 0 {
                    vec![SliceRange {
                        start: 0,
                        end: total_rows,
                    }]
                } else {
                    vec![
                        SliceRange { start: 0, end: mid },
                        SliceRange {
                            start: mid,
                            end: total_rows,
                        },
                    ]
                }
            }
            _ => vec![SliceRange {
                start: 0,
                end: total_rows,
            }],
        };
        let selected_widths: Vec<Bpw> = match projection {
            ProjectionKind::Down => {
                let max = *widths.iter().max().expect("widths checked non-empty");
                vec![max]
            }
            _ => widths.to_vec(),
        };
        let mut units = Vec::with_capacity(slices.len() * selected_widths.len());
        for slice in slices {
            for width in &selected_widths {
                units.push(Self {
                    id: UnitId({
                        let key = format!(
                            "{layer}|{tensor_name}|{}-{}|{cols}|{}|{projection:?}|{expert:?}|{calibration_hash}|{seed}",
                            slice.start,
                            slice.end,
                            width.as_hundredths(),
                        );
                        hex::encode(&blake3::hash(key.as_bytes()).as_bytes()[..16])
                    }),
                    layer,
                    tensor_name: tensor_name.to_owned(),
                    rows: slice,
                    cols,
                    projection,
                    expert,
                    width: *width,
                    calibration_hash: calibration_hash.to_owned(),
                    seed: seed ^ (layer as u64).wrapping_mul(0x9e3779b97f4a7c15),
                    canary: false,
                });
            }
        }
        Ok(units)
    }
}
