use serde::{Deserialize, Serialize};

use crate::CoreError;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Self, CoreError> {
        let expected = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d));
        if expected != Some(data.len()) {
            return Err(CoreError::InvalidShape {
                expected: expected.unwrap_or(usize::MAX),
                actual: data.len(),
                shape,
            });
        }
        Ok(Self { shape, data })
    }

    pub fn zeros(shape: Vec<usize>) -> Self {
        Self::try_zeros(shape).expect("tensor shape element count must fit in memory")
    }

    /// Fallible zeros constructor that rejects shape-product overflow and
    /// allocation failure instead of building a shape-inconsistent Tensor.
    pub fn try_zeros(shape: Vec<usize>) -> Result<Self, CoreError> {
        let len = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| CoreError::InvalidShape {
                shape: shape.clone(),
                expected: usize::MAX,
                actual: 0,
            })?;
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| CoreError::InvalidShape {
                shape: shape.clone(),
                expected: len,
                actual: 0,
            })?;
        data.resize(len, 0.0);
        Ok(Self { shape, data })
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    pub fn rows_cols(&self) -> Result<(usize, usize), CoreError> {
        if self.shape.len() != 2 {
            return Err(CoreError::InvalidShape {
                shape: self.shape.clone(),
                expected: 2,
                actual: self.shape.len(),
            });
        }
        Ok((self.shape[0], self.shape[1]))
    }

    pub fn to_bf16_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.data.len() * 2);
        for &v in &self.data {
            // Canonicalize any NaN (including sNaN) to quiet NaN before RTNE so
            // sNaN payloads never round up into +Inf.
            let bits = if v.is_nan() {
                0x7fc0_0000u32
            } else {
                v.to_bits()
            };
            let lsb = (bits >> 16) & 1;
            let rounded = bits.wrapping_add(0x7fff + lsb);
            out.extend_from_slice(&((rounded >> 16) as u16).to_le_bytes());
        }
        out
    }

    pub fn from_bf16_bytes(shape: Vec<usize>, bytes: &[u8]) -> Result<Self, CoreError> {
        if !bytes.len().is_multiple_of(2) {
            return Err(CoreError::InvalidShape {
                shape,
                expected: 2,
                actual: bytes.len(),
            });
        }
        let data = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect::<Vec<_>>();
        Self::new(shape, data)
    }

    pub fn row(&self, index: usize) -> Result<&[f32], CoreError> {
        let (rows, cols) = self.rows_cols()?;
        if index >= rows {
            return Err(CoreError::InvalidUnit(format!(
                "row {index} out of bounds for {rows} rows"
            )));
        }
        Ok(&self.data[index * cols..(index + 1) * cols])
    }
}
