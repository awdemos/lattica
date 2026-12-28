use lattica_core::Tensor;

use crate::QuantError;

/// Accumulate `H += X^T X` for `x` shaped `[samples, in_features]` into the
/// square `h` shaped `[in_features, in_features]`.
///
/// Products are accumulated in f64 in fixed sample order and added to `h`
/// (f32 storage) once at the end, so the result is bit-for-bit reproducible.
pub fn hessian_accum(x: &Tensor, h: &mut Tensor) -> Result<(), QuantError> {
    let (samples, n) = matrix_dim(x)?;
    if h.rank() != 2 || h.shape[0] != h.shape[1] {
        return Err(QuantError::invalid_shape(
            &h.shape,
            "hessian must be square",
        ));
    }
    if h.shape[0] != n {
        return Err(QuantError::invalid_shape(
            &h.shape,
            format!(
                "hessian dimension {} does not match x feature count {n}",
                h.shape[0]
            ),
        ));
    }
    QuantError::require_finite("x", &x.data)?;

    let mut acc = vec![0.0f64; n * n];
    for s in 0..samples {
        let row = &x.data[s * n..(s + 1) * n];
        for i in 0..n {
            let xi = f64::from(row[i]);
            for j in i..n {
                acc[i * n + j] += xi * f64::from(row[j]);
            }
        }
    }
    for i in 0..n {
        for j in 0..n {
            let v = if i <= j {
                acc[i * n + j]
            } else {
                acc[j * n + i]
            };
            h.data[i * n + j] += v as f32;
        }
    }
    Ok(())
}

/// Lower-triangular Cholesky factor `L` (f32) with `L L^T = H + ridge * I`
/// and strictly positive diagonal. Errors on non-square input or when the
/// ridged matrix still fails positive-definiteness.
pub fn cholesky(h: &Tensor, ridge: f32) -> Result<Tensor, QuantError> {
    if !ridge.is_finite() || ridge < 0.0 {
        return Err(QuantError::NonFinite("ridge".to_owned()));
    }
    let n = square_dim(h)?;
    QuantError::require_finite("hessian", &h.data)?;

    let a: Vec<f64> = h
        .data
        .iter()
        .enumerate()
        .map(|(idx, &v)| {
            let diag = idx % n == idx / n;
            if diag {
                f64::from(v) + f64::from(ridge)
            } else {
                f64::from(v)
            }
        })
        .collect();

    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !s.is_finite() || s <= 0.0 {
                    return Err(QuantError::NotPositiveDefinite);
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    Ok(Tensor::new(vec![n, n], l.iter().map(|&v| v as f32).collect()).expect("shape matches"))
}

/// Unit-diagonal LDL decomposition: returns dense `L` (f32, ones on the
/// diagonal, zeros above) and the diagonal `D` such that `L D L^T = H +
/// ridge * I`. Errors when some pivot `D[j]` is not strictly positive.
pub fn ldl_decompose(h: &Tensor, ridge: f32) -> Result<(Tensor, Vec<f32>), QuantError> {
    if !ridge.is_finite() || ridge < 0.0 {
        return Err(QuantError::NonFinite("ridge".to_owned()));
    }
    let n = square_dim(h)?;
    QuantError::require_finite("hessian", &h.data)?;

    let a: Vec<f64> = h
        .data
        .iter()
        .enumerate()
        .map(|(idx, &v)| {
            let diag = idx % n == idx / n;
            if diag {
                f64::from(v) + f64::from(ridge)
            } else {
                f64::from(v)
            }
        })
        .collect();

    let mut l = vec![0.0f64; n * n];
    let mut d = vec![0.0f64; n];
    for i in 0..n {
        l[i * n + i] = 1.0;
    }
    for j in 0..n {
        let mut s = a[j * n + j];
        for k in 0..j {
            s -= l[j * n + k] * l[j * n + k] * d[k];
        }
        if !s.is_finite() || s <= 0.0 {
            return Err(QuantError::NotPositiveDefinite);
        }
        d[j] = s;
        for i in (j + 1)..n {
            let mut t = a[i * n + j];
            for k in 0..j {
                t -= l[i * n + k] * d[k] * l[j * n + k];
            }
            l[i * n + j] = t / d[j];
        }
    }
    Ok((
        Tensor::new(vec![n, n], l.iter().map(|&v| v as f32).collect()).expect("shape matches"),
        d.iter().map(|&v| v as f32).collect(),
    ))
}

fn matrix_dim(t: &Tensor) -> Result<(usize, usize), QuantError> {
    if t.rank() != 2 {
        return Err(QuantError::invalid_shape(&t.shape, "expected a 2D matrix"));
    }
    Ok((t.shape[0], t.shape[1]))
}

fn square_dim(h: &Tensor) -> Result<usize, QuantError> {
    if h.rank() != 2 {
        return Err(QuantError::invalid_shape(&h.shape, "expected a 2D matrix"));
    }
    let (rows, cols) = (h.shape[0], h.shape[1]);
    if rows != cols {
        return Err(QuantError::invalid_shape(&h.shape, "matrix is not square"));
    }
    if rows == 0 {
        return Err(QuantError::Empty);
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_pd() -> Tensor {
        // H = A A^T with a fixed integer A, strictly positive definite.
        let a = [
            2.0, 1.0, 0.0, 0.0, //
            -1.0, 3.0, 0.5, 0.0, //
            0.0, -2.0, 2.5, 1.0, //
            1.0, 0.0, -0.5, 1.5, //
        ];
        let mut h = vec![0.0f32; 16];
        for i in 0..4 {
            for j in 0..4 {
                let mut s = 0.0;
                for k in 0..4 {
                    s += a[i * 4 + k] * a[j * 4 + k];
                }
                h[i * 4 + j] = s as f32;
            }
        }
        Tensor::new(vec![4, 4], h).unwrap()
    }

    fn reconstruct(l: &Tensor, d: Option<&[f32]>) -> Vec<f64> {
        let n = l.shape[0];
        let mut out = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = 0.0;
                for k in 0..n {
                    let lik = if k <= i {
                        f64::from(l.data[i * n + k])
                    } else {
                        0.0
                    };
                    let ljk = if k <= j {
                        f64::from(l.data[j * n + k])
                    } else {
                        0.0
                    };
                    let dk = match d {
                        Some(d) => f64::from(d[k]),
                        None => 1.0,
                    };
                    s += lik * dk * ljk;
                }
                out[i * n + j] = s;
            }
        }
        out
    }

    #[test]
    fn cholesky_reconstructs_ridged_matrix() {
        let h = sample_pd();
        let ridge = 0.25f32;
        let l = cholesky(&h, ridge).unwrap();
        assert_eq!(l.shape, vec![4, 4]);
        for i in 0..4 {
            assert!(l.data[i * 4 + i] > 0.0);
            for j in (i + 1)..4 {
                assert_eq!(l.data[i * 4 + j], 0.0);
            }
        }
        let product = reconstruct(&l, None);
        for i in 0..4 {
            for j in 0..4 {
                let target =
                    f64::from(h.data[i * 4 + j]) + if i == j { f64::from(ridge) } else { 0.0 };
                assert!(
                    (product[i * 4 + j] - target).abs() < 1e-5,
                    "cholesky mismatch at ({i},{j}): {} vs {target}",
                    product[i * 4 + j]
                );
            }
        }
    }

    #[test]
    fn ldl_reconstructs_ridged_matrix() {
        let h = sample_pd();
        let ridge = 0.5f32;
        let (l, d) = ldl_decompose(&h, ridge).unwrap();
        assert_eq!(d.len(), 4);
        for &dv in &d {
            assert!(dv > 0.0);
        }
        for i in 0..4 {
            assert_eq!(l.data[i * 4 + i], 1.0);
            for j in (i + 1)..4 {
                assert_eq!(l.data[i * 4 + j], 0.0);
            }
        }
        let product = reconstruct(&l, Some(&d));
        for i in 0..4 {
            for j in 0..4 {
                let target =
                    f64::from(h.data[i * 4 + j]) + if i == j { f64::from(ridge) } else { 0.0 };
                assert!((product[i * 4 + j] - target).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn cholesky_rejects_bad_input() {
        let neg = Tensor::new(vec![2, 2], vec![-1.0, 0.0, 0.0, -1.0]).unwrap();
        assert!(matches!(
            cholesky(&neg, 0.0),
            Err(QuantError::NotPositiveDefinite)
        ));
        let ridge = Tensor::new(vec![2, 2], vec![-1.0, 0.0, 0.0, -1.0]).unwrap();
        assert!(cholesky(&ridge, 2.0).is_ok());
        let nonsquare = Tensor::new(vec![2, 3], vec![0.0; 6]).unwrap();
        assert!(matches!(
            cholesky(&nonsquare, 0.0),
            Err(QuantError::InvalidShape { .. })
        ));
        let nan = Tensor::new(vec![2, 2], vec![f32::NAN, 0.0, 0.0, 1.0]).unwrap();
        assert!(matches!(cholesky(&nan, 0.0), Err(QuantError::NonFinite(_))));
        let empty = Tensor::new(vec![0, 0], vec![]).unwrap();
        assert!(matches!(cholesky(&empty, 0.0), Err(QuantError::Empty)));
    }

    #[test]
    fn hessian_accum_matches_known_values_and_is_deterministic() {
        let x = Tensor::new(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 0.5, -1.0]).unwrap();
        let mut h = Tensor::zeros(vec![2, 2]);
        hessian_accum(&x, &mut h).unwrap();
        // h00 = 1 + 9 + 0.25, h01 = 2 + 12 - 0.5, h11 = 4 + 16 + 1
        assert!((h.data[0] - 10.25).abs() < 1e-6);
        assert!((h.data[1] - 13.5).abs() < 1e-6);
        assert!((h.data[2] - 13.5).abs() < 1e-6);
        assert!((h.data[3] - 21.0).abs() < 1e-6);

        let mut h2 = Tensor::zeros(vec![2, 2]);
        hessian_accum(&x, &mut h2).unwrap();
        assert_eq!(h, h2, "accumulation must be bit-identical across runs");

        // Accumulating twice doubles the matrix.
        hessian_accum(&x, &mut h).unwrap();
        assert!((h.data[0] - 20.5).abs() < 1e-5);
    }

    #[test]
    fn hessian_accum_rejects_bad_shapes() {
        let x = Tensor::new(vec![3, 2], vec![0.0; 6]).unwrap();
        let mut wrong = Tensor::zeros(vec![3, 3]);
        assert!(matches!(
            hessian_accum(&x, &mut wrong),
            Err(QuantError::InvalidShape { .. })
        ));
        let flat = Tensor::new(vec![6], vec![0.0; 6]).unwrap();
        let mut sq = Tensor::zeros(vec![2, 2]);
        assert!(matches!(
            hessian_accum(&flat, &mut sq),
            Err(QuantError::InvalidShape { .. })
        ));
    }
}
