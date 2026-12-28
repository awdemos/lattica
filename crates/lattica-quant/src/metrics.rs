use lattica_core::Tensor;

use crate::QuantError;

/// Normalized Hessian proxy error `e^T H e / (w^T H w + 1e-12)` with
/// `e = wq - w`. All arithmetic is f64 in fixed row-major order, so identical
/// inputs give identical outputs. Zero exactly when `wq == w`. `hessian` must
/// be positive definite (e.g. from calibration `X^T X`); returns
/// `QuantError::NotPositiveDefinite` if `w^T H w` is non-positive.
pub fn proxy_error(w: &Tensor, wq: &Tensor, hessian: &Tensor) -> Result<f64, QuantError> {
    let (rows, cols) = if w.rank() == 2 {
        (w.shape[0], w.shape[1])
    } else {
        return Err(QuantError::invalid_shape(
            &w.shape,
            "expected a 2D weight matrix",
        ));
    };
    if wq.shape != w.shape {
        return Err(QuantError::invalid_shape(
            &wq.shape,
            format!("wq shape must match w shape {shape:?}", shape = w.shape),
        ));
    }
    if hessian.rank() != 2 || hessian.shape[0] != hessian.shape[1] || hessian.shape[0] != cols {
        return Err(QuantError::invalid_shape(
            &hessian.shape,
            format!("hessian must be square with dimension {cols}"),
        ));
    }
    QuantError::require_finite("w", &w.data)?;
    QuantError::require_finite("wq", &wq.data)?;
    QuantError::require_finite("hessian", &hessian.data)?;

    let n = cols;
    let mut numerator = 0.0f64;
    let mut denominator = 0.0f64;
    for r in 0..rows {
        for i in 0..n {
            let wi = f64::from(w.data[r * n + i]);
            let ei = f64::from(wq.data[r * n + i]) - wi;
            for j in 0..n {
                let hij = f64::from(hessian.data[i * n + j]);
                let wj = f64::from(w.data[r * n + j]);
                let ej = f64::from(wq.data[r * n + j]) - wj;
                numerator += ei * hij * ej;
                denominator += wi * hij * wj;
            }
        }
    }
    let denom = denominator + 1e-12;
    if !denom.is_finite() || denom <= 0.0 {
        return Err(QuantError::NotPositiveDefinite);
    }
    Ok(numerator / denom)
}

/// Normalized Hessian proxy error computed directly from a lower Cholesky
/// factor `L` where `H = L L^T`, without materializing `H`.
///
/// Uses `e^T H e = ||L^T e||^2` and `w^T H w = ||L^T w||^2` in O(rows * cols^2)
/// fixed-order f64 arithmetic rather than O(cols^3) matrix multiplication.
pub fn proxy_error_cholesky(
    w: &Tensor,
    wq: &Tensor,
    chol_lower: &Tensor,
) -> Result<f64, QuantError> {
    let (rows, cols) = if w.rank() == 2 {
        (w.shape[0], w.shape[1])
    } else {
        return Err(QuantError::invalid_shape(
            &w.shape,
            "expected a 2D weight matrix",
        ));
    };
    if wq.shape != w.shape {
        return Err(QuantError::invalid_shape(
            &wq.shape,
            format!("wq shape must match w shape {:?}", w.shape),
        ));
    }
    if chol_lower.rank() != 2 || chol_lower.shape[0] != cols || chol_lower.shape[1] != cols {
        return Err(QuantError::invalid_shape(
            &chol_lower.shape,
            format!("chol factor must be square with dimension {cols}"),
        ));
    }
    QuantError::require_finite("w", &w.data)?;
    QuantError::require_finite("wq", &wq.data)?;
    QuantError::require_finite("chol_lower", &chol_lower.data)?;
    for i in 0..cols {
        for j in (i + 1)..cols {
            if chol_lower.data[i * cols + j] != 0.0 {
                return Err(QuantError::invalid_shape(
                    &chol_lower.shape,
                    "chol factor must be lower triangular".to_owned(),
                ));
            }
        }
    }

    let mut y_w = vec![0.0f64; cols];
    let mut y_e = vec![0.0f64; cols];
    let mut numerator = 0.0f64;
    let mut denominator = 0.0f64;
    for r in 0..rows {
        y_w.fill(0.0);
        y_e.fill(0.0);
        for i in 0..cols {
            let start = i * cols;
            let li_row = &chol_lower.data[start..=start + i];
            let wi = f64::from(w.data[r * cols + i]);
            let ei = f64::from(wq.data[r * cols + i]) - wi;
            for k in 0..=i {
                let lik = f64::from(li_row[k]);
                y_w[k] += lik * wi;
                y_e[k] += lik * ei;
            }
        }
        for k in 0..cols {
            numerator += y_e[k] * y_e[k];
            denominator += y_w[k] * y_w[k];
        }
    }
    Ok(numerator / (denominator + 1e-12))
}

/// Row-wise audit metrics between reference and quantized logits.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq)]
pub struct KlReport {
    pub mean_kl: f64,
    pub p99_kl: f64,
    pub top1_agreement: f64,
    pub perplexity_ref: f64,
    pub perplexity_quant: f64,
}

/// Perplexity definitions (documented, used consistently):
/// - `perplexity_ref = exp(mean_row H(p))` where `H(p) = -sum_v p_v log p_v`
///   is the entropy of the reference softmax row.
/// - `perplexity_quant = exp(mean_row CE(p, q))` where
///   `CE(p, q) = -sum_v p_v log q_v` is the cross-entropy of the reference
///   distribution under the quantized softmax.
///
/// Both use the max-logit-shifted stable softmax in f64. `p99_kl` uses the
/// nearest-rank rule on the sorted per-row KL values. Mean NLL is clamped to
/// 700 before `exp` so the result stays finite.
pub fn kl_report(logits_ref: &Tensor, logits_quant: &Tensor) -> Result<KlReport, QuantError> {
    let (rows, vocab) = as_matrix(logits_ref)?;
    let (rows_q, vocab_q) = as_matrix(logits_quant)?;
    if rows != rows_q || vocab != vocab_q || vocab == 0 {
        return Err(QuantError::invalid_shape(
            &logits_quant.shape,
            format!(
                "logits_quant shape must match {shape:?} with non-empty vocab",
                shape = logits_ref.shape
            ),
        ));
    }
    QuantError::require_finite("logits_ref", &logits_ref.data)?;
    QuantError::require_finite("logits_quant", &logits_quant.data)?;

    let mut kls = Vec::with_capacity(rows);
    let mut agreements = 0usize;
    let mut mean_entropy = 0.0f64;
    let mut mean_nll = 0.0f64;
    for r in 0..rows {
        let lp = log_softmax(&logits_ref.data[r * vocab..(r + 1) * vocab]);
        let lq = log_softmax(&logits_quant.data[r * vocab..(r + 1) * vocab]);

        let mut kl = 0.0f64;
        let mut entropy = 0.0f64;
        let mut nll = 0.0f64;
        let mut arg_ref = 0usize;
        let mut arg_quant = 0usize;
        for v in 0..vocab {
            let p = lp[v].exp();
            if lp[v] > lp[arg_ref] {
                arg_ref = v;
            }
            if lq[v] > lq[arg_quant] {
                arg_quant = v;
            }
            kl += p * (lp[v] - lq[v]);
            entropy -= p * lp[v];
            nll -= p * lq[v];
        }
        // KL is mathematically non-negative; clamp float dust.
        kls.push(kl.max(0.0));
        if arg_ref == arg_quant {
            agreements += 1;
        }
        mean_entropy += entropy.max(0.0);
        mean_nll += nll.max(0.0);
    }

    kls.sort_by(f64::total_cmp);
    let p99_index = ((0.99f64 * rows as f64).ceil() as usize)
        .saturating_sub(1)
        .min(rows - 1);

    Ok(KlReport {
        mean_kl: kls.iter().sum::<f64>() / rows as f64,
        p99_kl: kls[p99_index],
        top1_agreement: agreements as f64 / rows as f64,
        perplexity_ref: (mean_entropy / rows as f64).clamp(-700.0, 700.0).exp(),
        perplexity_quant: (mean_nll / rows as f64).clamp(-700.0, 700.0).exp(),
    })
}

/// Accept rank-2 `[batch, vocab]`, or rank-1 as a single row.
fn as_matrix(t: &Tensor) -> Result<(usize, usize), QuantError> {
    match t.rank() {
        2 => {
            if t.shape[0] == 0 {
                Err(QuantError::Empty)
            } else {
                Ok((t.shape[0], t.shape[1]))
            }
        }
        1 => {
            if t.shape[0] == 0 {
                Err(QuantError::Empty)
            } else {
                Ok((1, t.shape[0]))
            }
        }
        rank => Err(QuantError::invalid_shape(
            &t.shape,
            format!("rank {rank}, expected 1 or 2"),
        )),
    }
}

/// Stable log-softmax with max-shift, f64.
fn log_softmax(row: &[f32]) -> Vec<f64> {
    let max = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let shift = f64::from(max);
    let lse = row
        .iter()
        .map(|&v| (f64::from(v) - shift).exp())
        .sum::<f64>()
        .ln();
    row.iter().map(|&v| f64::from(v) - shift - lse).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trellis::Lcg;

    fn identity_hessian(n: usize) -> Tensor {
        let mut h = vec![0.0f32; n * n];
        for i in 0..n {
            h[i * n + i] = 1.0;
        }
        Tensor::new(vec![n, n], h).unwrap()
    }

    #[test]
    fn proxy_error_is_zero_positive_and_monotone() {
        let w = Tensor::new(
            vec![2, 8],
            (0..16).map(|i| (i as f32) * 0.1 - 0.75).collect(),
        )
        .unwrap();
        let h = identity_hessian(8);

        assert_eq!(proxy_error(&w, &w, &h).unwrap(), 0.0);

        let mut rng = Lcg::new(7);
        let noise: Vec<f32> = (0..16).map(|_| rng.next_f32()).collect();
        let small = Tensor::new(
            vec![2, 8],
            w.data
                .iter()
                .zip(&noise)
                .map(|(&a, &n)| a + 0.01 * n)
                .collect(),
        )
        .unwrap();
        // Same noise direction scaled by 10, so distortion (and metric) grows.
        let big = Tensor::new(
            vec![2, 8],
            w.data
                .iter()
                .zip(&noise)
                .map(|(&a, &n)| a + 0.1 * n)
                .collect(),
        )
        .unwrap();
        let e1 = proxy_error(&w, &small, &h).unwrap();
        let e2 = proxy_error(&w, &big, &h).unwrap();
        assert!(e1 > 0.0);
        assert!(e2 > e1);
    }

    #[test]
    fn proxy_error_rejects_bad_shapes() {
        let w = Tensor::new(vec![2, 4], vec![0.0; 8]).unwrap();
        let h = identity_hessian(4);
        let wrong = Tensor::new(vec![3, 4], vec![0.0; 12]).unwrap();
        assert!(proxy_error(&w, &wrong, &h).is_err());
        let h3 = identity_hessian(3);
        assert!(proxy_error(&w, &w, &h3).is_err());
    }

    fn logits(seed: u64, rows: usize, vocab: usize) -> Tensor {
        let mut rng = Lcg::new(seed);
        Tensor::new(
            vec![rows, vocab],
            (0..rows * vocab).map(|_| rng.next_f32() * 4.0).collect(),
        )
        .unwrap()
    }

    #[test]
    fn proxy_error_cholesky_matches_hessian_form_and_rejects_bad_shapes() {
        let n = 12usize;
        let mut h = vec![0.0f32; n * n];
        for i in 0..n {
            for j in 0..n {
                h[i * n + j] = ((i.min(j) * 3 + i.max(j) * 5) % 7) as f32 * 0.02;
            }
            h[i * n + i] += 3.0;
        }
        let h_t = Tensor::new(vec![n, n], h).unwrap();
        let l = crate::hessian::cholesky(&h_t, 0.5).unwrap();
        let mut h_l = Tensor::zeros(vec![n, n]);
        for i in 0..n {
            for j in 0..=i {
                let mut sum = 0.0f64;
                for k in 0..=i.min(j) {
                    sum += f64::from(l.data[i * n + k]) * f64::from(l.data[j * n + k]);
                }
                h_l.data[i * n + j] = sum as f32;
                h_l.data[j * n + i] = sum as f32;
            }
        }
        let w = Tensor::new(
            vec![4, n],
            (0..4 * n)
                .map(|i| ((i * 3) % 17) as f32 * 0.1 - 0.8)
                .collect(),
        )
        .unwrap();
        let wq = Tensor::new(vec![4, n], w.data.iter().map(|v| v * 0.85 + 0.02).collect()).unwrap();
        let slow = proxy_error(&w, &wq, &h_l).unwrap();
        let fast = proxy_error_cholesky(&w, &wq, &l).unwrap();
        assert!(
            (slow - fast).abs() <= 1e-9 * (1.0 + slow.abs()),
            "slow={slow} fast={fast}"
        );
        let identical = proxy_error_cholesky(&w, &w, &l).unwrap();
        assert!(
            identical.abs() < 1e-20,
            "identical weights must have ~0 error, got {identical}"
        );
        let mut non_lower = l.clone();
        non_lower.data[1] = 1.0;
        assert!(proxy_error_cholesky(&w, &wq, &non_lower).is_err());
        let bad = Tensor::zeros(vec![n + 1, n + 1]);
        assert!(proxy_error_cholesky(&w, &wq, &bad).is_err());
        assert!(proxy_error_cholesky(&w, &Tensor::zeros(vec![1, n]), &l).is_err());
    }

    #[test]
    fn kl_report_identical_logits_are_perfect() {
        let a = logits(99, 8, 32);
        let report = kl_report(&a, &a).unwrap();
        assert_eq!(report.mean_kl, 0.0);
        assert_eq!(report.p99_kl, 0.0);
        assert_eq!(report.top1_agreement, 1.0);
        assert!((report.perplexity_ref - report.perplexity_quant).abs() < 1e-12);
        assert!(report.perplexity_ref.is_finite() && report.perplexity_ref > 0.0);
    }

    #[test]
    fn kl_report_detects_perturbation_and_accepts_rank1() {
        let a = logits(1234, 16, 64);
        let mut rng = Lcg::new(5678);
        let b = Tensor::new(
            a.shape.clone(),
            a.data.iter().map(|&v| v + 0.5 * rng.next_f32()).collect(),
        )
        .unwrap();
        let report = kl_report(&a, &b).unwrap();
        assert!(report.mean_kl > 0.0);
        assert!(report.p99_kl >= report.mean_kl);
        assert!(report.top1_agreement > 0.0 && report.top1_agreement <= 1.0);
        assert!(report.perplexity_quant >= report.perplexity_ref * 0.9);

        let row_a = Tensor::new(vec![8], a.data[..8].to_vec()).unwrap();
        let row_b = Tensor::new(vec![8], b.data[..8].to_vec()).unwrap();
        let single = kl_report(&row_a, &row_b).unwrap();
        assert!(single.mean_kl >= 0.0 && single.p99_kl >= 0.0);
        assert_eq!(single.p99_kl, single.mean_kl.max(single.p99_kl));

        let bad = Tensor::new(vec![2, 2, 2], vec![0.0; 8]).unwrap();
        assert!(kl_report(&a, &bad).is_err());
        let nan = Tensor::new(vec![1, 4], vec![f32::NAN, 0.0, 0.0, 0.0]).unwrap();
        assert!(matches!(
            kl_report(&nan, &nan),
            Err(QuantError::NonFinite(_))
        ));
    }

    #[test]
    fn proxy_error_rejects_non_positive_denominator() {
        let w = Tensor::new(vec![1, 2], vec![1.0, 0.5]).unwrap();
        let wq = Tensor::new(vec![1, 2], vec![1.2, 0.4]).unwrap();
        let neg_h = Tensor::new(vec![2, 2], vec![-10.0, 0.0, 0.0, -10.0]).unwrap();
        assert!(
            proxy_error(&w, &wq, &neg_h).is_err(),
            "negative-definite Hessian must return Err, not negative proxy error"
        );
    }
}
