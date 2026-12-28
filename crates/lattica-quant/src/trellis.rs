use lattica_core::{AlgorithmId, Bpw, Piece, Tensor, UnitId};

use crate::QuantError;
use crate::codebook::{TrellisConfig, splitmix64};

/// Scales below this floor are clamped so every stored scale is strictly
/// positive and finite.
const SCALE_FLOOR: f32 = 1e-12;

/// Relative magnitude of the deterministic per-transition trellis penalty.
/// Small enough that the Viterbi search is dominated by the whitened residual
/// cost while still shaping transitions as a true trellis code.
const PENALTY_WEIGHT: f64 = 1e-6;

/// Deterministic QTIP-style trellis encoder.
///
/// Design summary:
/// - Scalar symbol alphabet of `K = max(2, min(64, round(2^bpw)))` uniformly
///   spaced levels from the deterministic codebook (see
///   [`TrellisConfig::levels`]).
/// - One Viterbi state per previous symbol (`num_states = K`).
/// - Columns are processed left to right in fixed order. The cost of emitting
///   symbol `t` from state `s` at column `c` is
///   `(diag_c * e_c + L[c, c-1] * e_{c-1})^2 + penalty(s, t)` where `e` are the
///   reconstruction errors `wq - w` and `L` is the supplied lower-triangular
///   Cholesky factor of the calibration Hessian. The diagonal weights each
///   residual (whitening) and the sub-diagonal term is exact 1-tap LDLQ-style
///   feedback: it depends only on the previous symbol, which is precisely the
///   trellis state, so the search stays Markov and deterministic.
/// - Each chunk of `chunk_len` columns gets its own f32 scale
///   `max(absmax / level_max, 1e-12)` computed from the raw weights.
/// - The emitted code at each column is the chosen symbol index `t < max_code`.
///   Decoding is exact: `wq[c] = scale[chunk(c)] * level[codes[c]]`.
/// - `index` stores the last Viterbi symbol of every row-chunk for auditing;
///   the decoder does not consult it.
pub fn trellis_encode(w: &Tensor, h_chol: &Tensor, bpw: Bpw) -> Result<Piece, QuantError> {
    let (rows, cols) = if w.rank() == 2 {
        (w.shape[0], w.shape[1])
    } else {
        return Err(QuantError::invalid_shape(
            &w.shape,
            "expected a 2D weight matrix",
        ));
    };
    if rows == 0 || cols == 0 {
        return Err(QuantError::Empty);
    }
    QuantError::require_finite("w", &w.data)?;
    if h_chol.rank() != 2 || h_chol.shape[0] != h_chol.shape[1] {
        return Err(QuantError::invalid_shape(
            &h_chol.shape,
            "chol factor must be a square matrix",
        ));
    }
    if h_chol.shape[0] != cols {
        return Err(QuantError::invalid_shape(
            &h_chol.shape,
            format!(
                "chol factor dim {} does not match weight cols {cols}",
                h_chol.shape[0]
            ),
        ));
    }
    QuantError::require_finite("h_chol", &h_chol.data)?;

    let cfg = TrellisConfig::for_bpw(bpw)?;
    let levels = cfg.levels();
    let k = levels.len();
    let level_max = levels.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
    let chunk_len = cfg.chunk_len;
    let chunks = cols.div_ceil(chunk_len);

    // Deterministic transition penalty table indexed by (s, t).
    let mut penalty = vec![0.0f64; k * k];
    for s in 0..k {
        for t in 0..k {
            let mixed = splitmix64(cfg.seed ^ ((s as u64) << 32) ^ t as u64);
            penalty[s * k + t] = PENALTY_WEIGHT * ((mixed >> 40) as f64 / 16_777_216.0);
        }
    }

    let mut codes = vec![0u32; rows * cols];
    let mut scales = vec![0.0f32; rows * chunks];
    let mut index = vec![0u32; rows * chunks];

    let mut dp = vec![0.0f64; k];
    let mut next = vec![0.0f64; k];
    let mut back = vec![0u32; cols * k];

    for r in 0..rows {
        let row = &w.data[r * cols..(r + 1) * cols];
        for chunk in 0..chunks {
            let lo = chunk * chunk_len;
            let hi = (lo + chunk_len).min(cols);
            let absmax = row[lo..hi].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale = (f64::from(absmax) / level_max).max(f64::from(SCALE_FLOOR));
            scales[r * chunks + chunk] = scale as f32;
        }

        dp.fill(0.0);
        for c in 0..cols {
            next.fill(f64::INFINITY);
            let scale = f64::from(scales[r * chunks + c / chunk_len]);
            let diag = f64::from(h_chol.data[c * cols + c]);
            let target = f64::from(row[c]);
            let prev_target = if c > 0 { f64::from(row[c - 1]) } else { 0.0 };
            let prev_scale = if c > 0 {
                f64::from(scales[r * chunks + (c - 1) / chunk_len])
            } else {
                1.0
            };
            let prev_diag = if c > 0 {
                f64::from(h_chol.data[c * cols + (c - 1)])
            } else {
                0.0
            };

            for s in 0..k {
                // Exact 1-tap feedback: the previous reconstruction error is a
                // function of the state symbol alone.
                let fb = if c > 0 {
                    prev_diag * (prev_scale * levels[s] - prev_target)
                } else {
                    0.0
                };
                let base = dp[s];
                for t in 0..k {
                    let e = scale * levels[t] - target;
                    let zc = diag * e + fb;
                    let cost = base + zc * zc + penalty[s * k + t];
                    if cost < next[t] {
                        next[t] = cost;
                        back[c * k + t] = s as u32;
                    }
                }
            }
            std::mem::swap(&mut dp, &mut next);
        }

        // Backtrack the winning path. Ties resolve to the smallest state index.
        let mut best = 0usize;
        for s in 1..k {
            if dp[s] < dp[best] {
                best = s;
            }
        }
        for c in (0..cols).rev() {
            codes[r * cols + c] = best as u32;
            best = back[c * k + best] as usize;
        }
        for chunk in 0..chunks {
            let last = (chunk + 1) * chunk_len - 1;
            index[r * chunks + chunk] = codes[r * cols + last.min(cols - 1)];
        }
    }

    Piece::new(
        AlgorithmId::MlDsa65,
        "unassigned",
        UnitId::nil(),
        w.shape.clone(),
        bpw,
        cfg.codebook_id,
        cfg.chunk_len as u32,
        codes,
        scales,
        index,
    )
    .map_err(QuantError::from)
}

/// Reference decoder: exact inverse of [`trellis_encode`]. Only `codes`,
/// `scales`, `shape`, `width`, `codebook_id` and `chunk_len` are used; the
/// `index` array is not consulted.
pub fn decode_codes(
    codes: &[u32],
    scales: &[f32],
    shape: &[usize],
    bpw: Bpw,
    codebook_id: u64,
    chunk_len: usize,
) -> Result<Tensor, QuantError> {
    if shape.len() != 2 {
        return Err(QuantError::invalid_shape(
            shape,
            "expected a 2D weight matrix",
        ));
    }
    let (rows, cols) = (shape[0], shape[1]);
    if rows == 0 || cols == 0 {
        return Err(QuantError::Empty);
    }
    if chunk_len == 0 {
        return Err(QuantError::InvalidChunkLen(chunk_len));
    }
    let cfg = TrellisConfig::for_bpw(bpw)?;
    if cfg.codebook_id != codebook_id {
        return Err(QuantError::InvalidCodebook(codebook_id, bpw.as_f32()));
    }
    let levels = cfg.levels();
    let max_code = cfg.max_code();
    let expected_codes = rows
        .checked_mul(cols)
        .ok_or_else(|| QuantError::invalid_shape(shape, "row*col element count overflow"))?;
    if codes.len() != expected_codes {
        return Err(QuantError::invalid_shape(
            shape,
            format!(
                "expected {expected_codes} codes for shape {shape:?}, got {}",
                codes.len()
            ),
        ));
    }
    let chunks = cols.div_ceil(chunk_len);
    let expected_scales = rows
        .checked_mul(chunks)
        .ok_or_else(|| QuantError::invalid_shape(shape, "row*chunk scale count overflow"))?;
    if scales.len() != expected_scales {
        return Err(QuantError::invalid_shape(
            shape,
            format!("expected {expected_scales} scales, got {}", scales.len()),
        ));
    }
    for &s in scales {
        if !s.is_finite() || s <= 0.0 {
            return Err(QuantError::NonFinite("scale".to_owned()));
        }
    }

    let mut data = Vec::with_capacity(codes.len());
    for c in codes {
        if *c >= max_code {
            return Err(QuantError::CodeOutOfRange {
                code: *c,
                max: max_code,
            });
        }
    }
    for r in 0..rows {
        for c in 0..cols {
            let scale = scales[r * chunks + c / chunk_len];
            data.push((f64::from(scale) * levels[codes[r * cols + c] as usize]) as f32);
        }
    }
    Tensor::new(shape.to_vec(), data).map_err(QuantError::from)
}

/// Decode a piece produced by [`trellis_encode`], recovering the trellis
/// configuration from the piece header.
pub fn decode_piece(piece: &Piece) -> Result<Tensor, QuantError> {
    let cfg = TrellisConfig::from_piece_header(&piece.header)?;
    decode_codes(
        &piece.codes,
        &piece.scales,
        &piece.header.shape,
        piece.header.width,
        piece.header.codebook_id,
        cfg.chunk_len,
    )
}

/// Exclusive upper bound on the code values of a piece, for the server-side
/// structural code check.
pub fn max_code_for(piece: &Piece) -> Result<u32, QuantError> {
    Ok(TrellisConfig::from_piece_header(&piece.header)?.max_code())
}

/// Small deterministic LCG for tests and fixtures; no external RNG needed.
#[cfg(test)]
pub(crate) struct Lcg(u64);

#[cfg(test)]
impl Lcg {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }
    /// Deterministic value in (-1, 1).
    pub(crate) fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as f32 / 1_073_741_824.0 - 1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Correlated 16x64 fixture: a decaying random walk per row.
    pub(crate) fn correlated_weights() -> Tensor {
        let mut rng = Lcg::new(0x1234_5678_9abc_def1);
        let mut data = Vec::with_capacity(16 * 64);
        for _ in 0..16 {
            let mut prev = rng.next_f32() * 0.5;
            data.push(prev);
            for _ in 1..64 {
                prev = 0.9 * prev + 0.25 * rng.next_f32();
                data.push(prev);
            }
        }
        Tensor::new(vec![16, 64], data).unwrap()
    }

    /// Lower-triangular Cholesky factor of a banded Hessian: H = L L^T with
    /// unit diagonal and 0.6 sub-diagonal coupling.
    fn banded_chol(cols: usize) -> Tensor {
        let mut l = vec![0.0f32; cols * cols];
        for i in 0..cols {
            l[i * cols + i] = 1.0;
            if i > 0 {
                l[i * cols + (i - 1)] = 0.6;
            }
        }
        Tensor::new(vec![cols, cols], l).unwrap()
    }

    /// Hessian-weighted MSE numerator e^T H e.
    fn weighted_error(w: &Tensor, wq: &Tensor, h: &Tensor) -> f64 {
        let n = h.shape[0];
        let mut num = 0.0;
        for i in 0..wq.shape[0] {
            for a in 0..n {
                let ea = f64::from(wq.data[i * n + a]) - f64::from(w.data[i * n + a]);
                if ea == 0.0 {
                    continue;
                }
                for b in 0..n {
                    let eb = f64::from(wq.data[i * n + b]) - f64::from(w.data[i * n + b]);
                    num += ea * f64::from(h.data[a * n + b]) * eb;
                }
            }
        }
        num
    }

    /// Naive uniform rounding baseline on the same per-chunk grid extent.
    fn uniform_rounding(w: &Tensor, k: usize) -> Tensor {
        let (_, cols) = (w.shape[0], w.shape[1]);
        let chunk_len = 16;
        let chunks = cols.div_ceil(chunk_len);
        let half = (k as f64 - 1.0) / 2.0;
        let mut data = vec![0.0f32; w.data.len()];
        for r in 0..w.shape[0] {
            for chunk in 0..chunks {
                let lo = chunk * chunk_len;
                let hi = (lo + chunk_len).min(cols);
                let absmax = w.data[r * cols + lo..r * cols + hi]
                    .iter()
                    .fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
                let scale = (absmax / half).max(1e-12);
                for c in lo..hi {
                    let q = (f64::from(w.data[r * cols + c]) / scale).round();
                    data[r * cols + c] = (q.clamp(-half, half) * scale) as f32;
                }
            }
        }
        Tensor::new(w.shape.clone(), data).unwrap()
    }

    #[test]
    fn encode_decode_roundtrip_is_exact_and_deterministic() {
        for bpw_val in [1.5f32, 2.0, 3.0, 4.0] {
            let bpw = Bpw::new(bpw_val).unwrap();
            let w = correlated_weights();
            let chol = banded_chol(64);
            let piece = trellis_encode(&w, &chol, bpw).unwrap();
            piece.verify_digests().unwrap();

            let cfg = TrellisConfig::for_bpw(bpw).unwrap();
            assert!(piece.codes.iter().all(|&c| c < cfg.max_code()));
            assert_eq!(piece.header.chunk_len as usize, cfg.chunk_len);
            assert!(piece.scales.iter().all(|&s| s.is_finite() && s > 0.0));
            assert_eq!(max_code_for(&piece).unwrap(), cfg.max_code());

            let decoded = decode_piece(&piece).unwrap();
            assert_eq!(decoded.shape, vec![16, 64]);

            // Exact inversion of codes and scales, byte-identical across runs.
            let again = trellis_encode(&w, &chol, bpw).unwrap();
            assert_eq!(piece.codes, again.codes);
            assert_eq!(piece.scales, again.scales);
            assert_eq!(piece.index, again.index);
            let decoded2 = decode_piece(&again).unwrap();
            assert_eq!(decoded.data, decoded2.data);

            // Reconstructed weights equal scale * level[code] exactly.
            let levels = cfg.levels();
            let chunks = 64 / cfg.chunk_len;
            for r in 0..16 {
                for c in 0..64 {
                    let expect = f64::from(piece.scales[r * chunks + c / cfg.chunk_len])
                        * levels[piece.codes[r * 64 + c] as usize];
                    assert_eq!(f64::from(decoded.data[r * 64 + c]), expect as f32 as f64);
                }
            }
        }
    }

    #[test]
    fn trellis_beats_uniform_rounding_under_whitened_metric() {
        let w = correlated_weights();
        let chol = banded_chol(64);
        // The encoder's whitened cost is exactly ||D e||^2 where D is the
        // unit-diagonal bidiagonal part of the supplied factor, i.e. the
        // quadratic form M = D^T D. Build that metric explicitly and verify
        // the Viterbi path beats the naive per-chunk rounding baseline.
        let mut m = vec![0.0f64; 64 * 64];
        for i in 0..64 {
            m[i * 64 + i] += 1.0;
            if i > 0 {
                let d = f64::from(chol.data[i * 64 + (i - 1)]);
                m[(i - 1) * 64 + (i - 1)] += d * d;
                m[i * 64 + (i - 1)] += d;
                m[(i - 1) * 64 + i] += d;
            }
        }
        let h = Tensor::new(vec![64, 64], m.iter().map(|&v| v as f32).collect()).unwrap();

        for bpw_val in [2.0f32, 3.0, 4.0] {
            let bpw = Bpw::new(bpw_val).unwrap();
            let k = TrellisConfig::for_bpw(bpw).unwrap().num_states();
            let piece = trellis_encode(&w, &chol, bpw).unwrap();
            let wq = decode_piece(&piece).unwrap();
            let base = uniform_rounding(&w, k);

            let err = weighted_error(&w, &wq, &h);
            let baseline = weighted_error(&w, &base, &h);
            assert!(
                err < baseline,
                "bpw {bpw_val}: trellis {err} should beat uniform rounding {baseline}"
            );
            assert!(err.is_finite() && err >= 0.0);
        }
    }

    #[test]
    fn encode_rejects_malformed_input_without_panicking() {
        let w = correlated_weights();
        let chol = banded_chol(64);
        let bpw = Bpw::new(2.0).unwrap();

        let flat = Tensor::new(vec![1024], vec![0.0; 1024]).unwrap();
        assert!(trellis_encode(&flat, &chol, bpw).is_err());
        let wrong_cols = Tensor::new(vec![4, 4], vec![0.0; 16]).unwrap();
        assert!(trellis_encode(&wrong_cols, &chol, bpw).is_err());
        let nonsquare = Tensor::new(vec![4, 5], vec![0.0; 20]).unwrap();
        assert!(trellis_encode(&w, &nonsquare, bpw).is_err());
        let mut nan_w = w.clone();
        nan_w.data[7] = f32::NAN;
        assert!(matches!(
            trellis_encode(&nan_w, &chol, bpw),
            Err(QuantError::NonFinite(_))
        ));
        let empty = Tensor::new(vec![0, 4], vec![]).unwrap();
        assert!(matches!(
            trellis_encode(&empty, &chol, bpw),
            Err(QuantError::Empty)
        ));
    }

    #[test]
    fn decode_rejects_malformed_pieces() {
        let w = correlated_weights();
        let chol = banded_chol(64);
        let bpw = Bpw::new(3.0).unwrap();
        let piece = trellis_encode(&w, &chol, bpw).unwrap();

        let mut bad_code = piece.clone();
        bad_code.codes[0] = TrellisConfig::for_bpw(bpw).unwrap().max_code();
        assert!(matches!(
            decode_piece(&bad_code),
            Err(QuantError::CodeOutOfRange { .. })
        ));

        let mut bad_scale = piece.clone();
        bad_scale.scales[3] = -1.0;
        assert!(matches!(
            decode_piece(&bad_scale),
            Err(QuantError::NonFinite(_))
        ));

        let mut short_codes = piece.clone();
        short_codes.codes.pop();
        assert!(decode_piece(&short_codes).is_err());

        let mut wrong_bpw = piece.clone();
        wrong_bpw.header.width = Bpw::new(2.0).unwrap();
        assert!(matches!(
            decode_piece(&wrong_bpw),
            Err(QuantError::InvalidCodebook(..))
        ));

        let rank1 = decode_codes(
            &piece.codes,
            &piece.scales,
            &[1024],
            bpw,
            piece.header.codebook_id,
            16,
        );
        assert!(rank1.is_err());
    }

    #[test]
    fn trellis_encode_matches_pinned_reference_digests() {
        let pins = [
            (
                16usize,
                64usize,
                1.5f32,
                "65b6ab139abad2ef04ea24f5ede88ad38258704e0f063e05bafad30af83cb95a",
            ),
            (
                16,
                64,
                2.0,
                "06751d6d6d654b3705432dc62334ab1f7fa0efa7f66775b5cc7ccc7f9f78f758",
            ),
            (
                16,
                64,
                3.0,
                "ef9f2daf8457edc0475aee42123ad89d7ce070081c50f8df50de01ff1c12d15a",
            ),
            (
                16,
                64,
                4.0,
                "67f004414e873c9e8d14eaf0f60ad4aee3ed0ef53f6db9018ff10d55d1a657ae",
            ),
            (
                8,
                37,
                1.5,
                "6bfc3a7a707fb42e7be8909f6b4ecfcd8059f7c063fcc6500a739936bdd620cf",
            ),
            (
                8,
                37,
                2.0,
                "dd1cc50814735920305809a54953abd175c85137c2117e946da23c666b8c1195",
            ),
            (
                8,
                37,
                3.0,
                "351a326a5e94d8e139ff0fac1fe6b4cb7242d176a7edadfc61a878fd5c49a522",
            ),
            (
                8,
                37,
                4.0,
                "8bf5d3c2e944fae7bfaedd758a81da84474bf1b68113575c1134116b36734b24",
            ),
            (
                32,
                129,
                1.5,
                "d00555bb482c6ae00b63e97897d76039f48c166809269ce6953d553965def929",
            ),
            (
                32,
                129,
                2.0,
                "e247752d1d542bce17a7e40dadefb6a66ca83e4ca2f34b0412a9d3c705d13122",
            ),
            (
                32,
                129,
                3.0,
                "6cf54c1e6ab0d4fba13b12b6bfc5f37c1a516033b8cb38de0d435d2a2fdc79c1",
            ),
            (
                32,
                129,
                4.0,
                "85a09c8418ca3b23e4b29cc9ce19d665cf2a656d74dee172262dc6efd113e9f2",
            ),
        ];
        for (rows, cols, bpw_val, expected) in pins {
            let mut wdata = Vec::with_capacity(rows * cols);
            for i in 0..rows * cols {
                let x = ((i * 2654435761) % 1009) as f32 / 1009.0 - 0.5;
                wdata.push(x * 2.0 + (i % 17) as f32 * 0.03);
            }
            let w = Tensor::new(vec![rows, cols], wdata).unwrap();
            let mut h = vec![0.0f32; cols * cols];
            for i in 0..cols {
                h[i * cols + i] = 1.5;
                if i > 0 {
                    h[i * cols + i - 1] = 0.25;
                }
            }
            let chol = Tensor::new(vec![cols, cols], h).unwrap();
            let piece = trellis_encode(&w, &chol, Bpw::new(bpw_val).unwrap()).unwrap();
            let digest: String = piece
                .piece_blake3()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            assert_eq!(
                digest, expected,
                "pinned trellis digest for {rows}x{cols} at {bpw_val} bpw"
            );
        }
    }

    #[test]
    fn decode_piece_rejects_overflow_shapes_without_panicking() {
        let bpw = Bpw::new(2.0).unwrap();
        let w = Tensor::new(vec![4, 4], vec![0.25; 16]).unwrap();
        let mut h = Tensor::zeros(vec![4, 4]);
        for i in 0..4 {
            h.data[i * 4 + i] = 1.0;
        }
        let base = trellis_encode(&w, &h, bpw).unwrap();
        for bad_shape in [
            vec![usize::MAX / 2 + 1, 4],
            vec![1usize << 36, 1usize << 32],
            vec![usize::MAX, 2],
        ] {
            let mut p = base.clone();
            p.header.shape = bad_shape.clone();
            p.codes.clear();
            p.scales.clear();
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| decode_piece(&p)));
            match r {
                Ok(Ok(_)) => panic!("overflow shape {bad_shape:?} decoded as Ok"),
                Ok(Err(_)) => {}
                Err(_) => panic!("overflow shape {bad_shape:?} PANICKED in decode_piece"),
            }
        }
    }
}
