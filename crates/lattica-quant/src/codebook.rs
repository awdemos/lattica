use lattica_core::{Bpw, PieceHeader};

use crate::QuantError;

/// Domain separator for the QTIP-style trellis quantizer family. The codebook
/// id for a given width is `CODEBOOK_BASE ^ bpw_hundredths`, which makes the
/// id recover the trellis family and width deterministically.
const CODEBOOK_BASE: u64 = 0x5154_4950_0001;

/// Minimum and maximum symbol alphabet size. The cap keeps the number of
/// Viterbi states (one per symbol) at most 64, well under the 1024 budget.
const MIN_LEVELS: usize = 2;
const MAX_LEVELS: usize = 64;

/// Maximum chunk length accepted in a piece header.
pub const MAX_CHUNK_LEN: usize = 1024;

/// Deterministic trellis quantizer configuration derived from a bit-width.
///
/// The trellis uses one state per scalar symbol (`num_states == levels`),
/// `state_bits` records the bit width of that state, and the encoder runs
/// Viterbi over chunks of `chunk_len` columns (chunks only select the active
/// scale; the trellis path itself spans the whole row).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrellisConfig {
    pub codebook_id: u64,
    pub state_bits: u32,
    pub chunk_len: usize,
    pub seed: u64,
}

impl TrellisConfig {
    /// Default chunk length for a new config.
    pub const DEFAULT_CHUNK_LEN: usize = 16;

    pub fn for_bpw(bpw: Bpw) -> Result<Self, QuantError> {
        let levels = levels_for_bpw(bpw);
        let codebook_id = CODEBOOK_BASE ^ u64::from(bpw.as_hundredths());
        Ok(Self {
            codebook_id,
            state_bits: state_bits_for(levels),
            chunk_len: Self::DEFAULT_CHUNK_LEN,
            seed: derive_seed(codebook_id),
        })
    }

    /// Reconstruct the encoder config from a piece header. The header stores
    /// `codebook_id`, `width` and `chunk_len`; the random-looking `seed` is a
    /// pure function of the codebook id, so encoder and decoder always agree
    /// without any side channel.
    pub fn from_piece_header(header: &PieceHeader) -> Result<Self, QuantError> {
        if header.chunk_len == 0 || header.chunk_len as usize > MAX_CHUNK_LEN {
            return Err(QuantError::InvalidChunkLen(header.chunk_len as usize));
        }
        let canonical = Self::for_bpw(header.width)?;
        if canonical.codebook_id != header.codebook_id {
            return Err(QuantError::InvalidCodebook(
                header.codebook_id,
                header.width.as_f32(),
            ));
        }
        Ok(Self {
            codebook_id: header.codebook_id,
            state_bits: canonical.state_bits,
            chunk_len: header.chunk_len as usize,
            seed: derive_seed(header.codebook_id),
        })
    }

    /// Number of scalar quantization levels, i.e. the trellis state count.
    pub fn num_states(&self) -> usize {
        levels_for_width(self.codebook_id ^ CODEBOOK_BASE)
    }

    /// Exclusive upper bound on emitted code values. The encoder emits the
    /// raw next-symbol index, so every code is `< max_code()`.
    pub fn max_code(&self) -> u32 {
        self.num_states() as u32
    }

    /// Deterministic uniform scalar level table, in ascending order:
    /// `-(k-1)/2, ..., (k-1)/2`. The per-chunk f32 scale maps the unit-spaced
    /// grid onto the actual weight range. A uniform grid is the right choice
    /// here: at these alphabet sizes it is near the Lloyd-Max optimum for
    /// smooth sources, and the trellis gain comes from sequence-level Viterbi
    /// optimization under the whitened metric, not from companding.
    pub fn levels(&self) -> Vec<f64> {
        let k = self.num_states();
        let half = (k as f64 - 1.0) / 2.0;
        (0..k).map(|i| i as f64 - half).collect()
    }
}

/// Symbol alphabet size for a bit-width: `max(2, round(2^bpw))` capped at 64.
/// At 1.5 bpw this gives 3 levels (`log2(3) ≈ 1.585` scalar bits), keeping the
/// 1.5-bit rung distinct from 2.0 bpw (4 levels).
pub fn levels_for_bpw(bpw: Bpw) -> usize {
    levels_for_width(u64::from(bpw.as_hundredths()))
}

fn levels_for_width(hundredths: u64) -> usize {
    let bpw = hundredths as f64 / 100.0;
    let raw = (2.0f64).powf(bpw).round() as usize;
    raw.clamp(MIN_LEVELS, MAX_LEVELS)
}

fn state_bits_for(states: usize) -> u32 {
    states.next_power_of_two().trailing_zeros()
}

/// SplitMix64 finalizer, used both to derive the deterministic seed and to
/// build the tiny deterministic transition penalty table.
pub(crate) fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn derive_seed(codebook_id: u64) -> u64 {
    splitmix64(codebook_id ^ 0xD1B5_4A32_D192_ED03) | 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_is_deterministic_and_roundtrips_header() {
        let bpw = Bpw::new(3.0).unwrap();
        let cfg = TrellisConfig::for_bpw(bpw).unwrap();
        assert_eq!(cfg, TrellisConfig::for_bpw(bpw).unwrap());
        assert_eq!(cfg.num_states(), 8);
        assert_eq!(cfg.state_bits, 3);
        assert_eq!(cfg.max_code(), 8);
        assert_eq!(cfg.chunk_len, TrellisConfig::DEFAULT_CHUNK_LEN);

        let header = PieceHeader {
            format_version: lattica_core::PIECE_FORMAT_VERSION,
            unit_id: lattica_core::UnitId::nil(),
            sig_alg: lattica_core::AlgorithmId::MlDsa65,
            key_id: "unassigned".to_owned(),
            shape: vec![2, 4],
            width: bpw,
            codebook_id: cfg.codebook_id,
            chunk_len: cfg.chunk_len as u32,
            sha256: [0; 32],
            blake3: [0; 32],
            xxh64: 0,
        };
        let from_header = TrellisConfig::from_piece_header(&header).unwrap();
        assert_eq!(from_header, cfg);
    }

    #[test]
    fn mismatched_codebook_id_is_rejected() {
        let bpw = Bpw::new(2.0).unwrap();
        let mut header = PieceHeader {
            format_version: lattica_core::PIECE_FORMAT_VERSION,
            unit_id: lattica_core::UnitId::nil(),
            sig_alg: lattica_core::AlgorithmId::MlDsa65,
            key_id: "unassigned".to_owned(),
            shape: vec![1, 1],
            width: bpw,
            codebook_id: 0xdead_beef,
            chunk_len: 16,
            sha256: [0; 32],
            blake3: [0; 32],
            xxh64: 0,
        };
        assert!(matches!(
            TrellisConfig::from_piece_header(&header),
            Err(QuantError::InvalidCodebook(..))
        ));
        header.chunk_len = 0;
        header.codebook_id = TrellisConfig::for_bpw(bpw).unwrap().codebook_id;
        assert!(matches!(
            TrellisConfig::from_piece_header(&header),
            Err(QuantError::InvalidChunkLen(0))
        ));
    }

    #[test]
    fn level_alphabet_covers_requested_bpw_range() {
        assert_eq!(levels_for_bpw(Bpw::new(1.5).unwrap()), 3);
        assert_eq!(levels_for_bpw(Bpw::new(2.0).unwrap()), 4);
        assert_ne!(
            levels_for_bpw(Bpw::new(1.5).unwrap()),
            levels_for_bpw(Bpw::new(2.0).unwrap())
        );
        assert_eq!(levels_for_bpw(Bpw::new(3.0).unwrap()), 8);
        assert_eq!(levels_for_bpw(Bpw::new(4.0).unwrap()), 16);
        assert_eq!(levels_for_bpw(Bpw::new(8.0).unwrap()), MAX_LEVELS);
        assert_eq!(levels_for_bpw(Bpw::new(32.0).unwrap()), MAX_LEVELS);
    }

    #[test]
    fn levels_are_ascending_symmetric_unit_spaced() {
        let cfg = TrellisConfig::for_bpw(Bpw::new(4.0).unwrap()).unwrap();
        let levels = cfg.levels();
        assert_eq!(levels.len(), 16);
        for pair in levels.windows(2) {
            assert!((pair[1] - pair[0] - 1.0).abs() < 1e-12);
        }
        for (lo, hi) in levels.iter().zip(levels.iter().rev()) {
            assert!((lo + hi).abs() < 1e-12);
        }
        assert!((levels[0] + 7.5).abs() < 1e-12);
        assert!((levels[15] - 7.5).abs() < 1e-12);
    }
}
