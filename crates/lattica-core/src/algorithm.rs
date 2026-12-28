use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

use crate::CoreError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AlgorithmId {
    #[serde(rename = "ml-dsa-65")]
    MlDsa65,
    #[serde(rename = "ml-dsa-87")]
    MlDsa87,
    #[serde(rename = "slh-dsa-shake-128f")]
    SlhDsaShake128f,
    #[serde(rename = "ml-kem-768")]
    MlKem768,
    #[serde(rename = "ed25519")]
    Ed25519,
    #[serde(rename = "composite-ed25519-ml-dsa-65")]
    CompositeEd25519MlDsa65,
}

impl AlgorithmId {
    pub const ALL: [Self; 6] = [
        Self::MlDsa65,
        Self::MlDsa87,
        Self::SlhDsaShake128f,
        Self::MlKem768,
        Self::Ed25519,
        Self::CompositeEd25519MlDsa65,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MlDsa65 => "ml-dsa-65",
            Self::MlDsa87 => "ml-dsa-87",
            Self::SlhDsaShake128f => "slh-dsa-shake-128f",
            Self::MlKem768 => "ml-kem-768",
            Self::Ed25519 => "ed25519",
            Self::CompositeEd25519MlDsa65 => "composite-ed25519-ml-dsa-65",
        }
    }

    pub const fn is_signature(self) -> bool {
        !matches!(self, Self::MlKem768)
    }
}

impl fmt::Display for AlgorithmId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AlgorithmId {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|alg| alg.as_str() == s)
            .ok_or_else(|| CoreError::InvalidAlgorithm(s.to_owned()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AeadAlgorithm {
    XChaCha20Poly1305,
    Aes256Gcm,
}
