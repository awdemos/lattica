use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

use crate::CoreError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bpw(u16);

impl Bpw {
    pub fn new(value: f32) -> Result<Self, CoreError> {
        if !value.is_finite() || !(0.25..=32.0).contains(&value) {
            return Err(CoreError::InvalidBpw(value));
        }
        let hundredths = value * 100.0;
        let rounded = hundredths.round();
        if (hundredths - rounded).abs() > 1e-3 || rounded < 25.0 || rounded > 3200.0 {
            return Err(CoreError::InvalidBpw(value));
        }
        Ok(Self(rounded as u16))
    }

    pub const fn from_hundredths(value: u16) -> Result<Self, CoreError> {
        if value < 25 || value > 3200 {
            return Err(CoreError::InvalidBpw(value as f32 / 100.0));
        }
        Ok(Self(value))
    }

    pub fn as_f32(self) -> f32 {
        f32::from(self.0) / 100.0
    }

    pub const fn as_hundredths(self) -> u16 {
        self.0
    }

    pub fn budget_key(self) -> String {
        format!("{:.2}", self.as_f32())
    }
}

impl fmt::Display for Bpw {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.as_f32())
    }
}

impl FromStr for Bpw {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let value: f32 = s
            .parse()
            .map_err(|_| CoreError::InvalidBpwText(s.to_owned()))?;
        Self::new(value)
    }
}

impl Serialize for Bpw {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_f32(self.as_f32())
    }
}

impl<'de> Deserialize<'de> for Bpw {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = f32::deserialize(deserializer)?;
        Self::new(value).map_err(serde::de::Error::custom)
    }
}
