//! Lattica coordinator: worker registration, job/unit orchestration, signed
//! leases, piece verification, blob serving, and release publication.

mod dashboard;
mod db;
mod error;
mod keys;
mod metrics;
mod publish;
mod state;
mod store;

pub mod api;

pub use error::{Result, ServerError};
pub use state::{Coordinator, ServerConfig};
