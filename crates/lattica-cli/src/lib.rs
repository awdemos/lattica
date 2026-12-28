//! `lattica-cli` library: deterministic fixture planning, offline release
//! verification, and the shared local end-to-end pipeline behind the
//! `lattica quantize` and `lattica demo` subcommands.
//!
//! The binary (`src/main.rs`) is a thin clap wrapper over these pieces.

pub mod fixture;
pub mod pipeline;
pub mod remote;
pub mod verify;

pub use fixture::{
    Calibration, PlannedJob, SplitMix64, SyntheticLayer, build_job_plan,
    build_job_plan_from_tensor_dir, calibrate_for_dim, local_encode_unit, parse_widths,
    synthetic_layers, synthetic_weights,
};
pub use pipeline::{
    LocalPipelineOptions, LocalPipelineReport, WorkerSummaryRow, run_local_pipeline,
};
pub use remote::{authenticated_client, submit_plan};
pub use verify::{
    ReleaseVerificationReport, SHARD_MAGIC, WorkerPubRecord, copy_release_dir,
    count_canonical_pieces_by_key, verify_release_dir,
};
