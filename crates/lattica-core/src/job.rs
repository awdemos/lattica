use serde::{Deserialize, Serialize};

use crate::{Bpw, JobId};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum JobStatus {
    Planned,
    Queued,
    Running,
    ReadyToAssemble,
    Completed,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobConfig {
    pub repo: String,
    pub revision: String,
    pub calibration_hash: String,
    pub widths: Vec<Bpw>,
    pub redundancy_percent: u8,
    pub canary_percent: u8,
    pub new_worker_replication: u8,
    pub trusted_worker_replication: u8,
    pub max_proxy_error_ratio: f64,
}

impl Default for JobConfig {
    fn default() -> Self {
        Self {
            repo: String::new(),
            revision: String::new(),
            calibration_hash: String::new(),
            widths: vec![
                Bpw::new(1.5).expect("constant width"),
                Bpw::new(2.0).expect("constant width"),
                Bpw::new(3.0).expect("constant width"),
                Bpw::new(4.0).expect("constant width"),
            ],
            redundancy_percent: 2,
            canary_percent: 1,
            new_worker_replication: 2,
            trusted_worker_replication: 1,
            max_proxy_error_ratio: 2.5,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Job {
    pub id: JobId,
    pub config: JobConfig,
    pub status: JobStatus,
    pub created_at_unix: i64,
    pub manifest_template: String,
}

impl Job {
    pub fn new(config: JobConfig, created_at_unix: i64) -> Self {
        Self {
            id: JobId::new(),
            config,
            status: JobStatus::Planned,
            created_at_unix,
            manifest_template: "lattica-manifest-v1".to_owned(),
        }
    }
}
