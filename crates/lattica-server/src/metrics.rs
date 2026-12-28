use std::sync::atomic::{AtomicU64, Ordering};

use sqlx::SqlitePool;

/// Lightweight process counters. Deliberately not a global Prometheus
/// registry: the coordinator renders `/metrics` on demand from these plus
/// live database gauges.
#[derive(Debug, Default)]
pub struct Metrics {
    pub workers_registered: AtomicU64,
    pub jobs_created: AtomicU64,
    pub leases_issued: AtomicU64,
    pub pieces_accepted: AtomicU64,
    pub pieces_rejected: AtomicU64,
    pub blobs_stored: AtomicU64,
}

async fn count(pool: &SqlitePool, table: &str) -> i64 {
    sqlx::query_scalar::<_, i64>(sqlx::AssertSqlSafe(format!("SELECT COUNT(*) FROM {table}")))
        .fetch_one(pool)
        .await
        .unwrap_or(0)
}

pub async fn render(pool: &SqlitePool, metrics: &Metrics) -> String {
    let workers = count(pool, "workers").await;
    let jobs = count(pool, "jobs").await;
    let units_total = count(pool, "units").await;
    let units_verified =
        sqlx::query_scalar::<_, i64>("SELECT COUNT(*) FROM units WHERE verified = 1")
            .fetch_one(pool)
            .await
            .unwrap_or(0);
    let active_leases = sqlx::query_scalar::<_, i64>(
        "SELECT COUNT(*) FROM leases WHERE active = 1 AND expires_at > strftime('%s','now')",
    )
    .fetch_one(pool)
    .await
    .unwrap_or(0);

    let mut out = String::new();
    let mut counter = |name: &str, help: &str, value: u64| {
        out.push_str(&format!(
            "# HELP {name} {help}\n# TYPE {name} counter\n{name} {value}\n"
        ));
    };
    counter(
        "lattica_workers_registered_total",
        "workers registered with the coordinator",
        metrics.workers_registered.load(Ordering::Relaxed),
    );
    counter(
        "lattica_jobs_created_total",
        "jobs created",
        metrics.jobs_created.load(Ordering::Relaxed),
    );
    counter(
        "lattica_leases_issued_total",
        "leases issued",
        metrics.leases_issued.load(Ordering::Relaxed),
    );
    counter(
        "lattica_pieces_accepted_total",
        "pieces accepted",
        metrics.pieces_accepted.load(Ordering::Relaxed),
    );
    counter(
        "lattica_pieces_rejected_total",
        "pieces rejected",
        metrics.pieces_rejected.load(Ordering::Relaxed),
    );
    counter(
        "lattica_blobs_stored_total",
        "blobs stored",
        metrics.blobs_stored.load(Ordering::Relaxed),
    );
    out.push_str(&format!(
        "# HELP lattica_workers_total workers in the database\n# TYPE lattica_workers_total gauge\nlattica_workers_total {workers}\n\
         # HELP lattica_jobs_total jobs in the database\n# TYPE lattica_jobs_total gauge\nlattica_jobs_total {jobs}\n\
         # HELP lattica_units_total units across all jobs\n# TYPE lattica_units_total gauge\nlattica_units_total {units_total}\n\
         # HELP lattica_units_verified_total verified units\n# TYPE lattica_units_verified_total gauge\nlattica_units_verified_total {units_verified}\n\
         # HELP lattica_active_leases currently active leases\n# TYPE lattica_active_leases gauge\nlattica_active_leases {active_leases}\n"
    ));
    out
}
