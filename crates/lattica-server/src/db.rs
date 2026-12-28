use std::str::FromStr;

use sqlx::sqlite::{SqliteConnectOptions, SqlitePool, SqlitePoolOptions};

use crate::error::Result;

/// Open (creating if needed) the SQLite pool for `database_url`. In-memory
/// URLs are pinned to a single connection so the schema survives.
pub async fn connect(database_url: &str) -> Result<SqlitePool> {
    let options = SqliteConnectOptions::from_str(database_url)?
        .create_if_missing(true)
        .foreign_keys(true)
        .journal_mode(sqlx::sqlite::SqliteJournalMode::Wal)
        .busy_timeout(std::time::Duration::from_secs(30));
    let mut pool_options = SqlitePoolOptions::new().max_connections(8);
    if database_url.contains(":memory:") {
        pool_options = pool_options.max_connections(1);
    }
    let pool = pool_options.connect_with(options).await?;
    Ok(pool)
}

/// Create the schema. Statements run one at a time (SQLite has no
/// transactional DDL convenience here and dynamic `sqlx` executes singly).
pub async fn migrate(pool: &SqlitePool) -> Result<()> {
    const STATEMENTS: &[&str] = &[
        "CREATE TABLE IF NOT EXISTS workers (
            worker_id TEXT PRIMARY KEY,
            key_id TEXT NOT NULL UNIQUE,
            public_key BLOB NOT NULL,
            sig_alg TEXT NOT NULL,
            label TEXT NOT NULL,
            caps TEXT NOT NULL,
            reputation REAL NOT NULL DEFAULT 0.0,
            completed_units INTEGER NOT NULL DEFAULT 0,
            verified_units INTEGER NOT NULL DEFAULT 0,
            mismatches INTEGER NOT NULL DEFAULT 0,
            tier TEXT NOT NULL DEFAULT 'new',
            adaptive_batch INTEGER NOT NULL DEFAULT 32,
            created_at INTEGER NOT NULL
        )",
        "CREATE TABLE IF NOT EXISTS sessions (
            token_hash TEXT PRIMARY KEY,
            worker_id TEXT NOT NULL,
            created_at INTEGER NOT NULL
        )",
        "CREATE INDEX IF NOT EXISTS idx_sessions_worker ON sessions(worker_id)",
        "CREATE TABLE IF NOT EXISTS challenges (
            challenge_id TEXT PRIMARY KEY,
            worker_id TEXT NOT NULL,
            challenge BLOB NOT NULL,
            expires_at INTEGER NOT NULL,
            consumed INTEGER NOT NULL DEFAULT 0
        )",
        "CREATE TABLE IF NOT EXISTS jobs (
            job_id TEXT PRIMARY KEY,
            job_json TEXT NOT NULL,
            status TEXT NOT NULL
        )",
        "CREATE TABLE IF NOT EXISTS units (
            unit_id TEXT PRIMARY KEY,
            job_id TEXT NOT NULL,
            unit_json TEXT NOT NULL,
            width INTEGER NOT NULL,
            is_canary INTEGER NOT NULL DEFAULT 0,
            verified INTEGER NOT NULL DEFAULT 0,
            weights_blob TEXT NOT NULL,
            hessian_blob TEXT NOT NULL,
            baseline REAL,
            known_codes TEXT
        )",
        "CREATE INDEX IF NOT EXISTS idx_units_job ON units(job_id)",
        "CREATE TABLE IF NOT EXISTS leases (
            lease_id TEXT PRIMARY KEY,
            job_id TEXT NOT NULL,
            worker_id TEXT NOT NULL,
            unit_ids TEXT NOT NULL,
            issued_at INTEGER NOT NULL,
            expires_at INTEGER NOT NULL,
            active INTEGER NOT NULL DEFAULT 1,
            batch_nonce TEXT NOT NULL
        )",
        "CREATE INDEX IF NOT EXISTS idx_leases_worker ON leases(worker_id)",
        "CREATE TABLE IF NOT EXISTS assignments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unit_id TEXT NOT NULL,
            worker_id TEXT NOT NULL,
            lease_id TEXT NOT NULL,
            active INTEGER NOT NULL DEFAULT 1,
            accepted INTEGER NOT NULL DEFAULT 0
        )",
        "CREATE INDEX IF NOT EXISTS idx_assignments_unit ON assignments(unit_id)",
        "CREATE INDEX IF NOT EXISTS idx_assignments_lease ON assignments(lease_id)",
        "CREATE TABLE IF NOT EXISTS pieces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unit_id TEXT NOT NULL,
            worker_id TEXT NOT NULL,
            key_id TEXT NOT NULL,
            piece_blake3 TEXT NOT NULL,
            codes_sha256 TEXT NOT NULL,
            width INTEGER NOT NULL,
            proxy_error REAL,
            path TEXT NOT NULL,
            accepted INTEGER NOT NULL DEFAULT 0,
            canonical INTEGER NOT NULL DEFAULT 0,
            created_at INTEGER NOT NULL
        )",
        "CREATE INDEX IF NOT EXISTS idx_pieces_unit ON pieces(unit_id)",
        "CREATE TABLE IF NOT EXISTS revoked_keys (
            key_id TEXT PRIMARY KEY,
            reason TEXT NOT NULL,
            added_at INTEGER NOT NULL
        )",
        "CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )",
        "CREATE TABLE IF NOT EXISTS releases (
            job_id TEXT PRIMARY KEY,
            release_json TEXT NOT NULL
        )",
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_pieces_unique_accept ON pieces(unit_id, worker_id) WHERE accepted = 1",
    ];
    for statement in STATEMENTS {
        sqlx::query(sqlx::AssertSqlSafe(statement.to_string()))
            .execute(pool)
            .await?;
    }
    Ok(())
}

/// Validate a 64-character lowercase-hex SHA-256 key.
pub fn is_sha256_key(key: &str) -> bool {
    key.len() == 64
        && key
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}
