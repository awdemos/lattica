use std::net::SocketAddr;
use std::path::PathBuf;

use clap::Parser;
use rand::RngCore;

#[derive(Parser, Debug)]
#[command(
    name = "lattica-server",
    about = "Lattica post-quantum quantization coordinator"
)]
struct Args {
    /// Address to bind, host:port.
    #[arg(long, default_value = "127.0.0.1:8080")]
    bind: SocketAddr,

    /// SQLite database URL (or `:memory:`).
    #[arg(long, default_value = "sqlite:lattica.db")]
    database_url: String,

    /// Directory for keys, blobs, pieces, and releases.
    #[arg(long, default_value = "./lattica-data")]
    store_dir: PathBuf,

    /// Public base URL used to build signed blob URLs.
    #[arg(long)]
    public_url: Option<String>,
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let mut blob_url_secret = vec![0u8; 32];
    rand::rngs::OsRng.fill_bytes(&mut blob_url_secret);

    let config = lattica_server::ServerConfig {
        bind_addr: args.bind,
        database_url: args.database_url,
        store_dir: args.store_dir,
        public_base_url: args.public_url.clone(),
        blob_url_secret,
        ..Default::default()
    };

    let coordinator = match lattica_server::Coordinator::new(config).await {
        Ok(c) => c,
        Err(e) => {
            tracing::error!("coordinator init failed: {e}");
            std::process::exit(1);
        }
    };

    let root_fingerprint = lattica_core::sha256_hex(coordinator.release_root_public_key());
    tracing::info!(
        root_key_fingerprint = %&root_fingerprint[..16],
        bind = %args.bind,
        "lattica coordinator listening"
    );
    if let Some(url) = &args.public_url {
        tracing::info!(public_url = %url, "public base url for signed blob URLs");
    }

    let listener = match tokio::net::TcpListener::bind(args.bind).await {
        Ok(l) => l,
        Err(e) => {
            tracing::error!("bind {} failed: {e}", args.bind);
            std::process::exit(1);
        }
    };

    if let Err(e) = coordinator
        .serve_with_shutdown(listener, async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
    {
        tracing::error!("server error: {e}");
        std::process::exit(1);
    }
}
