//! reverie-api — Entry point.
//!
//! Initialises tracing, loads configuration, opens the database, runs
//! migrations, builds the axum router, and starts the HTTP server with
//! graceful shutdown on SIGINT / SIGTERM.

mod config;
mod error;
mod inject;
mod maintenance;
mod memory;
mod proxy;
mod llm;
mod upstream;

use anyhow::Context;
use axum::Router;
use sqlx::PgPool;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use tracing_subscriber::EnvFilter;

/// Shared application state accessible from all request handlers.
pub struct AppState {
    /// Loaded configuration.
    pub config: config::Config,
    /// Shared HTTP client for upstream requests.
    pub http_client: reqwest::Client,
    /// Normalised upstream base URL (e.g. `http://localhost:8080/v1`).
    pub upstream_url: String,
    /// Normalised embedding base URL (e.g. `http://localhost:8080/v1`).
    pub embedding_url: String,
    /// PostgreSQL connection pool.
    pub db: PgPool,
    /// Atomic flag to prevent concurrent maintenance runs.
    pub maintenance_running: AtomicBool,
}

/// Health-check handler.
async fn health_check() -> &'static str {
    "ok"
}

/// Wait for SIGINT (Ctrl+C) or SIGTERM, then log and return.
async fn shutdown_signal() {
    let ctrl_c = async {
        match tokio::signal::ctrl_c().await {
            Ok(()) => tracing::info!("received SIGINT"),
            Err(e) => tracing::error!("failed to install Ctrl+C handler: {e}"),
        }
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
                tracing::info!("received SIGTERM");
            }
            Err(e) => tracing::error!("failed to install SIGTERM handler: {e}"),
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }

    tracing::info!("starting graceful shutdown");
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Initialise structured logging.
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("reverie_api=info")),
        )
        .init();

    // Load configuration.
    let config = config::load().context("failed to load configuration")?;

    if config.meta.model.is_empty() {
        tracing::warn!(
            "meta.model is not configured — consolidation and degradation will be skipped. \
             Set meta.model in config or REVERIE_META_MODEL env var to enable memory creation."
        );
    }

    // Open PostgreSQL pool and apply migrations.
    let db = PgPool::connect(&config.server.database_url)
        .await
        .context("failed to connect to database")?;

    sqlx::migrate!("./migrations")
        .run(&db)
        .await
        .context("failed to run database migrations")?;

    tracing::info!("database ready");

    // Build shared HTTP client.
    let http_client =
        upstream::build_client().context("failed to build HTTP client")?;
    let upstream_url = upstream::build_url(&config.upstream.chat_base_url, "");
    let embedding_url = upstream::build_url(&config.embedding.base_url, "");

    // Build shared application state.
    let state = Arc::new(AppState {
        config: config.clone(),
        http_client,
        upstream_url,
        embedding_url,
        db,
        maintenance_running: AtomicBool::new(false),
    });

    // Build the axum router.
    // The chat route must be registered BEFORE the catch-all.
    let app = Router::new()
        .route("/v1/chat/completions", axum::routing::post(proxy::chat::handle))
        .route("/health", axum::routing::get(health_check))
        .route("/v1/{*path}", axum::routing::any(proxy::passthrough::handle))
        .with_state(state);

    // Bind and serve.
    let addr = &config.server.listen;
    tracing::info!("listening on {addr}");

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .context("failed to bind TCP listener")?;

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("server error")?;

    Ok(())
}