//! reverie-api — Entry point.
//!
//! Initialises tracing, loads configuration, builds the axum router, and
//! starts the HTTP server with graceful shutdown on SIGINT / SIGTERM.

mod config;
mod error;

use anyhow::Context;
use axum::Router;
use std::sync::Arc;
use tracing_subscriber::EnvFilter;

/// Shared application state accessible from all request handlers.
#[allow(dead_code)]
struct AppState {
    /// Loaded configuration (the DB pool will be added in Phase 2).
    config: config::Config,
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

    // Build shared application state.
    let state = Arc::new(AppState {
        config: config.clone(),
    });

    // Build the axum router with a single health-check route.
    let app = Router::new()
        .route("/health", axum::routing::get(health_check))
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
