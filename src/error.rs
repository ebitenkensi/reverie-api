//! Domain error types.
//!
//! Uses `thiserror` for the library layer. The binary layer (`main.rs`) uses
//! `anyhow` for top-level error handling.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;
use thiserror::Error;

use crate::config::ConfigError;

/// Top-level application error type.
///
/// Each variant corresponds to a failure domain in the system.
/// Implements [`IntoResponse`] so handlers can return `AppError` directly.
///
/// # Note
/// `#[allow(dead_code)]` is used because this type will be referenced by
/// handler code added in Phase 1 onward.
#[allow(dead_code)]
#[derive(Error, Debug)]
pub enum AppError {
    /// Configuration loading errors.
    #[error("configuration error: {0}")]
    Config(String),

    /// PostgreSQL / sqlx database errors.
    #[error("database error: {0}")]
    Database(#[from] sqlx::Error),

    /// Upstream communication errors (reqwest failures, non-2xx status).
    #[error("upstream communication error: {0}")]
    Upstream(#[source] Box<dyn std::error::Error + Send + Sync>),

    /// Embedding generation failure.
    #[error("embedding generation failed: {0}")]
    Embedding(String),

    /// Meta-generation (dynamic system prompt) failure.
    #[error("meta-generation failed: {0}")]
    MetaGeneration(String),

    /// Background maintenance task failure.
    #[error("maintenance task failed: {0}")]
    Maintenance(String),
}

impl From<ConfigError> for AppError {
    fn from(e: ConfigError) -> Self {
        AppError::Config(e.to_string())
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let (status, message) = match &self {
            AppError::Config(msg) => {
                tracing::error!("Configuration error: {msg}");
                (StatusCode::INTERNAL_SERVER_ERROR, msg.clone())
            }
            AppError::Database(e) => {
                tracing::error!("Database error: {e}");
                (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
            }
            AppError::Upstream(e) => {
                tracing::error!("Upstream error: {e}");
                (StatusCode::BAD_GATEWAY, e.to_string())
            }
            AppError::Embedding(msg) => {
                tracing::error!("Embedding error: {msg}");
                (StatusCode::INTERNAL_SERVER_ERROR, msg.clone())
            }
            AppError::MetaGeneration(msg) => {
                tracing::error!("Meta-generation error: {msg}");
                (StatusCode::INTERNAL_SERVER_ERROR, msg.clone())
            }
            AppError::Maintenance(msg) => {
                tracing::error!("Maintenance error: {msg}");
                (StatusCode::INTERNAL_SERVER_ERROR, msg.clone())
            }
        };

        let body = Json(json!({
            "error": message,
        }));

        (status, body).into_response()
    }
}
