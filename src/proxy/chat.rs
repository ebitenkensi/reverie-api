//! Handler for `POST /v1/chat/completions`.
//!
//! In Phase 1 (M1) this is functionally identical to the passthrough
//! proxy, but lives in its own module so that later phases can hook
//! injection logic here without touching the catch-all path.

use axum::body::Body;
use axum::extract::State;
use axum::http::Uri;
use axum::http::{HeaderMap, Method, Response};
use axum::Json;
use serde_json::Value;
use std::sync::Arc;

use crate::error::AppError;
use crate::AppState;

/// Handle `POST /v1/chat/completions`.
///
/// Phase 1 simply forwards the JSON body transparently. The body is
/// parsed as `serde_json::Value` so that future phases can manipulate
/// `messages` while preserving unknown fields.
pub async fn handle(
    State(state): State<Arc<AppState>>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Response<Body>, AppError> {
    // Phase 1: forward transparently. Future phases will inspect
    // `messages` for `role: "user"` here.
    tracing::debug!("forwarding chat completion request");

    let upstream_url = crate::upstream::build_url(&state.upstream_url, "chat/completions");

    let url = if let Some(query) = uri.query() {
        format!("{upstream_url}?{query}")
    } else {
        upstream_url
    };

    let body_bytes = serde_json::to_vec(&body)
        .map_err(|e| AppError::Upstream(Box::new(e)))?;

    let cleaned = super::clean_headers(&headers, state.config.upstream.api_key.as_str())?;

    let upstream_resp = state
        .http_client
        .request(method, &url)
        .headers(cleaned)
        .body(body_bytes)
        .send()
        .await
        .map_err(|e| AppError::Upstream(Box::new(e)))?;

    super::build_response(upstream_resp).await
}