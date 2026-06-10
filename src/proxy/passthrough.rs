//! Transparent catch-all proxy for every `/v1/*` path except
//! `/v1/chat/completions`.

use axum::body::Body;
use axum::extract::State;
use axum::http::{Method, Response, Uri};
use std::sync::Arc;

use crate::error::AppError;
use crate::AppState;

/// Catch-all handler for `/v1/*` (except the more specific chat route).
///
/// Forwards method, path suffix, query string, body and headers to the
/// upstream. Upstream connection errors become `502`; upstream HTTP error
/// statuses are forwarded transparently.
pub async fn handle(
    State(state): State<Arc<AppState>>,
    method: Method,
    uri: Uri,
    headers: axum::http::HeaderMap,
    body: axum::body::Bytes,
) -> Result<Response<Body>, AppError> {
    let suffix = uri.path().strip_prefix("/v1/").unwrap_or(uri.path());
    let upstream_path = crate::upstream::build_url(&state.upstream_url, suffix);

    let url = if let Some(query) = uri.query() {
        format!("{upstream_path}?{query}")
    } else {
        upstream_path
    };

    tracing::debug!(method = %method, path = %uri.path(), target = %url, "forwarding passthrough request");

    let cleaned = super::clean_headers(&headers, state.config.upstream.api_key.as_str())?;

    let upstream_resp = state
        .http_client
        .request(method, &url)
        .headers(cleaned)
        .body(body)
        .send()
        .await
        .map_err(|e| AppError::Upstream(Box::new(e)))?;

    super::build_response(upstream_resp).await
}