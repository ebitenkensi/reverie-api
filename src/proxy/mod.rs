pub mod chat;
pub mod passthrough;
pub mod stream;

use axum::body::Body;
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Response, StatusCode};

use crate::error::AppError;

/// Returns `true` for headers that must not be forwarded because they
/// are hop-by-hop or managed by the transport layer.
///
/// `HeaderName::as_str()` is already lowercase, so a direct comparison
/// avoids an allocation on every call.
pub fn is_hop_by_hop(name: &HeaderName) -> bool {
    matches!(
        name.as_str(),
        "connection"
            | "transfer-encoding"
            | "keep-alive"
            | "upgrade"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailers"
            | "content-length"
    )
}

/// Remove hop-by-hop headers and optionally inject the upstream API key
/// as an `Authorization: Bearer …` header.
///
/// When `api_key` is non-empty, the `Authorization` header is always
/// set (overwriting any client-provided value). When empty, any
/// client-provided `Authorization` header passes through unchanged.
///
/// Returns `AppError::Config` if `api_key` contains characters that are
/// invalid in an HTTP header value.
pub fn clean_headers(headers: &HeaderMap, api_key: &str) -> Result<HeaderMap, AppError> {
    let mut cleaned = HeaderMap::new();

    for (name, value) in headers.iter() {
        if !is_hop_by_hop(name) {
            cleaned.insert(name, value.clone());
        }
    }

    if !api_key.is_empty() {
        let auth = format!("Bearer {api_key}");
        let value = HeaderValue::from_str(&auth)
            .map_err(|e| AppError::Config(format!("invalid upstream api_key: {e}")))?;
        cleaned.insert(header::AUTHORIZATION, value);
    }

    Ok(cleaned)
}

/// Assemble an `axum::Response` from an upstream status, header set and
/// body, dropping hop-by-hop headers along the way.
///
/// If the builder rejects the parts (e.g. an invalid header), fall back to
/// an empty `500` response rather than panicking.
pub fn response_from_parts(
    status: StatusCode,
    upstream_headers: &HeaderMap,
    body: Body,
) -> Response<Body> {
    let mut builder = Response::builder().status(status);

    for (name, value) in upstream_headers.iter() {
        if !is_hop_by_hop(name) {
            builder = builder.header(name, value);
        }
    }

    builder.body(body).unwrap_or_else(|_| {
        let mut resp = Response::new(Body::empty());
        *resp.status_mut() = StatusCode::INTERNAL_SERVER_ERROR;
        resp
    })
}

/// Transform an upstream `reqwest::Response` into an `axum::Response`.
///
/// SSE responses (`Content-Type: text/event-stream`) are streamed;
/// everything else is buffered and forwarded with the same status code
/// and (sanitised) headers.
pub async fn build_response(upstream: reqwest::Response) -> Result<Response<Body>, AppError> {
    let is_sse = upstream
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.contains("text/event-stream"))
        .unwrap_or(false);

    if is_sse {
        return Ok(stream::into_response(upstream));
    }

    let status = upstream.status();
    let headers = upstream.headers().clone();
    let body = upstream
        .bytes()
        .await
        .map_err(|e| AppError::Upstream(Box::new(e)))?;

    Ok(response_from_parts(status, &headers, Body::from(body)))
}