//! SSE stream relay — bridges a `reqwest` streaming response into an
//! `axum` response without buffering the body.

use axum::body::Body;
use axum::http::{Response, StatusCode};

/// Convert a `reqwest::Response` whose `Content-Type` is
/// `text/event-stream` into an `axum::Response` that streams the
/// upstream bytes directly to the client.
///
/// Hop-by-hop headers are stripped and the upstream status code is
/// preserved. If the upstream stream breaks, the client connection
/// is closed gracefully; the proxy process remains up.
pub fn into_response(upstream: reqwest::Response) -> Response<Body> {
    let status = upstream.status();
    let headers = upstream.headers().clone();
    let stream = upstream.bytes_stream();

    let mut builder = Response::builder().status(status);

    for (name, value) in headers.iter() {
        if !super::is_hop_by_hop(name) {
            builder = builder.header(name, value);
        }
    }

    match builder.body(Body::from_stream(stream)) {
        Ok(resp) => resp,
        Err(_) => {
            let mut resp = Response::new(Body::empty());
            *resp.status_mut() = StatusCode::INTERNAL_SERVER_ERROR;
            resp
        }
    }
}