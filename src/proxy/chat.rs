//! Handler for `POST /v1/chat/completions`.
//!
//! Phase 2 adds turn detection: finding the last `role: "user"` message,
//! incrementing the turn counter, and recording messages after the response.
//! Injection of dynamic system prompts will be added in Phase 3.

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, Method, Response, Uri};
use axum::Json;
use serde_json::Value;
use std::sync::Arc;

use crate::error::AppError;
use crate::memory::store;
use crate::AppState;

/// Extract the content string from the last `role: "user"` message.
/// Returns `None` if no such message exists (FR-2.2: not a turn).
fn find_user_input(messages: &[Value]) -> Option<String> {
    messages
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
        .and_then(|m| m.get("content").and_then(|c| c.as_str()))
        .map(|s| s.to_string())
}

/// Extract the assistant content string from a non-streaming response.
fn extract_assistant_content(response: &Value) -> Option<String> {
    response
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
}

/// Handle `POST /v1/chat/completions`.
///
/// If `messages` contains a `role: "user"` entry, this is a valid turn:
/// increment the counter, forward the request, record both messages.
/// Otherwise, passthrough without memory operations (FR-2.2).
pub async fn handle(
    State(state): State<Arc<AppState>>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Response<Body>, AppError> {
    let messages = body.get("messages").and_then(|m| m.as_array());

    // Determine if this is a valid turn.
    let user_input = messages.and_then(|m| find_user_input(m));

    // Check if this is a streaming request.
    let is_stream = body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let upstream_path = crate::upstream::build_url(&state.upstream_url, "chat/completions");
    let url = if let Some(query) = uri.query() {
        format!("{upstream_path}?{query}")
    } else {
        upstream_path
    };

    let cleaned = super::clean_headers(&headers, state.config.upstream.api_key.as_str())?;

    let body_bytes = serde_json::to_vec(&body)
        .map_err(|e| AppError::Upstream(Box::new(e)))?;

    let upstream_resp = state
        .http_client
        .request(method, &url)
        .headers(cleaned)
        .body(body_bytes)
        .send()
        .await
        .map_err(|e| AppError::Upstream(Box::new(e)))?;

    // Check if upstream response is SSE.
    let is_sse = upstream_resp
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.contains("text/event-stream"))
        .unwrap_or(false);

    // Check if upstream returned an error (4xx/5xx).
    let status = upstream_resp.status();
    let is_upstream_error = status.as_u16() >= 400;

    match (is_stream, is_sse, user_input) {
        // ---- SSE streaming with turn recording ----
        (true, true, Some(user_content)) if !is_upstream_error => {
            handle_sse_with_turn(upstream_resp, &state, &user_content).await
        }

        // ---- SSE streaming without turn (no user input / error) ----
        (_, true, _) => {
            let resp = super::stream::into_response(upstream_resp);
            Ok(resp)
        }

        // ---- Non-streaming response with turn recording ----
        (_, false, Some(user_content)) if !is_upstream_error => {
            handle_non_stream_with_turn(upstream_resp, &state, &user_content).await
        }

        // ---- Non-streaming response without turn ----
        (_, false, _) => {
            super::build_response(upstream_resp).await
        }
    }
}

/// Handle SSE streaming response, accumulating content and recording
/// the turn on completion.
async fn handle_sse_with_turn(
    upstream: reqwest::Response,
    state: &AppState,
    user_content: &str,
) -> Result<Response<Body>, AppError> {
    // Increment turn counter before streaming.
    let turn = store::increment_turn_counter(&state.db).await?;
    tracing::debug!(turn, "turn started (stream)");

    let (response, accum_rx) = super::stream::into_response_with_accumulator(upstream);

    // Clone what we need for the background task.
    let db = state.db.clone();
    let threshold = state.config.memory.maintenance_threshold;
    let user_content = user_content.to_string();

    // Spawn a task to wait for stream completion and record the turn.
    tokio::spawn(async move {
        let result = accum_rx.await;
        match result {
            Ok(Some(assistant_content)) => {
                // Stream completed with [DONE] — record both messages.
                if let Err(e) = store::insert_message(&db, "user", &user_content).await {
                    tracing::error!("failed to insert user message: {e}");
                    return;
                }
                if let Err(e) =
                    store::insert_message(&db, "assistant", &assistant_content).await
                {
                    tracing::error!("failed to insert assistant message: {e}");
                    return;
                }
                tracing::debug!(turn, "turn completed (stream)");

                // Check maintenance threshold.
                check_maintenance_threshold(&db, threshold).await;
            }
            Ok(None) => {
                // Client disconnected or stream error — discard (§7.4).
                tracing::debug!("SSE stream interrupted, discarding partial content");
            }
            Err(_) => {
                // Sender was dropped — stream was interrupted.
                tracing::debug!("SSE accumulation channel dropped");
            }
        }
    });

    Ok(response)
}

/// Handle non-streaming response, recording the turn if upstream succeeded.
async fn handle_non_stream_with_turn(
    upstream: reqwest::Response,
    state: &AppState,
    user_content: &str,
) -> Result<Response<Body>, AppError> {
    let status = upstream.status();
    let headers = upstream.headers().clone();
    let body_bytes = upstream
        .bytes()
        .await
        .map_err(|e| AppError::Upstream(Box::new(e)))?;

    // Parse response to extract assistant content.
    let response_value: Value = serde_json::from_slice(&body_bytes).unwrap_or(Value::Null);
    let assistant_content = extract_assistant_content(&response_value);

    // Increment turn counter.
    let turn = store::increment_turn_counter(&state.db).await?;
    tracing::debug!(turn, "turn started (non-stream)");

    // Record user message regardless of whether assistant content exists.
    if let Err(e) = store::insert_message(&state.db, "user", user_content).await {
        tracing::error!("failed to insert user message: {e}");
        // Abort turn recording on DB error — don't record partial data.
        let mut builder = Response::builder().status(status);
        for (name, value) in headers.iter() {
            if !super::is_hop_by_hop(name) {
                builder = builder.header(name, value);
            }
        }
        return match builder.body(Body::from(body_bytes)) {
            Ok(resp) => Ok(resp),
            Err(_) => {
                let mut resp = Response::new(Body::empty());
                *resp.status_mut() = axum::http::StatusCode::INTERNAL_SERVER_ERROR;
                Ok(resp)
            }
        };
    }

    if let Some(assistant) = &assistant_content {
        if let Err(e) = store::insert_message(&state.db, "assistant", assistant).await {
            tracing::error!("failed to insert assistant message: {e}");
            // User message already recorded; log but continue.
        }
        tracing::debug!(turn, "turn completed (non-stream)");
        check_maintenance_threshold(&state.db, state.config.memory.maintenance_threshold).await;
    } else {
        tracing::warn!(turn, "no assistant content in response, user message recorded without assistant");
    }

    // Build the response to send back to the client.
    let mut builder = Response::builder().status(status);
    for (name, value) in headers.iter() {
        if !super::is_hop_by_hop(name) {
            builder = builder.header(name, value);
        }
    }

    match builder.body(Body::from(body_bytes)) {
        Ok(resp) => Ok(resp),
        Err(_) => {
            let mut resp = Response::new(Body::empty());
            *resp.status_mut() = axum::http::StatusCode::INTERNAL_SERVER_ERROR;
            Ok(resp)
        }
    }
}

/// Check if the maintenance threshold has been reached and log it.
/// Actual maintenance execution will be added in Phase 4.
async fn check_maintenance_threshold(db: &sqlx::SqlitePool, threshold: u32) {
    match store::count_unconsolidated(db).await {
        Ok(count) => {
            if count >= threshold as i64 {
                tracing::info!(count, threshold, "maintenance threshold reached (not yet implemented)");
            }
        }
        Err(e) => {
            tracing::error!("failed to count unconsolidated messages: {e}");
        }
    }
}