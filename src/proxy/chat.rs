//! Handler for `POST /v1/chat/completions`.
//!
//! Phase 3 adds the full injection pipeline: embedding generation → similarity
//! search → importance amplification → user profile retrieval → meta
//! generation → inject() → forward modified request.

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, Method, Response, Uri};
use axum::Json;
use serde_json::Value;
use std::sync::Arc;
use std::time::Instant;

use crate::error::AppError;
use crate::inject;
use crate::llm;
use crate::maintenance;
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
///
/// Prefers `content` when it is non-empty and non-whitespace.
/// Falls back to `reasoning_content` for models (e.g. Gemma) that emit
/// their response under the `reasoning_content` key when `content` is
/// empty or absent.
fn extract_assistant_content(response: &Value) -> Option<String> {
    let message = response
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"));

    // Try content first; if empty/whitespace, fall back to reasoning_content.
    let content = message
        .and_then(|m| m.get("content"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty());

    let text = content.or_else(|| {
        message
            .and_then(|m| m.get("reasoning_content"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
    });

    text.map(|s| s.to_string())
}

/// Attempt the full injection pipeline.
///
/// Returns `Ok(Some(meta_prompt))` if injection should be applied,
/// `Ok(None)` if there are no memories to inject or the LLM synthesis
/// judged none of them relevant to the current turn,
/// `Err` if any step failed (caller should fall back to passthrough).
async fn try_injection(
    state: &AppState,
    user_input: &str,
    request_model: Option<&str>,
) -> Result<Option<String>, AppError> {
    // 1. Generate embedding.
    let query_embedding = llm::client::generate_embedding(
        &state.http_client,
        &state.embedding_url,
        &state.config.embedding.model,
        &state.config.embedding.api_key,
        user_input,
    )
    .await?;

    // 2. Search memories by similarity using pgvector.
    let query_pgvec = pgvector::Vector::from(query_embedding);
    let hits = store::search_memories(
        &state.db,
        &query_pgvec,
        state.config.memory.similarity_threshold,
        state.config.memory.top_k as usize,
    )
    .await?;

    // 3. If no memories, skip injection entirely (FR-2.4).
    if hits.is_empty() {
        tracing::debug!("no memories found, skipping injection");
        return Ok(None);
    }

    for hit in &hits {
        tracing::debug!(memory_id = hit.id, similarity = hit.similarity, "injection candidate");
    }

    // 4. Amplify importance for each hit, skipping degraded memories
    //    (resolution == 1). Degraded memories have vague text that matches
    //    broadly; amplifying them would create a zombie positive-feedback
    //    loop (vague → broad match → amplify → life extension → repeat).
    for hit in &hits {
        if hit.resolution == 1 {
            tracing::debug!(memory_id = hit.id, "skipping amplification for degraded memory");
            continue;
        }
        if let Err(e) =
            store::amplify_importance(&state.db, hit.id, state.config.memory.amplification).await
        {
            tracing::warn!("failed to amplify importance for memory {}: {e}", hit.id);
        }
    }

    // 5. Build memory summaries (sorted by similarity desc, from hits).
    let memory_summaries: Vec<String> = hits.iter().map(|h| h.summary.clone()).collect();

    // 6. Load user profile.
    let profile = store::get_latest_profile(&state.db).await?;

    // 7. Generate meta prompt via LLM or template.
    let meta_prompt = if state.config.meta.synthesis == "template" {
        // Template mode: no LLM call, construct directly from structured data.
        Some(llm::prompts::build_template_meta_prompt(
            profile.as_ref().map(|p| p.body.as_str()),
            &memory_summaries,
            user_input,
        ))
    } else {
        // LLM mode (default): synthesize via chat completion.
        let meta_model = if !state.config.meta.model.is_empty() {
            state.config.meta.model.clone()
        } else if let Some(model) = request_model {
            model.to_string()
        } else {
            return Err(AppError::MetaGeneration(
                "no model configured or provided for meta-generation".into(),
            ));
        };

        let system_prompt = llm::prompts::META_SYSTEM_PROMPT;
        let user_prompt = llm::prompts::build_meta_user_prompt(
            profile.as_ref().map(|p| p.body.as_str()),
            &memory_summaries,
            user_input,
        );

        let raw = llm::client::generate_meta(
            &state.http_client,
            &state.upstream_url,
            &meta_model,
            state.config.meta.temperature,
            state.config.meta.max_tokens,
            &state.config.upstream.api_key,
            state.config.meta.disable_thinking,
            system_prompt,
            &user_prompt,
        )
        .await?;
        let normalized = llm::prompts::normalize_meta_output(&raw);
        if normalized.is_none() {
            tracing::debug!("meta synthesis judged memories irrelevant, skipping injection");
        }
        normalized
    };

    Ok(meta_prompt)
}

/// Handle `POST /v1/chat/completions`.
///
/// If `messages` contains a `role: "user"` entry, this is a valid turn:
/// run the injection pipeline, forward the (possibly modified) request,
/// and record messages after the response.
/// Otherwise, passthrough without memory operations (FR-2.2).
pub async fn handle(
    State(state): State<Arc<AppState>>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Response<Body>, AppError> {
    let start = Instant::now();
    let messages = body.get("messages").and_then(|m| m.as_array());
    let user_input = messages.and_then(|m| find_user_input(m));
    let request_model = body.get("model").and_then(|v| v.as_str());
    let is_stream = body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    // Try injection pipeline if this is a valid turn.
    let modified_body = if let Some(user_content) = &user_input {
        let injection_start = Instant::now();
        let injection_result = try_injection(&state, user_content, request_model).await;
        tracing::info!(
            elapsed = ?injection_start.elapsed(),
            injected = matches!(injection_result, Ok(Some(_))),
            "injection pipeline finished"
        );
        match injection_result {
            Ok(Some(prompt)) => {
                let original_messages = body
                    .get("messages")
                    .and_then(|m| m.as_array())
                    .cloned()
                    .unwrap_or_default();
                let injected = inject::inject(original_messages, &prompt);
                let mut new_body = body.clone();
                new_body["messages"] = Value::Array(injected);
                new_body
            }
            Ok(None) => {
                // No memories found — no injection, but still a valid turn.
                body.clone()
            }
            Err(e) => {
                // Injection failed — log and fall back to original body (FR-2.7).
                if matches!(e, AppError::Database(_)) {
                    tracing::error!("injection pipeline failed due to DB error, skipping: {e}");
                } else {
                    tracing::warn!("injection pipeline failed, skipping: {e}");
                }
                body.clone()
            }
        }
    } else {
        body
    };

    let upstream_path = crate::upstream::build_url(&state.upstream_url, "chat/completions");
    let url = if let Some(query) = uri.query() {
        format!("{upstream_path}?{query}")
    } else {
        upstream_path
    };

    let cleaned = super::clean_headers(&headers, state.config.upstream.api_key.as_str())?;

    let body_bytes = serde_json::to_vec(&modified_body)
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

    let result = match (is_stream, is_sse, user_input) {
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
    };

    tracing::info!(elapsed = ?start.elapsed(), "turn processing completed");
    result
}

/// Handle SSE streaming response, accumulating content and recording
/// the turn on completion.
async fn handle_sse_with_turn(
    upstream: reqwest::Response,
    state: &Arc<AppState>,
    user_content: &str,
) -> Result<Response<Body>, AppError> {
    let start = Instant::now();
    let (response, accum_rx) = super::stream::into_response_with_accumulator(upstream);

    // Clone what we need for the background task.
    let db = state.db.clone();
    let state_for_task = Arc::clone(state);
    let user_content = user_content.to_string();

    // Spawn a task to wait for stream completion and record the turn.
    tokio::spawn(async move {
        let result = accum_rx.await;
        match result {
            Ok(Some(assistant_content)) => {
                // Stream completed with [DONE] — increment turn and record messages.
                let turn = match store::increment_turn_counter(&db).await {
                    Ok(t) => t,
                    Err(e) => {
                        tracing::error!("failed to increment turn counter, skipping message recording: {e}");
                        return;
                    }
                };
                tracing::info!(turn, elapsed = ?start.elapsed(), "turn started (stream)");

                if let Err(e) = store::insert_message(&db, "user", &user_content).await {
                    tracing::error!("failed to insert user message: {e}");
                    return;
                }
                if assistant_content.trim().is_empty() {
                    tracing::warn!(turn, "empty assistant content in stream response, user message recorded without assistant");
                } else {
                    if let Err(e) = store::insert_message(&db, "assistant", &assistant_content).await
                    {
                        tracing::error!("failed to insert assistant message: {e}");
                        return;
                    }
                    tracing::info!(turn, elapsed = ?start.elapsed(), "turn completed (stream)");

                    // Check maintenance threshold.
                    check_maintenance_threshold(&state_for_task).await;
                }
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
    state: &Arc<AppState>,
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

    // Helper to build the upstream response.
    let build_response = || {
        let mut builder = Response::builder().status(status);
        for (name, value) in headers.iter() {
            if !super::is_hop_by_hop(name) {
                builder = builder.header(name, value);
            }
        }
        match builder.body(Body::from(body_bytes.clone())) {
            Ok(resp) => Ok(resp),
            Err(_) => {
                let mut resp = Response::new(Body::empty());
                *resp.status_mut() = axum::http::StatusCode::INTERNAL_SERVER_ERROR;
                Ok(resp)
            }
        }
    };

    // Increment turn counter.
    let turn = match store::increment_turn_counter(&state.db).await {
        Ok(t) => t,
        Err(e) => {
            tracing::error!("failed to increment turn counter, skipping message recording: {e}");
            return build_response();
        }
    };
    tracing::info!(turn, "turn started (non-stream)");

    // Record user message regardless of whether assistant content exists.
    if let Err(e) = store::insert_message(&state.db, "user", user_content).await {
        tracing::error!("failed to insert user message: {e}");
        // Abort turn recording on DB error — don't record partial data.
        return build_response();
    }

    if let Some(assistant) = &assistant_content {
        if let Err(e) = store::insert_message(&state.db, "assistant", assistant).await {
            tracing::error!("failed to insert assistant message: {e}");
            // User message already recorded; log but continue.
        }
        tracing::info!(turn, "turn completed (non-stream)");
        check_maintenance_threshold(state).await;
    } else {
        tracing::warn!(turn, "no assistant content in response, user message recorded without assistant");
    }

    build_response()
}

/// Check if the maintenance threshold has been reached and spawn maintenance
/// if the threshold is exceeded.
async fn check_maintenance_threshold(state: &Arc<AppState>) {
    match store::count_unconsolidated(&state.db).await {
        Ok(count) => {
            if count >= state.config.memory.maintenance_threshold as i64 {
                maintenance::try_start_maintenance(Arc::clone(state));
            }
        }
        Err(e) => {
            tracing::error!("failed to count unconsolidated messages: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn extract_assistant_content_normal() {
        let response = json!({
            "choices": [
                {
                    "message": {
                        "content": "Hello, how can I help you?"
                    }
                }
            ]
        });
        assert_eq!(
            extract_assistant_content(&response),
            Some("Hello, how can I help you?".to_string())
        );
    }

    #[test]
    fn extract_assistant_content_empty_string() {
        let response = json!({
            "choices": [
                {
                    "message": {
                        "content": ""
                    }
                }
            ]
        });
        assert_eq!(extract_assistant_content(&response), None);
    }

    #[test]
    fn extract_assistant_content_whitespace_only() {
        let response = json!({
            "choices": [
                {
                    "message": {
                        "content": "   \n  \t  "
                    }
                }
            ]
        });
        assert_eq!(extract_assistant_content(&response), None);
    }

    #[test]
    fn extract_assistant_content_missing_field() {
        let response = json!({
            "choices": [
                {
                    "message": {}
                }
            ]
        });
        assert_eq!(extract_assistant_content(&response), None);
    }

    #[test]
    fn extract_assistant_content_missing_choices() {
        let response = json!({});
        assert_eq!(extract_assistant_content(&response), None);
    }

    #[test]
    fn extract_assistant_content_reasoning_fallback() {
        // content is empty, reasoning_content has the actual response
        let response = json!({
            "choices": [
                {
                    "message": {
                        "content": "",
                        "reasoning_content": "Let me think about this..."
                    }
                }
            ]
        });
        assert_eq!(
            extract_assistant_content(&response),
            Some("Let me think about this...".to_string())
        );
    }

    #[test]
    fn extract_assistant_content_content_preferred_over_reasoning() {
        // Both present, content takes priority
        let response = json!({
            "choices": [
                {
                    "message": {
                        "content": "The answer is 42.",
                        "reasoning_content": "Let me think..."
                    }
                }
            ]
        });
        assert_eq!(
            extract_assistant_content(&response),
            Some("The answer is 42.".to_string())
        );
    }

    #[test]
    fn extract_assistant_content_reasoning_only_no_content_field() {
        // No content field at all, only reasoning_content
        let response = json!({
            "choices": [
                {
                    "message": {
                        "reasoning_content": "Hmm, interesting question..."
                    }
                }
            ]
        });
        assert_eq!(
            extract_assistant_content(&response),
            Some("Hmm, interesting question...".to_string())
        );
    }

    #[test]
    fn extract_assistant_content_reasoning_whitespace_fallback() {
        // content is whitespace-only, reasoning_content should be used
        let response = json!({
            "choices": [
                {
                    "message": {
                        "content": "   \n  \t  ",
                        "reasoning_content": "whitespace fallback"
                    }
                }
            ]
        });
        assert_eq!(
            extract_assistant_content(&response),
            Some("whitespace fallback".to_string())
        );
    }

    #[test]
    fn extract_assistant_content_neither_content_nor_reasoning() {
        // Both fields present but empty
        let response = json!({
            "choices": [
                {
                    "message": {
                        "content": "",
                        "reasoning_content": ""
                    }
                }
            ]
        });
        assert_eq!(extract_assistant_content(&response), None);
    }
}
