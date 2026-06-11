//! Message consolidation: extracting memories from unconsolidated messages.
//!
//! See REQUIREMENTS.md §7.6 and FR-4.4.

use sqlx::SqlitePool;
use std::time::Instant;

use crate::config::Config;
use crate::error::AppError;
use crate::llm;
use crate::memory::store;

/// Consolidate unconsolidated messages into memories.
///
/// 1. Load unconsolidated messages
/// 2. Format and send to LLM for summarization
/// 3. Parse JSON array response (with fallback)
/// 4. Generate embeddings and insert memories
/// 5. Mark messages as consolidated
pub async fn consolidate(
    pool: &SqlitePool,
    http_client: &reqwest::Client,
    chat_base_url: &str,
    embedding_base_url: &str,
    config: &Config,
) -> Result<(), AppError> {
    let start = Instant::now();

    // 1. Load unconsolidated messages.
    let messages = store::load_unconsolidated_messages(pool).await?;
    if messages.is_empty() {
        tracing::debug!("no unconsolidated messages to process");
        return Ok(());
    }

    let current_turn = store::get_turn_counter(pool).await?;
    let msg_ids: Vec<i64> = messages.iter().map(|m| m.id).collect();

    // 2. Format as role: content pairs.
    let pairs: Vec<(String, String)> = messages
        .iter()
        .map(|m| (m.role.clone(), m.content.clone()))
        .collect();
    let user_prompt = llm::prompts::build_consolidation_user_prompt(&pairs);

    // Determine model for consolidation.
    let model = if !config.meta.model.is_empty() {
        config.meta.model.clone()
    } else {
        tracing::warn!("no model configured for consolidation, skipping");
        return Ok(());
    };

    // 3. Call LLM for summarization.
    let response_text = llm::client::generate_meta(
        http_client,
        chat_base_url,
        &model,
        config.meta.temperature,
        config.meta.max_tokens,
        &config.upstream.api_key,
        config.meta.disable_thinking,
        llm::prompts::CONSOLIDATION_SYSTEM_PROMPT,
        &user_prompt,
    )
    .await
    .map_err(|e| AppError::Maintenance(format!("consolidation LLM call failed: {e}")))?;

    // 4. Parse JSON array with fallback, dropping any empty/whitespace summaries
    //    (a reasoning model that exhausts its token budget yields empty content,
    //    which must never be stored as a memory).
    let summaries: Vec<String> = parse_summaries(&response_text)
        .into_iter()
        .filter(|s| !s.trim().is_empty())
        .collect();

    if summaries.is_empty() {
        tracing::warn!("no non-empty summaries generated from consolidation, skipping");
        return Ok(());
    }

    // 5. Load all existing memories for merge detection.
    let existing_memories = store::load_all_memories(pool).await?;
    let existing_embeddings: Vec<(i64, Vec<f32>)> = existing_memories
        .iter()
        .map(|m| (m.id, llm::client::decode_embedding(&m.embedding)))
        .collect();

    // 6. Generate embeddings and insert or merge memories in a transaction.
    let mut tx = pool.begin().await.map_err(AppError::Database)?;
    let mut inserted_count = 0usize;
    let mut merged_count = 0usize;

    // Mutable list tracking embeddings available for merge detection.
    // Newly inserted memories are added so that summaries within the same
    // batch that discuss the same topic are merged rather than duplicated.
    let mut live_embeddings = existing_embeddings;

    for summary in &summaries {
        let embedding_result = llm::client::generate_embedding(
            http_client,
            embedding_base_url,
            &config.embedding.model,
            &config.embedding.api_key,
            summary,
        )
        .await;

        let embedding_vec = match embedding_result {
            Ok(vec) => vec,
            Err(e) => {
                tracing::warn!("failed to generate embedding for summary, skipping: {e}");
                continue;
            }
        };

        let embedding_bytes = llm::client::encode_embedding(&embedding_vec);

        if let Some((id, sim)) = crate::memory::search::find_merge_candidate(
            &embedding_vec,
            &live_embeddings,
            config.memory.merge_threshold,
        ) {
            store::reactivate_memory(
                &mut *tx,
                id,
                summary,
                config.memory.initial_importance,
                &embedding_bytes,
                current_turn,
            )
            .await?;
            tracing::info!("merged memory {id}: similarity {sim:.3}");
            merged_count += 1;
        } else {
            let id = store::insert_memory(
                &mut *tx,
                summary,
                config.memory.initial_importance,
                &embedding_bytes,
                current_turn,
            )
            .await?;
            live_embeddings.push((id, embedding_vec));
            inserted_count += 1;
        }
    }

    // 7. Mark messages as consolidated only if at least one memory was processed.
    let processed_count = inserted_count + merged_count;
    if processed_count > 0 && !msg_ids.is_empty() {
        store::mark_messages_consolidated(&mut *tx, &msg_ids).await?;
    } else if processed_count == 0 {
        tracing::warn!("no memories were successfully inserted or merged, skipping message consolidation");
    }

    tx.commit().await.map_err(AppError::Database)?;

    tracing::info!(elapsed = ?start.elapsed(), inserted = inserted_count, merged = merged_count, "consolidated messages into memories");
    Ok(())
}

/// Parse the LLM response as a JSON array of summary strings.
///
/// Strips markdown code fences if present. If parsing fails,
/// treats the entire response as a single summary.
fn parse_summaries(response: &str) -> Vec<String> {
    let trimmed = response.trim();

    // Strip SSE-style `data: ` / `data:` prefixes (some upstream endpoints
    // return SSE framing even in non-streaming mode).
    // Only assume SSE format if the first non-empty line starts with `data:`.
    let stripped: String = if trimmed
        .lines()
        .find(|l| !l.trim().is_empty())
        .is_some_and(|line| line.starts_with("data:"))
    {
        trimmed
            .lines()
            .filter_map(|line| {
                let stripped = if let Some(rest) = line.strip_prefix("data: ") {
                    rest
                } else if let Some(rest) = line.strip_prefix("data:") {
                    rest
                } else {
                    line
                };
                // Skip SSE termination marker lines.
                if stripped == "[DONE]" {
                    None
                } else {
                    Some(stripped)
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        trimmed.to_string()
    };

    // Strip markdown code fences.
    let content = if stripped.starts_with("```json") {
        stripped
            .strip_prefix("```json")
            .unwrap_or(&stripped)
            .trim()
    } else if stripped.starts_with("```") {
        stripped
            .strip_prefix("```")
            .unwrap_or(&stripped)
            .trim()
    } else {
        &stripped
    };
    let content = if content.ends_with("```") {
        content
            .strip_suffix("```")
            .unwrap_or(content)
            .trim()
    } else {
        content
    };

    // Try to parse as JSON array.
    match serde_json::from_str::<Vec<String>>(content) {
        Ok(arr) if !arr.is_empty() => arr,
        _ => {
            tracing::warn!(
                "failed to parse consolidation response as JSON array, treating as single summary"
            );
            vec![content.to_string()]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_summaries_json_array() {
        let response = r#"["likes coffee", "works at office", "has a dog"]"#;
        let summaries = parse_summaries(response);
        assert_eq!(summaries.len(), 3);
        assert_eq!(summaries[0], "likes coffee");
    }

    #[test]
    fn test_parse_summaries_with_code_fence() {
        let response = "```json\n[\"item1\", \"item2\"]\n```";
        let summaries = parse_summaries(response);
        assert_eq!(summaries.len(), 2);
    }

    #[test]
    fn test_parse_summaries_with_code_fence_no_json() {
        let response = "```\n[\"a\", \"b\"]\n```";
        let summaries = parse_summaries(response);
        assert_eq!(summaries.len(), 2);
    }

    #[test]
    fn test_parse_summaries_fallback() {
        let response = "This is just a plain text summary.";
        let summaries = parse_summaries(response);
        assert_eq!(summaries.len(), 1);
        assert_eq!(summaries[0], "This is just a plain text summary.");
    }

    #[test]
    fn test_parse_summaries_sse_data_with_space() {
        let response = "data: [\"likes coffee\", \"has a cat\"]";
        let summaries = parse_summaries(response);
        assert_eq!(summaries.len(), 2);
        assert_eq!(summaries[0], "likes coffee");
        assert_eq!(summaries[1], "has a cat");
    }

    #[test]
    fn test_parse_summaries_sse_data_without_space() {
        let response = "data:[\"likes coffee\",\"has a cat\"]";
        let summaries = parse_summaries(response);
        assert_eq!(summaries.len(), 2);
    }

    #[test]
    fn test_parse_summaries_sse_data_mixed() {
        // Every line has data: prefix, strips them all
        let response = "data: [\"a\", \"b\"]";
        let summaries = parse_summaries(response);
        assert_eq!(summaries.len(), 2);
    }
}
