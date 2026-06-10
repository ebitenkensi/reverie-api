//! User profile update logic.
//!
//! See REQUIREMENTS.md §7.8 and FR-4.5.

use sqlx::SqlitePool;
use std::time::Instant;

use crate::config::Config;
use crate::error::AppError;
use crate::llm;
use crate::memory::store;

/// Update the user profile by integrating new memories.
///
/// 1. Load latest profile and memories since update_cursor
/// 2. If no new memories, skip
/// 3. Generate new profile via LLM
/// 4. Truncate if exceeds max_chars
/// 5. Insert new profile version with updated cursor
pub async fn update_profile(
    pool: &SqlitePool,
    http_client: &reqwest::Client,
    chat_base_url: &str,
    config: &Config,
) -> Result<(), AppError> {
    let start = Instant::now();

    // 1. Load current profile.
    let current_profile = store::get_latest_profile(pool).await?;
    let current_body = current_profile
        .as_ref()
        .map(|p| p.body.as_str())
        .unwrap_or("");
    let cursor = current_profile
        .as_ref()
        .map(|p| p.update_cursor)
        .unwrap_or(0);

    // 2. Load new memories since cursor.
    let diff_memories = store::load_memories_since_cursor(pool, cursor).await?;
    if diff_memories.is_empty() {
        tracing::debug!("no new memories for profile update, skipping");
        return Ok(());
    }

    let diff_summaries: Vec<String> =
        diff_memories.iter().map(|m| m.summary.clone()).collect();
    let max_cursor = diff_memories
        .iter()
        .map(|m| m.created_turn)
        .max()
        .unwrap_or(cursor);

    // 3. Determine model.
    let model = if !config.meta.model.is_empty() {
        config.meta.model.clone()
    } else {
        tracing::warn!("no model configured for profile update, skipping");
        return Ok(());
    };

    // 4. Build prompt and call LLM.
    let user_prompt = llm::prompts::build_profile_user_prompt(
        current_body,
        &diff_summaries,
        config.memory.profile_max_chars,
    );

    let response = llm::client::generate_meta(
        http_client,
        chat_base_url,
        &model,
        config.meta.temperature,
        config.meta.max_tokens,
        &config.upstream.api_key,
        config.meta.disable_thinking,
        llm::prompts::PROFILE_SYSTEM_PROMPT,
        &user_prompt,
    )
    .await
    .map_err(|e| AppError::Maintenance(format!("profile update LLM call failed: {e}")))?;

    // 5. Guard against an empty response. A reasoning model that spends its
    //    whole budget on reasoning_content returns empty content; storing it
    //    would overwrite (and destroy) the accumulated profile. Keep the
    //    existing version untouched and retry on the next cycle.
    if response.trim().is_empty() {
        tracing::warn!("profile update produced empty content, keeping existing profile");
        return Ok(());
    }

    // 6. Truncate if necessary.
    let new_body = if response.len() > config.memory.profile_max_chars as usize {
        tracing::warn!(
            len = response.len(),
            max = config.memory.profile_max_chars,
            "profile exceeds max chars, truncating"
        );
        // Try to truncate at a character boundary.
        response
            .chars()
            .take(config.memory.profile_max_chars as usize)
            .collect::<String>()
    } else {
        response
    };

    // 7. Insert new profile version within a transaction.
    let mut tx = pool.begin().await.map_err(AppError::Database)?;
    store::insert_profile(&mut *tx, &new_body, max_cursor).await?;
    tx.commit().await.map_err(AppError::Database)?;

    tracing::info!(elapsed = ?start.elapsed(), "user profile updated to new version");
    Ok(())
}
