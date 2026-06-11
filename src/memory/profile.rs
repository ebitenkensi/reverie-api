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

    // 7. Validate the update — guard against corrupted LLM output.
    if let Err(reason) = validate_profile_update(current_body, &new_body) {
        tracing::warn!("profile update rejected: {reason}, keeping existing profile");
        return Ok(());
    }

    // 8. Insert new profile version within a transaction.
    let mut tx = pool.begin().await.map_err(AppError::Database)?;
    store::insert_profile(&mut *tx, &new_body, max_cursor).await?;
    tx.commit().await.map_err(AppError::Database)?;

    tracing::info!(elapsed = ?start.elapsed(), "user profile updated to new version");
    Ok(())
}

/// Validate a profile update before committing it.
///
/// Checks:
/// 1. New body must not be empty (callers already handle this, but double-check).
/// 2. No Unicode replacement character (U+FFFD).
/// 3. No C0 control characters except common whitespace (\\t, \\n, \\r).
/// 4. No C1 control characters (0x80–0x9F).
/// 5. If old body is non-empty and longer than 50 chars, new body must be at
///    least 20% of old body length (catches extreme shrinkage from corruption).
///
/// Returns `Ok(())` if the update is safe, or `Err(reason)` if it should be rejected.
fn validate_profile_update(old_body: &str, new_body: &str) -> Result<(), &'static str> {
    // 1. Must not be empty.
    if new_body.is_empty() {
        return Err("new body is empty");
    }

    // 2. Must not contain the Unicode replacement character.
    if new_body.contains('\u{FFFD}') {
        return Err("new body contains Unicode replacement character");
    }

    // 3. No C0 control characters except tab, newline, carriage return.
    for ch in new_body.chars() {
        let code = ch as u32;
        if code < 0x20 && !matches!(ch, '\t' | '\n' | '\r') {
            return Err("new body contains disallowed C0 control character");
        }
    }

    // 4. No C1 control characters (0x80–0x9F).
    for ch in new_body.chars() {
        let code = ch as u32;
        if (0x80..=0x9F).contains(&code) {
            return Err("new body contains C1 control character");
        }
    }

    // 5. Extreme shrinkage guard (only when old body is long enough).
    if old_body.len() > 50 && new_body.len() * 5 < old_body.len() {
        return Err("new body is too short relative to old body (extreme shrinkage)");
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_empty_new_body() {
        assert_eq!(
            validate_profile_update("old body is here", ""),
            Err("new body is empty")
        );
    }

    #[test]
    fn test_validate_replacement_char() {
        let bad = "some text \u{FFFD} more text";
        assert_eq!(
            validate_profile_update("old body is here", bad),
            Err("new body contains Unicode replacement character")
        );
    }

    #[test]
    fn test_validate_control_chars() {
        // 0x01 is a disallowed C0 control character.
        let bad = "bad\x01text";
        assert_eq!(
            validate_profile_update("old body is here", bad),
            Err("new body contains disallowed C0 control character")
        );

        // Tab, newline, carriage return are allowed.
        assert!(validate_profile_update("old body is here", "hello\tworld\nline2\r\n").is_ok());
    }

    #[test]
    fn test_validate_c1_control_chars() {
        // 0x80 is a C1 control character.
        let bad = "bad\u{80}text";
        assert_eq!(
            validate_profile_update("old body is here", bad),
            Err("new body contains C1 control character")
        );
    }

    #[test]
    fn test_validate_extreme_shrinkage() {
        let old = "A".repeat(200);
        let new = "B".repeat(10);
        assert_eq!(
            validate_profile_update(&old, &new),
            Err("new body is too short relative to old body (extreme shrinkage)")
        );
    }

    #[test]
    fn test_validate_marginal_shrinkage() {
        let old = "A".repeat(200);
        let new = "B".repeat(50); // 25% ≥ 20% → accepted
        assert!(validate_profile_update(&old, &new).is_ok());
    }

    #[test]
    fn test_validate_short_old_body() {
        let old = "A".repeat(30); // ≤ 50 chars → threshold bypassed
        // Even a very short new body is accepted because old body is short.
        assert!(validate_profile_update(&old, &"B".repeat(2)).is_ok());
    }

    #[test]
    fn test_validate_normal_update() {
        let old = "A".repeat(100);
        let new = "B".repeat(80);
        assert!(validate_profile_update(&old, &new).is_ok());
    }
}
