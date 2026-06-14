//! Maintenance orchestration: forget → consolidate → profile update.
//!
//! See REQUIREMENTS.md FR-4.1 and FR-4.2.

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use crate::config::Config;
use crate::error::AppError;
use crate::llm;
use crate::memory::{consolidate, profile, store};
use crate::AppState;

/// Try to start maintenance if not already running.
///
/// Uses `compare_exchange` on the `AtomicBool` in `AppState` to prevent
/// overlapping runs. If successful, spawns a background task that runs
/// the full pipeline and resets the flag on completion.
pub fn try_start_maintenance(state: Arc<AppState>) {
    let was_running = state.maintenance_running.compare_exchange(
        false,
        true,
        Ordering::SeqCst,
        Ordering::SeqCst,
    );
    if was_running.is_err() {
        tracing::debug!("maintenance already running, skipping");
        return;
    }

    tokio::spawn(async move {
        run_maintenance(&state).await;
        state.maintenance_running.store(false, Ordering::SeqCst);
    });
}

/// Run the full maintenance pipeline.
///
/// Steps:
/// 1. Forget: decay → degrade → delete
/// 2. Consolidate: summarize unconsolidated messages into memories
/// 3. Update profile
///
/// Each step catches its own errors and logs them (FR-4.2).
pub async fn run_maintenance(state: &AppState) {
    let start = Instant::now();

    // Step 1: Forget cascade.
    forget_cascade(state).await;

    // Step 2: Consolidate.
    if let Err(e) = consolidate::consolidate(
        &state.db,
        &state.http_client,
        &state.upstream_url,
        &state.embedding_url,
        &state.config,
    )
    .await
    {
        tracing::error!("consolidation failed: {e}");
    }

    // Step 3: Update profile.
    if let Err(e) = profile::update_profile(
        &state.db,
        &state.http_client,
        &state.upstream_url,
        &state.config,
    )
    .await
    {
        tracing::error!("profile update failed: {e}");
    }

    tracing::info!(elapsed = ?start.elapsed(), "maintenance cycle completed");
}

/// Execute the forget cascade: decay → degrade → delete.
async fn forget_cascade(state: &AppState) {
    let pool = &state.db;
    let config = &state.config;

    let current_turn = match store::get_turn_counter(pool).await {
        Ok(t) => t,
        Err(e) => {
            tracing::error!("failed to get turn counter for forget cascade: {e}");
            return;
        }
    };

    // 1. Decay: multiply importance by decay_rate for old memories.
    let decay_start = Instant::now();
    match store::decay_memory_importance(
        pool,
        current_turn,
        config.memory.decay_after_turns,
        config.memory.decay_rate,
    )
    .await
    {
        Ok(count) => tracing::info!(elapsed = ?decay_start.elapsed(), count, "memories decayed"),
        Err(e) => tracing::error!("decay step failed: {e}"),
    }

    // 2. Degrade: find memories that should be degraded and rewrite them.
    let degrade_start = Instant::now();
    match degrade_memories(state).await {
        Ok(count) => tracing::info!(elapsed = ?degrade_start.elapsed(), count, "memories degraded"),
        Err(e) => tracing::error!("degradation step failed: {e}"),
    }

    // 3. Delete: remove memories that meet deletion criteria.
    let delete_start = Instant::now();
    match delete_memories(pool, current_turn, config).await {
        Ok(count) => tracing::info!(elapsed = ?delete_start.elapsed(), count, "memories deleted"),
        Err(e) => tracing::error!("deletion step failed: {e}"),
    }
}



/// Degrade memories that meet the criteria.
///
/// Uses SQL-side filtering to avoid transferring embeddings for all memories.
/// Only the `id` and `summary` of eligible candidates are loaded from the DB.
///
/// For each candidate:
/// - Call LLM to rewrite the summary (vague / obfuscated text)
/// - If successful, update summary and set resolution=1, preserving the
///   original embedding (so searches still find the memory by its original
///   meaning)
/// - If LLM produces empty output, skip (next maintenance will retry)
async fn degrade_memories(
    state: &AppState,
) -> Result<usize, AppError> {
    let start = Instant::now();
    let pool = &state.db;
    let config = &state.config;

    if config.meta.model.is_empty() {
        tracing::warn!("no model configured for degradation, skipping");
        return Ok(0);
    }

    let threshold = config.memory.degrade_threshold;
    let batch_limit = config.memory.degrade_batch_limit;

    // Count all eligible before applying batch limit, for logging.
    let total_eligible =
        store::count_degradation_candidates(pool, threshold).await? as usize;

    // Load only (id, summary) of candidates — no embeddings transferred.
    let candidates =
        store::load_degradation_candidates(pool, threshold, batch_limit).await?;

    let deferred = total_eligible.saturating_sub(candidates.len());

    let mut degraded = 0usize;
    for candidate in &candidates {
        // Call LLM to rewrite summary.
        let degraded_summary = match llm::client::generate_meta(
            &state.http_client,
            &state.upstream_url,
            &config.meta.model,
            config.meta.temperature,
            config.meta.max_tokens,
            &config.upstream.api_key,
            config.meta.disable_thinking,
            llm::prompts::DEGRADATION_SYSTEM_PROMPT,
            &llm::prompts::build_degradation_user_prompt(&candidate.summary),
        )
        .await
        {
            Ok(text) => text,
            Err(e) => {
                tracing::warn!("failed to rewrite memory {}: {e}", candidate.id);
                continue;
            }
        };

        // Guard against an empty rewrite: storing it would erase the memory's
        // summary. Leave the memory as-is; the next cycle will retry.
        if degraded_summary.trim().is_empty() {
            tracing::warn!(
                "degradation produced empty summary for memory {}, skipping",
                candidate.id
            );
            continue;
        }

        // Update summary only — preserve the original embedding.
        //
        // DESIGN: Degraded memories retain their original embedding so that
        // semantic search still finds them by their original meaning (e.g.
        // "cat" or "Kyoto"). Only the displayed text becomes vague. Re-
        // generating the embedding from the vague text would create a
        // universal matcher that harms search quality (E2E observation:
        // degraded #1 matched everything at 0.4–0.6 cosine similarity,
        // later amplified from 0.28 to 0.452 via the zombie feedback loop).
        store::degrade_memory_summary_only(pool, candidate.id, &degraded_summary)
            .await?;
        degraded += 1;
    }

    tracing::info!(elapsed = ?start.elapsed(), degraded, deferred, "degradation cycle completed");
    Ok(degraded)
}

/// Delete memories that meet the deletion criteria.
///
/// Uses a single SQL `DELETE … WHERE` statement instead of loading all
/// memories and deleting one-by-one.
async fn delete_memories(
    pool: &sqlx::PgPool,
    current_turn: i64,
    config: &Config,
) -> Result<usize, AppError> {
    let start = Instant::now();
    let removed = store::delete_memories_eligible(
        pool,
        current_turn,
        config.memory.min_importance,
        config.memory.delete_grace_turns,
    )
    .await?;
    tracing::info!(elapsed = ?start.elapsed(), count = removed, "deleted memories");
    Ok(removed as usize)
}

#[cfg(test)]
mod tests {
    use crate::memory::forget;
    use crate::memory::store::MemoryRow;

    fn make_memory(id: i64, importance: f64, resolution: i32) -> MemoryRow {
        MemoryRow {
            id,
            summary: String::new(),
            importance,
            resolution,
            embedding: pgvector::Vector::from(vec![0.0f32; 4096]),
            created_turn: 1,
        }
    }

    /// Moved from production code — pure function kept for unit-testing the
    /// filter logic that is now expressed in SQL.
    fn select_degradation_candidates(
        memories: &[MemoryRow],
        degrade_threshold: f64,
        batch_limit: u32,
    ) -> Vec<&MemoryRow> {
        let mut eligible: Vec<_> = memories
            .iter()
            .filter(|m| forget::should_degrade(m, degrade_threshold))
            .collect();

        if batch_limit > 0 {
            eligible.truncate(batch_limit as usize);
        }

        eligible
    }

    #[test]
    fn test_select_degradation_candidates_no_limit() {
        let memories = vec![
            make_memory(1, 0.2, 0), // eligible
            make_memory(2, 0.5, 0), // not eligible (above threshold)
            make_memory(3, 0.1, 0), // eligible
        ];
        let candidates = select_degradation_candidates(&memories, 0.3, 0);
        assert_eq!(candidates.len(), 2);
    }

    #[test]
    fn test_select_degradation_candidates_with_limit() {
        let memories = vec![
            make_memory(1, 0.2, 0),  // eligible
            make_memory(2, 0.1, 0),  // eligible
            make_memory(3, 0.05, 0), // eligible
        ];
        let candidates = select_degradation_candidates(&memories, 0.3, 2);
        assert_eq!(candidates.len(), 2);
    }

    #[test]
    fn test_select_degradation_candidates_already_degraded() {
        let memories = vec![
            make_memory(1, 0.2, 0), // eligible
            make_memory(2, 0.1, 1), // already degraded (resolution=1)
        ];
        let candidates = select_degradation_candidates(&memories, 0.3, 0);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].id, 1);
    }

    #[test]
    fn test_select_degradation_candidates_none_eligible() {
        let memories = vec![
            make_memory(1, 0.5, 0), // above threshold
            make_memory(2, 0.3, 1), // already degraded
        ];
        let candidates = select_degradation_candidates(&memories, 0.3, 0);
        assert!(candidates.is_empty());
    }
}
