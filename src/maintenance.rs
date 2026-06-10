//! Maintenance orchestration: forget → consolidate → profile update.
//!
//! See REQUIREMENTS.md FR-4.1 and FR-4.2.

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use crate::config::Config;
use crate::error::AppError;
use crate::llm;
use crate::memory::{consolidate, forget, profile, store};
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
    match degrade_memories(state, current_turn).await {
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
/// For each memory that should be degraded:
/// - Call LLM to rewrite the summary
/// - If successful, regenerate embedding and update the memory
/// - If embedding fails, skip (next maintenance will retry)
async fn degrade_memories(
    state: &AppState,
    _current_turn: i64,
) -> Result<usize, AppError> {
    let start = Instant::now();
    let memories = store::load_all_memories(&state.db).await?;
    let config = &state.config;

    if config.meta.model.is_empty() {
        tracing::warn!("no model configured for degradation, skipping");
        return Ok(0);
    }

    let mut degraded = 0usize;
    for memory in &memories {
        if !forget::should_degrade(memory, config.memory.degrade_threshold) {
            continue;
        }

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
            &llm::prompts::build_degradation_user_prompt(&memory.summary),
        )
        .await
        {
            Ok(text) => text,
            Err(e) => {
                tracing::warn!("failed to rewrite memory {}: {e}", memory.id);
                continue;
            }
        };

        // Guard against an empty rewrite: storing it would erase the memory's
        // summary. Leave the memory as-is; the next cycle will retry.
        if degraded_summary.trim().is_empty() {
            tracing::warn!(
                "degradation produced empty summary for memory {}, skipping",
                memory.id
            );
            continue;
        }

        // Regenerate embedding.
        let embedding = match llm::client::generate_embedding(
            &state.http_client,
            &state.embedding_url,
            &config.embedding.model,
            &config.embedding.api_key,
            &degraded_summary,
        )
        .await
        {
            Ok(vec) => llm::client::encode_embedding(&vec),
            Err(e) => {
                tracing::warn!(
                    "failed to regenerate embedding for memory {}: {e}",
                    memory.id
                );
                continue;
            }
        };

        store::update_memory_after_degradation(
            &state.db,
            memory.id,
            &degraded_summary,
            &embedding,
        )
        .await?;
        degraded += 1;
    }

    tracing::info!(elapsed = ?start.elapsed(), count = degraded, "degraded memories");
    Ok(degraded)
}

/// Delete memories that meet the deletion criteria.
async fn delete_memories(
    pool: &sqlx::SqlitePool,
    current_turn: i64,
    config: &Config,
) -> Result<usize, AppError> {
    let start = Instant::now();
    let memories = store::load_all_memories(pool).await?;
    let mut deleted = 0usize;
    for memory in &memories {
        if forget::should_delete(
            memory,
            current_turn,
            config.memory.min_importance,
            config.memory.delete_grace_turns,
        ) {
            store::delete_memory(pool, memory.id).await?;
            deleted += 1;
        }
    }
    tracing::info!(elapsed = ?start.elapsed(), count = deleted, "deleted memories");
    Ok(deleted)
}
