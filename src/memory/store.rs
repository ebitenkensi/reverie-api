//! Database CRUD operations for message, turn_counter, and user_profile.
//!
//! All functions are async and take a `SqlitePool` reference.
//! Errors are converted to [`crate::error::AppError::Database`].

use sqlx::SqlitePool;

use crate::error::AppError;

// ---------------------------------------------------------------------------
// Row types
// ---------------------------------------------------------------------------

/// A row from the `user_profile` table.
#[allow(dead_code)]
#[derive(Debug, Clone, sqlx::FromRow)]
pub struct ProfileRow {
    pub version: i64,
    pub body: String,
    pub update_cursor: i64,
}

/// A row from the `memory` table.
///
/// `embedding` is stored as a BLOB of little-endian `f32` values and must
/// be decoded by the caller.
#[allow(dead_code)]
#[derive(Debug, Clone, sqlx::FromRow)]
pub struct MemoryRow {
    pub id: i64,
    pub summary: String,
    pub importance: f64,
    pub resolution: i64,
    pub embedding: Vec<u8>,
    pub created_turn: i64,
}

/// A row from the `message` table (un-consolidated messages).
#[allow(dead_code)]
#[derive(Debug, Clone, sqlx::FromRow)]
pub struct MessageRow {
    pub id: i64,
    pub role: String,
    pub content: String,
    pub token_est: i64,
    pub consolidated: i64,
    pub created_at: String,
}

// ---------------------------------------------------------------------------
// Token estimation
// ---------------------------------------------------------------------------

/// Estimate token count from content length.
///
/// `token_est = ceil(chars / 2)` per REQUIREMENTS.md §7.5.
pub fn estimate_tokens(content: &str) -> i64 {
    let chars = content.chars().count();
    chars.div_ceil(2) as i64
}

// ---------------------------------------------------------------------------
// message operations
// ---------------------------------------------------------------------------

/// Insert a message (user or assistant) with an estimated token count.
pub async fn insert_message(
    pool: &SqlitePool,
    role: &str,
    content: &str,
) -> Result<(), AppError> {
    let token_est = estimate_tokens(content);
    sqlx::query(
        "INSERT INTO message (role, content, token_est) VALUES (?, ?, ?)",
    )
    .bind(role)
    .bind(content)
    .bind(token_est)
    .execute(pool)
    .await?;
    Ok(())
}

/// Count un-consolidated messages (consolidated = 0).
pub async fn count_unconsolidated(pool: &SqlitePool) -> Result<i64, AppError> {
    let row: (i64,) = sqlx::query_as(
        "SELECT COUNT(*) FROM message WHERE consolidated = 0",
    )
    .fetch_one(pool)
    .await?;
    Ok(row.0)
}

// ---------------------------------------------------------------------------
// turn_counter operations
// ---------------------------------------------------------------------------

/// Atomically increment the turn counter and return the new value.
///
/// Uses `UPDATE … RETURNING` for atomicity.
pub async fn increment_turn_counter(pool: &SqlitePool) -> Result<i64, AppError> {
    let row: (i64,) = sqlx::query_as(
        "UPDATE system_state SET turn_counter = turn_counter + 1 WHERE id = 1 RETURNING turn_counter",
    )
    .fetch_one(pool)
    .await?;
    Ok(row.0)
}

/// Get the current turn counter value (without incrementing).
#[allow(dead_code)]
pub async fn get_turn_counter(pool: &SqlitePool) -> Result<i64, AppError> {
    let row: (i64,) = sqlx::query_as(
        "SELECT turn_counter FROM system_state WHERE id = 1",
    )
    .fetch_one(pool)
    .await?;
    Ok(row.0)
}

// ---------------------------------------------------------------------------
// user_profile operations
// ---------------------------------------------------------------------------

/// Get the latest user_profile, returns `None` if no profile exists yet.
#[allow(dead_code)]
pub async fn get_latest_profile(pool: &SqlitePool) -> Result<Option<ProfileRow>, AppError> {
    let row = sqlx::query_as::<_, ProfileRow>(
        "SELECT version, body, update_cursor FROM user_profile ORDER BY version DESC LIMIT 1",
    )
    .fetch_optional(pool)
    .await?;
    Ok(row)
}

// ---------------------------------------------------------------------------
// memory operations
// ---------------------------------------------------------------------------

/// Load all memories ordered by id.
#[allow(dead_code)]
pub async fn load_all_memories(pool: &SqlitePool) -> Result<Vec<MemoryRow>, AppError> {
    let rows = sqlx::query_as::<_, MemoryRow>(
        "SELECT id, summary, importance, resolution, embedding, created_turn \
         FROM memory ORDER BY id",
    )
    .fetch_all(pool)
    .await?;
    Ok(rows)
}

/// Increase the importance of a memory, capping at `1.0`.
///
/// SQLite's scalar `MIN()` clamps the value: `MIN(1.0, importance + delta)`.
#[allow(dead_code)]
pub async fn amplify_importance(
    pool: &SqlitePool,
    id: i64,
    delta: f64,
) -> Result<(), AppError> {
    sqlx::query(
        "UPDATE memory SET importance = MIN(1.0, importance + ?) WHERE id = ?",
    )
    .bind(delta)
    .bind(id)
    .execute(pool)
    .await?;
    Ok(())
}

/// Load all un-consolidated messages ordered by id.
#[allow(dead_code)]
pub async fn load_unconsolidated_messages(
    pool: &SqlitePool,
) -> Result<Vec<MessageRow>, AppError> {
    let rows = sqlx::query_as::<_, MessageRow>(
        "SELECT id, role, content, token_est, consolidated, created_at \
         FROM message WHERE consolidated = 0 ORDER BY id",
    )
    .fetch_all(pool)
    .await?;
    Ok(rows)
}

// ---------------------------------------------------------------------------
// memory operations (maintenance)
// ---------------------------------------------------------------------------

/// Apply decay to qualifying memories.
///
/// Multiplies `importance` by `decay_rate` for all memories where
/// `current_turn - created_turn > decay_after_turns`.
/// Returns the number of affected rows.
#[allow(dead_code)]
pub async fn decay_memory_importance(
    pool: &SqlitePool,
    current_turn: i64,
    decay_after_turns: u32,
    decay_rate: f64,
) -> Result<u64, AppError> {
    let threshold = current_turn - decay_after_turns as i64;
    let result = sqlx::query(
        "UPDATE memory SET importance = importance * ? WHERE created_turn < ?",
    )
    .bind(decay_rate)
    .bind(threshold)
    .execute(pool)
    .await?;
    Ok(result.rows_affected())
}

/// Delete a memory by ID.
#[allow(dead_code)]
pub async fn delete_memory(pool: &SqlitePool, id: i64) -> Result<(), AppError> {
    sqlx::query("DELETE FROM memory WHERE id = ?")
        .bind(id)
        .execute(pool)
        .await?;
    Ok(())
}

/// Update a degraded memory's summary and set resolution=1, keeping the
/// original embedding intact.
///
/// After degradation, the embedding deliberately diverges from the summary
/// text — the embedding preserves the original semantic content so that
/// searches still find the memory by its original meaning (e.g. "cat" or
/// "Kyoto"). Only the displayed text becomes vague. Re-generating the
/// embedding from the vague text would create a universal matcher that
/// harms search quality.
#[allow(dead_code)]
pub async fn degrade_memory_summary_only(
    pool: &SqlitePool,
    id: i64,
    summary: &str,
) -> Result<(), AppError> {
    sqlx::query(
        "UPDATE memory SET summary = ?, resolution = 1 WHERE id = ?",
    )
    .bind(summary)
    .bind(id)
    .execute(pool)
    .await?;
    Ok(())
}

/// Reactivate a memory by updating its summary, importance, resolution,
/// embedding, and created_turn. Used when a consolidation detects that
/// a new summary duplicates an existing memory — the existing memory is
/// updated with fresh content rather than creating a duplicate.
#[allow(dead_code)]
pub async fn reactivate_memory<'e, E>(
    executor: E,
    id: i64,
    summary: &str,
    importance: f64,
    embedding: &[u8],
    created_turn: i64,
) -> Result<(), AppError>
where
    E: sqlx::Executor<'e, Database = sqlx::Sqlite>,
{
    sqlx::query(
        "UPDATE memory SET summary = ?, importance = ?, resolution = 0, embedding = ?, created_turn = ? WHERE id = ?",
    )
    .bind(summary)
    .bind(importance)
    .bind(embedding)
    .bind(created_turn)
    .bind(id)
    .execute(executor)
    .await?;
    Ok(())
}

/// Insert a new memory record.
pub async fn insert_memory<'e, E>(
    executor: E,
    summary: &str,
    importance: f64,
    embedding: &[u8],
    created_turn: i64,
) -> Result<i64, AppError>
where
    E: sqlx::Executor<'e, Database = sqlx::Sqlite>,
{
    let result = sqlx::query(
        "INSERT INTO memory (summary, importance, resolution, embedding, created_turn) \
         VALUES (?, ?, 0, ?, ?)",
    )
    .bind(summary)
    .bind(importance)
    .bind(embedding)
    .bind(created_turn)
    .execute(executor)
    .await?;
    Ok(result.last_insert_rowid())
}

/// Mark messages as consolidated by their IDs.
pub async fn mark_messages_consolidated<'e, E>(
    executor: E,
    ids: &[i64],
) -> Result<(), AppError>
where
    E: sqlx::Executor<'e, Database = sqlx::Sqlite>,
{
    if ids.is_empty() {
        return Ok(());
    }
    // Build placeholders dynamically: "?,?,?"
    let placeholders: Vec<&str> = ids.iter().map(|_| "?").collect();
    let sql = format!(
        "UPDATE message SET consolidated = 1 WHERE id IN ({})",
        placeholders.join(",")
    );
    let mut query = sqlx::query(&sql);
    for &id in ids {
        query = query.bind(id);
    }
    query.execute(executor).await?;
    Ok(())
}

// ---------------------------------------------------------------------------
// user_profile operations (maintenance)
// ---------------------------------------------------------------------------

/// Insert a new user profile version.
///
/// `version` and `update_cursor` are provided by the caller.
/// This should be called within a transaction that also advances the cursor.
pub async fn insert_profile<'e, E>(
    executor: E,
    body: &str,
    update_cursor: i64,
) -> Result<(), AppError>
where
    E: sqlx::Executor<'e, Database = sqlx::Sqlite>,
{
    sqlx::query(
        "INSERT INTO user_profile (version, body, update_cursor) \
         SELECT COALESCE(MAX(version), 0) + 1, ?, ? FROM user_profile",
    )
    .bind(body)
    .bind(update_cursor)
    .execute(executor)
    .await?;
    Ok(())
}

/// Load memories created after the given cursor (for profile update).
#[allow(dead_code)]
pub async fn load_memories_since_cursor(
    pool: &SqlitePool,
    cursor: i64,
) -> Result<Vec<MemoryRow>, AppError> {
    let rows = sqlx::query_as::<_, MemoryRow>(
        "SELECT id, summary, importance, resolution, embedding, created_turn \
         FROM memory WHERE created_turn > ? ORDER BY created_turn",
    )
    .bind(cursor)
    .fetch_all(pool)
    .await?;
    Ok(rows)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::client::encode_embedding;

    #[sqlx::test(migrations = "./migrations")]
    async fn test_insert_and_count(pool: SqlitePool) {
        insert_message(&pool, "user", "hello world").await.unwrap();
        insert_message(&pool, "assistant", "hi there").await.unwrap();
        assert_eq!(count_unconsolidated(&pool).await.unwrap(), 2);
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_turn_counter_atomic(pool: SqlitePool) {
        let t1 = increment_turn_counter(&pool).await.unwrap();
        let t2 = increment_turn_counter(&pool).await.unwrap();
        let t3 = get_turn_counter(&pool).await.unwrap();
        assert_eq!(t1, 1);
        assert_eq!(t2, 2);
        assert_eq!(t3, 2);
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_get_latest_profile_none(pool: SqlitePool) {
        let profile = get_latest_profile(&pool).await.unwrap();
        assert!(profile.is_none());
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_estimate_tokens(_pool: SqlitePool) {
        assert_eq!(estimate_tokens(""), 0);
        assert_eq!(estimate_tokens("a"), 1);
        assert_eq!(estimate_tokens("ab"), 1);
        assert_eq!(estimate_tokens("abc"), 2);
        assert_eq!(estimate_tokens("hello world"), 6);
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_load_all_memories_empty(pool: SqlitePool) {
        let mems = load_all_memories(&pool).await.unwrap();
        assert!(mems.is_empty());
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_amplify_importance(pool: SqlitePool) {
        // Insert a test memory.
        let embedding = vec![0u8; 16]; // dummy BLOB
        sqlx::query(
            "INSERT INTO memory (summary, importance, embedding, created_turn) \
             VALUES (?, ?, ?, ?)",
        )
        .bind("test memory")
        .bind(0.5)
        .bind(&embedding)
        .bind(1i64)
        .execute(&pool)
        .await
        .unwrap();

        // Amplify by 0.2 → should become 0.7.
        amplify_importance(&pool, 1, 0.2).await.unwrap();
        let row: (f64,) = sqlx::query_as("SELECT importance FROM memory WHERE id = 1")
            .fetch_one(&pool)
            .await
            .unwrap();
        assert!((row.0 - 0.7).abs() < 1e-6);

        // Amplify by 0.5 → should be capped at 1.0 (0.7 + 0.5 > 1.0).
        amplify_importance(&pool, 1, 0.5).await.unwrap();
        let row: (f64,) = sqlx::query_as("SELECT importance FROM memory WHERE id = 1")
            .fetch_one(&pool)
            .await
            .unwrap();
        assert!((row.0 - 1.0).abs() < 1e-6);
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_load_all_memories_with_data(pool: SqlitePool) {
        let embedding = vec![0u8; 16];
        sqlx::query(
            "INSERT INTO memory (summary, importance, embedding, created_turn) \
             VALUES (?, ?, ?, ?)",
        )
        .bind("alpha")
        .bind(0.3)
        .bind(&embedding)
        .bind(1i64)
        .execute(&pool)
        .await
        .unwrap();

        sqlx::query(
            "INSERT INTO memory (summary, importance, embedding, created_turn) \
             VALUES (?, ?, ?, ?)",
        )
        .bind("beta")
        .bind(0.8)
        .bind(&embedding)
        .bind(2i64)
        .execute(&pool)
        .await
        .unwrap();

        let mems = load_all_memories(&pool).await.unwrap();
        assert_eq!(mems.len(), 2);
        assert_eq!(mems[0].summary, "alpha");
        assert_eq!(mems[1].summary, "beta");
        assert!((mems[1].importance - 0.8).abs() < 1e-6);
        assert_eq!(mems[0].created_turn, 1);
        assert_eq!(mems[1].created_turn, 2);
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_decay_memory_importance(pool: SqlitePool) {
        let emb = vec![0u8; 16];
        // Insert 3 memories: old (turn 1), borderline (turn 50), new (turn 60)
        sqlx::query("INSERT INTO memory (summary, importance, embedding, created_turn) VALUES (?, ?, ?, ?)")
            .bind("old").bind(0.8).bind(&emb).bind(1i64).execute(&pool).await.unwrap();
        sqlx::query("INSERT INTO memory (summary, importance, embedding, created_turn) VALUES (?, ?, ?, ?)")
            .bind("borderline").bind(0.6).bind(&emb).bind(50i64).execute(&pool).await.unwrap();
        sqlx::query("INSERT INTO memory (summary, importance, embedding, created_turn) VALUES (?, ?, ?, ?)")
            .bind("new").bind(0.9).bind(&emb).bind(60i64).execute(&pool).await.unwrap();

        // Decay with current_turn=100, decay_after=50 → memories with created_turn < 50 decay
        let affected = decay_memory_importance(&pool, 100, 50, 0.95).await.unwrap();
        assert_eq!(affected, 1); // only "old" (turn 1) decays

        // Check old memory was decayed (0.8 * 0.95 = 0.76)
        let row: (f64,) = sqlx::query_as("SELECT importance FROM memory WHERE summary = 'old'")
            .fetch_one(&pool).await.unwrap();
        assert!((row.0 - 0.76).abs() < 1e-6);

        // New memory not decayed
        let row: (f64,) = sqlx::query_as("SELECT importance FROM memory WHERE summary = 'new'")
            .fetch_one(&pool).await.unwrap();
        assert!((row.0 - 0.9).abs() < 1e-6);
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_delete_memory(pool: SqlitePool) {
        let emb = vec![0u8; 16];
        sqlx::query("INSERT INTO memory (summary, importance, embedding, created_turn) VALUES (?, ?, ?, ?)")
            .bind("to_delete").bind(0.1).bind(&emb).bind(1i64).execute(&pool).await.unwrap();

        assert_eq!(load_all_memories(&pool).await.unwrap().len(), 1);
        delete_memory(&pool, 1).await.unwrap();
        assert_eq!(load_all_memories(&pool).await.unwrap().len(), 0);
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_insert_memory(pool: SqlitePool) {
        let emb = vec![0u8; 16];
        let id = insert_memory(&pool, "test summary", 0.5, &emb, 1).await.unwrap();
        assert_eq!(id, 1);

        let mems = load_all_memories(&pool).await.unwrap();
        assert_eq!(mems.len(), 1);
        assert_eq!(mems[0].summary, "test summary");
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_mark_messages_consolidated(pool: SqlitePool) {
        insert_message(&pool, "user", "hello").await.unwrap();
        insert_message(&pool, "assistant", "hi").await.unwrap();

        assert_eq!(count_unconsolidated(&pool).await.unwrap(), 2);
        mark_messages_consolidated(&pool, &[1, 2]).await.unwrap();
        assert_eq!(count_unconsolidated(&pool).await.unwrap(), 0);
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_mark_messages_consolidated_empty(pool: SqlitePool) {
        // Should not error on empty list
        mark_messages_consolidated(&pool, &[]).await.unwrap();
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_insert_profile(pool: SqlitePool) {
        insert_profile(&pool, "user likes cats", 10).await.unwrap();

        let profile = get_latest_profile(&pool).await.unwrap().unwrap();
        assert_eq!(profile.version, 1);
        assert_eq!(profile.body, "user likes cats");
        assert_eq!(profile.update_cursor, 10);

        // Insert another version
        insert_profile(&pool, "updated profile", 20).await.unwrap();
        let profile = get_latest_profile(&pool).await.unwrap().unwrap();
        assert_eq!(profile.version, 2);
        assert_eq!(profile.update_cursor, 20);
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_degrade_memory_summary_only_preserves_embedding(pool: SqlitePool) {
        let original_embedding = encode_embedding(&[1.0f32, 0.0, 0.0, 0.5]);
        sqlx::query(
            "INSERT INTO memory (summary, importance, resolution, embedding, created_turn) \
             VALUES (?, ?, 0, ?, ?)",
        )
        .bind("original summary")
        .bind(0.5)
        .bind(&original_embedding)
        .bind(1i64)
        .execute(&pool)
        .await
        .unwrap();

        degrade_memory_summary_only(&pool, 1, "vague memory").await.unwrap();

        let mems = load_all_memories(&pool).await.unwrap();
        assert_eq!(mems.len(), 1);
        assert_eq!(mems[0].summary, "vague memory");
        assert_eq!(mems[0].resolution, 1);
        // Embedding must be preserved exactly (not re-generated from vague text).
        assert_eq!(mems[0].embedding, original_embedding);
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_reactivate_memory(pool: SqlitePool) {
        let old_embedding = encode_embedding(&[0.1f32, 0.2, 0.3, 0.4]);
        let new_embedding = encode_embedding(&[0.9f32, 0.8, 0.7, 0.6]);
        sqlx::query(
            "INSERT INTO memory (summary, importance, resolution, embedding, created_turn) \
             VALUES (?, ?, 1, ?, ?)",
        )
        .bind("old vague memory")
        .bind(0.15)
        .bind(&old_embedding)
        .bind(5i64)
        .execute(&pool)
        .await
        .unwrap();

        reactivate_memory(&pool, 1, "fresh summary", 0.5, &new_embedding, 20)
            .await
            .unwrap();

        let mems = load_all_memories(&pool).await.unwrap();
        assert_eq!(mems.len(), 1);
        assert_eq!(mems[0].summary, "fresh summary");
        assert!((mems[0].importance - 0.5).abs() < 1e-6);
        assert_eq!(mems[0].resolution, 0);
        assert_eq!(mems[0].embedding, new_embedding);
        assert_eq!(mems[0].created_turn, 20);
    }
}