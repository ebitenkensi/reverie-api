//! Database CRUD operations for message, turn_counter, and user_profile.
//!
//! All functions are async and take a `PgPool` reference.
//! Errors are converted to [`crate::error::AppError::Database`].

use sqlx::PgPool;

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
#[allow(dead_code)]
#[derive(Debug, Clone, sqlx::FromRow)]
pub struct MemoryRow {
    pub id: i64,
    pub summary: String,
    pub importance: f64,
    pub resolution: i32,
    pub embedding: pgvector::Vector,
    pub created_turn: i64,
}

/// A row from the `memory` table with similarity score.
#[allow(dead_code)]
#[derive(Debug, Clone, sqlx::FromRow)]
pub struct SimilarMemoryRow {
    pub id: i64,
    pub summary: String,
    pub importance: f64,
    pub resolution: i32,
    pub created_turn: i64,
    pub similarity: f64,
}

/// A row from the `message` table (un-consolidated messages).
#[allow(dead_code)]
#[derive(Debug, Clone, sqlx::FromRow)]
pub struct MessageRow {
    pub id: i64,
    pub role: String,
    pub content: String,
    pub token_est: i64,
    pub consolidated: bool,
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
    pool: &PgPool,
    role: &str,
    content: &str,
) -> Result<(), AppError> {
    let token_est = estimate_tokens(content);
    sqlx::query(
        "INSERT INTO message (role, content, token_est) VALUES ($1, $2, $3)",
    )
    .bind(role)
    .bind(content)
    .bind(token_est)
    .execute(pool)
    .await?;
    Ok(())
}

/// Count un-consolidated messages (consolidated = FALSE).
pub async fn count_unconsolidated(pool: &PgPool) -> Result<i64, AppError> {
    let row: (i64,) = sqlx::query_as(
        "SELECT COUNT(*) FROM message WHERE NOT consolidated",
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
pub async fn increment_turn_counter(pool: &PgPool) -> Result<i64, AppError> {
    let row: (i64,) = sqlx::query_as(
        "UPDATE system_state SET turn_counter = turn_counter + 1 WHERE id = 1 RETURNING turn_counter",
    )
    .fetch_one(pool)
    .await?;
    Ok(row.0)
}

/// Get the current turn counter value (without incrementing).
#[allow(dead_code)]
pub async fn get_turn_counter(pool: &PgPool) -> Result<i64, AppError> {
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
pub async fn get_latest_profile(pool: &PgPool) -> Result<Option<ProfileRow>, AppError> {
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
pub async fn load_all_memories(pool: &PgPool) -> Result<Vec<MemoryRow>, AppError> {
    let rows = sqlx::query_as::<_, MemoryRow>(
        "SELECT id, summary, importance, resolution, embedding, created_turn \
         FROM memory ORDER BY id",
    )
    .fetch_all(pool)
    .await?;
    Ok(rows)
}

/// Search memories by cosine similarity using pgvector.
/// Returns memories with similarity >= threshold, ordered by similarity desc, limited to `limit`.
pub async fn search_memories(
    pool: &PgPool,
    query_embedding: &pgvector::Vector,
    threshold: f64,
    limit: usize,
) -> Result<Vec<SimilarMemoryRow>, AppError> {
    sqlx::query_as::<_, SimilarMemoryRow>(
        "SELECT id, summary, importance, resolution, created_turn, \
         1 - (embedding <=> $1) AS similarity \
         FROM memory \
         WHERE 1 - (embedding <=> $1) >= $2 \
         ORDER BY embedding <=> $1 \
         LIMIT $3"
    )
    .bind(query_embedding)
    .bind(threshold)
    .bind(limit as i64)
    .fetch_all(pool)
    .await
    .map_err(AppError::Database)
}

/// Find the best merge candidate for a new embedding using pgvector.
/// Returns (id, similarity) if a candidate above threshold exists.
pub async fn find_merge_candidate_db<'e, E>(
    executor: E,
    query_embedding: &pgvector::Vector,
    threshold: f64,
) -> Result<Option<(i64, f64)>, AppError>
where
    E: sqlx::Executor<'e, Database = sqlx::Postgres>,
{
    let row: Option<(i64, f64)> = sqlx::query_as(
        "SELECT id, 1 - (embedding <=> $1) AS similarity \
         FROM memory \
         WHERE 1 - (embedding <=> $1) >= $2 \
         ORDER BY embedding <=> $1 \
         LIMIT 1"
    )
    .bind(query_embedding)
    .bind(threshold)
    .fetch_optional(executor)
    .await
    .map_err(AppError::Database)?;
    Ok(row)
}

/// Increase the importance of a memory, capping at `1.0`.
///
/// PostgreSQL's scalar `LEAST()` clamps the value: `LEAST(1.0, importance + delta)`.
#[allow(dead_code)]
pub async fn amplify_importance(
    pool: &PgPool,
    id: i64,
    delta: f64,
) -> Result<(), AppError> {
    sqlx::query(
        "UPDATE memory SET importance = LEAST(1.0, importance + $1) WHERE id = $2",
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
    pool: &PgPool,
) -> Result<Vec<MessageRow>, AppError> {
    let rows = sqlx::query_as::<_, MessageRow>(
        "SELECT id, role, content, token_est, consolidated, created_at \
         FROM message WHERE NOT consolidated ORDER BY id",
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
    pool: &PgPool,
    current_turn: i64,
    decay_after_turns: u32,
    decay_rate: f64,
) -> Result<u64, AppError> {
    let threshold = current_turn - decay_after_turns as i64;
    let result = sqlx::query(
        "UPDATE memory SET importance = importance * $1 WHERE created_turn < $2",
    )
    .bind(decay_rate)
    .bind(threshold)
    .execute(pool)
    .await?;
    Ok(result.rows_affected())
}

/// Delete a memory by ID.
#[allow(dead_code)]
pub async fn delete_memory(pool: &PgPool, id: i64) -> Result<(), AppError> {
    sqlx::query("DELETE FROM memory WHERE id = $1")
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
    pool: &PgPool,
    id: i64,
    summary: &str,
) -> Result<(), AppError> {
    sqlx::query(
        "UPDATE memory SET summary = $1, resolution = 1 WHERE id = $2",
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
    embedding: &pgvector::Vector,
    created_turn: i64,
) -> Result<(), AppError>
where
    E: sqlx::Executor<'e, Database = sqlx::Postgres>,
{
    sqlx::query(
        "UPDATE memory SET summary = $1, importance = $2, resolution = 0, embedding = $3, created_turn = $4 WHERE id = $5",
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
    embedding: &pgvector::Vector,
    created_turn: i64,
) -> Result<i64, AppError>
where
    E: sqlx::Executor<'e, Database = sqlx::Postgres>,
{
    let row: (i64,) = sqlx::query_as(
        "INSERT INTO memory (summary, importance, resolution, embedding, created_turn) \
         VALUES ($1, $2, 0, $3, $4) \
         RETURNING id"
    )
    .bind(summary)
    .bind(importance)
    .bind(embedding)
    .bind(created_turn)
    .fetch_one(executor)
    .await?;
    Ok(row.0)
}

/// Mark messages as consolidated by their IDs.
pub async fn mark_messages_consolidated<'e, E>(
    executor: E,
    ids: &[i64],
) -> Result<(), AppError>
where
    E: sqlx::Executor<'e, Database = sqlx::Postgres>,
{
    if ids.is_empty() {
        return Ok(());
    }
    let placeholders: Vec<String> = ids.iter().enumerate().map(|(i, _)| format!("${}", i + 1)).collect();
    let sql = format!(
        "UPDATE message SET consolidated = TRUE WHERE id IN ({})",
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
// memory operations (SQL-side filtering for maintenance)
// ---------------------------------------------------------------------------

/// Lightweight row for degradation candidates — embedding not needed.
#[derive(Debug, Clone, sqlx::FromRow)]
pub struct DegradationCandidate {
    pub id: i64,
    pub summary: String,
}

/// Load degradation candidates from DB using SQL-side filtering.
///
/// Returns memories where `importance < degrade_threshold AND resolution = 0`,
/// ordered by `id`, limited to `batch_limit` rows. When `batch_limit` is 0,
/// no LIMIT is applied (all eligible rows returned) by binding `NULL` to the
/// LIMIT clause — PostgreSQL treats `LIMIT NULL` as "no limit".
pub async fn load_degradation_candidates(
    pool: &PgPool,
    degrade_threshold: f64,
    batch_limit: u32,
) -> Result<Vec<DegradationCandidate>, AppError> {
    let limit: Option<i64> = if batch_limit > 0 {
        Some(batch_limit as i64)
    } else {
        None
    };
    let rows = sqlx::query_as::<_, DegradationCandidate>(
        "SELECT id, summary FROM memory \
         WHERE importance < $1 AND resolution = 0 \
         ORDER BY id LIMIT $2",
    )
    .bind(degrade_threshold)
    .bind(limit)
    .fetch_all(pool)
    .await?;
    Ok(rows)
}

/// Count all degradation-eligible memories (importance < threshold, resolution = 0).
///
/// Used to compute the `deferred` count for logging. Note: this count and
/// the candidates fetched by `load_degradation_candidates` are separate
/// queries, so the `deferred = total - batch_limit` calculation may drift
/// if rows are modified between the two calls. This is acceptable for
/// informational logging — the actual processing remains correct.
pub async fn count_degradation_candidates(
    pool: &PgPool,
    degrade_threshold: f64,
) -> Result<i64, AppError> {
    let row: (i64,) = sqlx::query_as(
        "SELECT COUNT(*) FROM memory WHERE importance < $1 AND resolution = 0",
    )
    .bind(degrade_threshold)
    .fetch_one(pool)
    .await?;
    Ok(row.0)
}

/// Delete memories that meet the deletion criteria in a single SQL statement.
///
/// Deleting is done entirely on the DB side: memories with
/// `importance < min_importance AND created_turn < turn_threshold` are deleted,
/// where `turn_threshold = current_turn - delete_grace_turns`.
/// Returns the number of deleted rows.
pub async fn delete_memories_eligible(
    pool: &PgPool,
    current_turn: i64,
    min_importance: f64,
    delete_grace_turns: u32,
) -> Result<u64, AppError> {
    let turn_threshold = current_turn - delete_grace_turns as i64;
    let result = sqlx::query(
        "DELETE FROM memory WHERE importance < $1 AND created_turn < $2",
    )
    .bind(min_importance)
    .bind(turn_threshold)
    .execute(pool)
    .await?;
    Ok(result.rows_affected())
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
    E: sqlx::Executor<'e, Database = sqlx::Postgres>,
{
    sqlx::query(
        "INSERT INTO user_profile (version, body, update_cursor) \
         SELECT COALESCE(MAX(version), 0) + 1, $1, $2 FROM user_profile",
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
    pool: &PgPool,
    cursor: i64,
) -> Result<Vec<MemoryRow>, AppError> {
    let rows = sqlx::query_as::<_, MemoryRow>(
        "SELECT id, summary, importance, resolution, embedding, created_turn \
         FROM memory WHERE created_turn > $1 ORDER BY created_turn",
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

    fn dummy_embedding() -> pgvector::Vector {
        pgvector::Vector::from(vec![0.0f32; 4096])
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_insert_and_count(pool: PgPool) {
        insert_message(&pool, "user", "hello world").await.unwrap();
        insert_message(&pool, "assistant", "hi there").await.unwrap();
        assert_eq!(count_unconsolidated(&pool).await.unwrap(), 2);
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_turn_counter_atomic(pool: PgPool) {
        let t1 = increment_turn_counter(&pool).await.unwrap();
        let t2 = increment_turn_counter(&pool).await.unwrap();
        let t3 = get_turn_counter(&pool).await.unwrap();
        assert_eq!(t1, 1);
        assert_eq!(t2, 2);
        assert_eq!(t3, 2);
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_get_latest_profile_none(pool: PgPool) {
        let profile = get_latest_profile(&pool).await.unwrap();
        assert!(profile.is_none());
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_estimate_tokens(_pool: PgPool) {
        assert_eq!(estimate_tokens(""), 0);
        assert_eq!(estimate_tokens("a"), 1);
        assert_eq!(estimate_tokens("ab"), 1);
        assert_eq!(estimate_tokens("abc"), 2);
        assert_eq!(estimate_tokens("hello world"), 6);
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_load_all_memories_empty(pool: PgPool) {
        let mems = load_all_memories(&pool).await.unwrap();
        assert!(mems.is_empty());
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_amplify_importance(pool: PgPool) {
        let embedding = dummy_embedding();
        sqlx::query(
            "INSERT INTO memory (summary, importance, embedding, created_turn) \
             VALUES ($1, $2, $3, $4)",
        )
        .bind("test memory")
        .bind(0.5)
        .bind(&embedding)
        .bind(1i64)
        .execute(&pool)
        .await
        .unwrap();

        let id: (i64,) = sqlx::query_as("SELECT id FROM memory WHERE summary = $1")
            .bind("test memory")
            .fetch_one(&pool)
            .await
            .unwrap();

        amplify_importance(&pool, id.0, 0.2).await.unwrap();
        let row: (f64,) = sqlx::query_as("SELECT importance FROM memory WHERE id = $1")
            .bind(id.0)
            .fetch_one(&pool)
            .await
            .unwrap();
        assert!((row.0 - 0.7).abs() < 1e-6);

        amplify_importance(&pool, id.0, 0.5).await.unwrap();
        let row: (f64,) = sqlx::query_as("SELECT importance FROM memory WHERE id = $1")
            .bind(id.0)
            .fetch_one(&pool)
            .await
            .unwrap();
        assert!((row.0 - 1.0).abs() < 1e-6);
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_load_all_memories_with_data(pool: PgPool) {
        let embedding = dummy_embedding();
        sqlx::query(
            "INSERT INTO memory (summary, importance, embedding, created_turn) \
             VALUES ($1, $2, $3, $4)",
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
             VALUES ($1, $2, $3, $4)",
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
    async fn test_decay_memory_importance(pool: PgPool) {
        let emb = dummy_embedding();
        sqlx::query("INSERT INTO memory (summary, importance, embedding, created_turn) VALUES ($1, $2, $3, $4)")
            .bind("old").bind(0.8).bind(&emb).bind(1i64).execute(&pool).await.unwrap();
        sqlx::query("INSERT INTO memory (summary, importance, embedding, created_turn) VALUES ($1, $2, $3, $4)")
            .bind("borderline").bind(0.6).bind(&emb).bind(50i64).execute(&pool).await.unwrap();
        sqlx::query("INSERT INTO memory (summary, importance, embedding, created_turn) VALUES ($1, $2, $3, $4)")
            .bind("new").bind(0.9).bind(&emb).bind(60i64).execute(&pool).await.unwrap();

        let affected = decay_memory_importance(&pool, 100, 50, 0.95).await.unwrap();
        assert_eq!(affected, 1);

        let row: (f64,) = sqlx::query_as("SELECT importance FROM memory WHERE summary = $1")
            .bind("old")
            .fetch_one(&pool).await.unwrap();
        assert!((row.0 - 0.76).abs() < 1e-6);

        let row: (f64,) = sqlx::query_as("SELECT importance FROM memory WHERE summary = $1")
            .bind("new")
            .fetch_one(&pool).await.unwrap();
        assert!((row.0 - 0.9).abs() < 1e-6);
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_delete_memory(pool: PgPool) {
        let emb = dummy_embedding();
        sqlx::query("INSERT INTO memory (summary, importance, embedding, created_turn) VALUES ($1, $2, $3, $4)")
            .bind("to_delete").bind(0.1).bind(&emb).bind(1i64).execute(&pool).await.unwrap();

        let id: (i64,) = sqlx::query_as("SELECT id FROM memory WHERE summary = $1")
            .bind("to_delete")
            .fetch_one(&pool)
            .await
            .unwrap();

        assert_eq!(load_all_memories(&pool).await.unwrap().len(), 1);
        delete_memory(&pool, id.0).await.unwrap();
        assert_eq!(load_all_memories(&pool).await.unwrap().len(), 0);
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_insert_memory(pool: PgPool) {
        let emb = dummy_embedding();
        let id = insert_memory(&pool, "test summary", 0.5, &emb, 1).await.unwrap();
        assert!(id > 0);

        let mems = load_all_memories(&pool).await.unwrap();
        assert_eq!(mems.len(), 1);
        assert_eq!(mems[0].summary, "test summary");
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_mark_messages_consolidated(pool: PgPool) {
        insert_message(&pool, "user", "hello").await.unwrap();
        insert_message(&pool, "assistant", "hi").await.unwrap();

        assert_eq!(count_unconsolidated(&pool).await.unwrap(), 2);
        let ids: Vec<i64> = sqlx::query_as("SELECT id FROM message WHERE NOT consolidated")
            .fetch_all(&pool)
            .await
            .unwrap()
            .into_iter()
            .map(|(id,): (i64,)| id)
            .collect();
        mark_messages_consolidated(&pool, &ids).await.unwrap();
        assert_eq!(count_unconsolidated(&pool).await.unwrap(), 0);
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_mark_messages_consolidated_empty(pool: PgPool) {
        mark_messages_consolidated(&pool, &[]).await.unwrap();
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_insert_profile(pool: PgPool) {
        insert_profile(&pool, "user likes cats", 10).await.unwrap();

        let profile = get_latest_profile(&pool).await.unwrap().unwrap();
        assert_eq!(profile.version, 1);
        assert_eq!(profile.body, "user likes cats");
        assert_eq!(profile.update_cursor, 10);

        insert_profile(&pool, "updated profile", 20).await.unwrap();
        let profile = get_latest_profile(&pool).await.unwrap().unwrap();
        assert_eq!(profile.version, 2);
        assert_eq!(profile.update_cursor, 20);
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_degrade_memory_summary_only_preserves_embedding(pool: PgPool) {
        let original_embedding = {
            let mut v = vec![0.0f32; 4096];
            v[0] = 1.0;
            v[3] = 0.5;
            pgvector::Vector::from(v)
        };
        sqlx::query(
            "INSERT INTO memory (summary, importance, resolution, embedding, created_turn) \
             VALUES ($1, $2, 0, $3, $4)",
        )
        .bind("original summary")
        .bind(0.5)
        .bind(&original_embedding)
        .bind(1i64)
        .execute(&pool)
        .await
        .unwrap();

        let id: (i64,) = sqlx::query_as("SELECT id FROM memory WHERE summary = $1")
            .bind("original summary")
            .fetch_one(&pool)
            .await
            .unwrap();

        degrade_memory_summary_only(&pool, id.0, "vague memory").await.unwrap();

        let mems = load_all_memories(&pool).await.unwrap();
        assert_eq!(mems.len(), 1);
        assert_eq!(mems[0].summary, "vague memory");
        assert_eq!(mems[0].resolution, 1);
        // Embedding must be preserved exactly (not re-generated from vague text).
        let stored: Vec<f32> = mems[0].embedding.clone().into();
        let original: Vec<f32> = original_embedding.clone().into();
        assert_eq!(stored, original);
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn test_reactivate_memory(pool: PgPool) {
        let old_embedding = {
            let mut v = vec![0.0f32; 4096];
            v[0] = 0.1;
            v[1] = 0.2;
            v[2] = 0.3;
            v[3] = 0.4;
            pgvector::Vector::from(v)
        };
        let new_embedding = {
            let mut v = vec![0.0f32; 4096];
            v[0] = 0.9;
            v[1] = 0.8;
            v[2] = 0.7;
            v[3] = 0.6;
            pgvector::Vector::from(v)
        };
        sqlx::query(
            "INSERT INTO memory (summary, importance, resolution, embedding, created_turn) \
             VALUES ($1, $2, 1, $3, $4)",
        )
        .bind("old vague memory")
        .bind(0.15)
        .bind(&old_embedding)
        .bind(5i64)
        .execute(&pool)
        .await
        .unwrap();

        let id: (i64,) = sqlx::query_as("SELECT id FROM memory WHERE summary = $1")
            .bind("old vague memory")
            .fetch_one(&pool)
            .await
            .unwrap();

        reactivate_memory(&pool, id.0, "fresh summary", 0.5, &new_embedding, 20)
            .await
            .unwrap();

        let mems = load_all_memories(&pool).await.unwrap();
        assert_eq!(mems.len(), 1);
        assert_eq!(mems[0].summary, "fresh summary");
        assert!((mems[0].importance - 0.5).abs() < 1e-6);
        assert_eq!(mems[0].resolution, 0);
        let stored: Vec<f32> = mems[0].embedding.clone().into();
        let expected: Vec<f32> = new_embedding.clone().into();
        assert_eq!(stored, expected);
        assert_eq!(mems[0].created_turn, 20);
    }
}
