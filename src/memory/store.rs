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
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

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
}