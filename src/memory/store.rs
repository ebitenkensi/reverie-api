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
}