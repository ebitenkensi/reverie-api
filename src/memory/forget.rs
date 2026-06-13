//! Forget cascade classification logic (§7.7, FR-4.3).
//!
//! These are pure functions with no I/O. The actual DB updates are applied
//! separately in the maintenance module.

use crate::memory::store::MemoryRow;

/// Whether a memory should have its importance decayed.
///
/// A memory decays when `current_turn - created_turn > decay_after_turns`.
/// (The threshold is exclusive: exactly at the threshold, no decay yet.)
#[allow(dead_code)]
#[must_use]
pub fn should_decay(memory: &MemoryRow, current_turn: i64, decay_after_turns: u32) -> bool {
    memory.created_turn + (decay_after_turns as i64) < current_turn
}

/// Whether a memory should be degraded (obfuscated).
///
/// A memory degrades when `importance < degrade_threshold AND resolution == 0`.
#[allow(dead_code)]
#[must_use]
pub fn should_degrade(memory: &MemoryRow, degrade_threshold: f64) -> bool {
    memory.importance < degrade_threshold && memory.resolution == 0
}

/// Whether a memory should be deleted.
///
/// A memory is deleted when `importance < min_importance AND
/// current_turn - created_turn > delete_grace_turns`.
#[allow(dead_code)]
#[must_use]
pub fn should_delete(
    memory: &MemoryRow,
    current_turn: i64,
    min_importance: f64,
    delete_grace_turns: u32,
) -> bool {
    memory.importance < min_importance
        && memory.created_turn + (delete_grace_turns as i64) < current_turn
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper to construct a minimal MemoryRow for testing.
    fn make_memory(
        id: i64,
        importance: f64,
        resolution: i32,
        created_turn: i64,
    ) -> MemoryRow {
        MemoryRow {
            id,
            summary: String::new(),
            importance,
            resolution,
            embedding: pgvector::Vector::from(vec![0.0f32; 4096]),
            created_turn,
        }
    }

    // -----------------------------------------------------------------------
    // should_decay boundary-value tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_should_decay_below_threshold() {
        // created_turn=10, current_turn=59, decay_after=50
        // 10 + 50 = 60, and 60 < 59 is false → no decay
        let mem = make_memory(1, 0.5, 0, 10);
        assert!(!should_decay(&mem, 59, 50));
    }

    #[test]
    fn test_should_decay_at_threshold() {
        // created_turn=10, current_turn=60, decay_after=50
        // 10 + 50 = 60, and 60 < 60 is false → no decay (boundary)
        let mem = make_memory(1, 0.5, 0, 10);
        assert!(!should_decay(&mem, 60, 50));
    }

    #[test]
    fn test_should_decay_above_threshold() {
        // created_turn=10, current_turn=61, decay_after=50
        // 10 + 50 = 60, and 60 < 61 is true → decay
        let mem = make_memory(1, 0.5, 0, 10);
        assert!(should_decay(&mem, 61, 50));
    }

    // -----------------------------------------------------------------------
    // should_degrade boundary-value tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_should_degrade_below_threshold_resolution_zero() {
        // importance=0.2, threshold=0.3, resolution=0 → degrade
        let mem = make_memory(1, 0.2, 0, 1);
        assert!(should_degrade(&mem, 0.3));
    }

    #[test]
    fn test_should_degrade_at_threshold_resolution_zero() {
        // importance=0.3, threshold=0.3, resolution=0 → no (strict less-than)
        let mem = make_memory(1, 0.3, 0, 1);
        assert!(!should_degrade(&mem, 0.3));
    }

    #[test]
    fn test_should_degrade_resolution_one() {
        // importance=0.1, threshold=0.3, resolution=1 → no (already degraded)
        let mem = make_memory(1, 0.1, 1, 1);
        assert!(!should_degrade(&mem, 0.3));
    }

    // -----------------------------------------------------------------------
    // should_delete boundary-value tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_should_delete_below_threshold_before_grace() {
        // importance=0.05, current=50, created=1, min=0.1, grace=200
        // importance < min (true) AND 1 + 200 = 201 < 50 (false) → no delete
        let mem = make_memory(1, 0.05, 0, 1);
        assert!(!should_delete(&mem, 50, 0.1, 200));
    }

    #[test]
    fn test_should_delete_below_threshold_after_grace() {
        // importance=0.05, current=250, created=1, min=0.1, grace=200
        // importance < min (true) AND 1 + 200 = 201 < 250 (true) → delete
        let mem = make_memory(1, 0.05, 0, 1);
        assert!(should_delete(&mem, 250, 0.1, 200));
    }

    #[test]
    fn test_should_delete_above_min_importance() {
        // importance=0.5, current=250, created=1, min=0.1, grace=200
        // importance < min (false) → no delete (short-circuit)
        let mem = make_memory(1, 0.5, 0, 1);
        assert!(!should_delete(&mem, 250, 0.1, 200));
    }
}
