//! Cosine similarity and top-K memory retrieval.
//!
//! These are pure functions with no I/O or side effects.

/// Compute the cosine similarity between two vectors.
///
/// Returns `0.0` when:
/// - The vectors have different lengths.
/// - Either vector is empty.
/// - Either vector has zero magnitude (all elements are zero).
#[allow(dead_code)]
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() || b.is_empty() {
        return 0.0;
    }

    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }

    dot / (norm_a * norm_b)
}

/// Select the top-K memories by cosine similarity to `query`, excluding
/// those below `threshold`.
///
/// When `threshold` is `0.0`, behaviour is identical to [`top_k`].
/// Returns a vector of `(memory_id, similarity)` sorted by descending
/// similarity, limited to `k` entries.
#[allow(dead_code)]
#[must_use]
pub fn top_k_with_threshold(
    query: &[f32],
    memories: &[(i64, Vec<f32>)],
    k: usize,
    threshold: f64,
) -> Vec<(i64, f32)> {
    let mut scores: Vec<(i64, f32)> = memories
        .iter()
        .map(|(id, embedding)| {
            let sim = cosine_similarity(query, embedding);
            (*id, sim)
        })
        .filter(|(_, sim)| threshold <= 0.0 || (*sim as f64) >= threshold)
        .collect();

    // Sort descending by similarity. Use `partial_cmp` with an `Equal`
    // fallback since f32 does not implement `Ord`.
    scores.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    scores.truncate(k);
    scores
}

/// Select the top-K memories by cosine similarity to `query`.
///
/// Memories whose embedding dimension does not match `query` receive a
/// similarity of `0.0` but remain eligible when `k` exceeds the count of
/// valid memories.
///
/// Returns a vector of `(memory_id, similarity)` sorted by descending
/// similarity, limited to `k` entries.
#[allow(dead_code)]
#[must_use]
pub fn top_k(
    query: &[f32],
    memories: &[(i64, Vec<f32>)],
    k: usize,
) -> Vec<(i64, f32)> {
    top_k_with_threshold(query, memories, k, 0.0)
}

/// Find the best-matching existing memory for a new embedding.
///
/// Returns `(memory_id, similarity)` of the best match if its similarity
/// equals or exceeds `threshold`; otherwise `None`.
#[must_use]
pub fn find_merge_candidate(
    new_embedding: &[f32],
    existing: &[(i64, Vec<f32>)],
    threshold: f64,
) -> Option<(i64, f32)> {
    existing
        .iter()
        .map(|(id, embedding)| {
            let sim = cosine_similarity(new_embedding, embedding);
            (*id, sim)
        })
        .filter(|(_, sim)| (*sim as f64) >= threshold)
        .max_by(|a, b| {
            a.1.partial_cmp(&b.1)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cosine_similarity_identical() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        let sim = cosine_similarity(&a, &b);
        assert!((sim - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_similarity_orthogonal() {
        let a = vec![1.0, 0.0];
        let b = vec![0.0, 1.0];
        let sim = cosine_similarity(&a, &b);
        assert!((sim - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_similarity_dimension_mismatch() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0];
        assert_eq!(cosine_similarity(&a, &b), 0.0);
    }

    #[test]
    fn test_cosine_similarity_zero_vector() {
        let a = vec![0.0, 0.0, 0.0];
        let b = vec![1.0, 2.0, 3.0];
        assert_eq!(cosine_similarity(&a, &b), 0.0);
    }

    // -----------------------------------------------------------------------
    // top_k tests
    // -----------------------------------------------------------------------

    /// Normal case: 5 memories, k=3, verify correct top 3 in descending order.
    #[test]
    fn test_top_k_normal() {
        let query = vec![1.0, 0.0];
        let memories = vec![
            (1, vec![1.0, 0.0]),   // sim = 1.0
            (2, vec![0.0, 1.0]),   // sim = 0.0
            (3, vec![0.707, 0.707]), // sim ≈ 0.707
            (4, vec![-1.0, 0.0]),  // sim = -1.0
            (5, vec![0.5, 0.5]),   // sim ≈ 0.707 (same as 3 in magnitude)
        ];

        let result = top_k(&query, &memories, 3);
        assert_eq!(result.len(), 3);
        // First should be id 1 with sim ≈ 1.0
        assert_eq!(result[0].0, 1);
        assert!((result[0].1 - 1.0).abs() < 1e-4);
        // Last of top-3 should have higher sim than the rest
        assert!(result[0].1 >= result[1].1);
        assert!(result[1].1 >= result[2].1);
    }

    /// Some memories have wrong dimension → they get similarity 0 but still
    /// appear if k is larger than valid matches.
    #[test]
    fn test_top_k_dimension_mismatch() {
        let query = vec![1.0, 0.0];
        let memories = vec![
            (1, vec![1.0, 0.0]),     // valid, sim = 1.0
            (2, vec![0.0, 1.0]),     // valid, sim = 0.0
            (3, vec![0.5, 0.5]),     // valid, sim ≈ 0.707
            (4, vec![1.0, 2.0, 3.0]), // mismatch, sim = 0
            (5, vec![1.0]),           // mismatch, sim = 0
        ];

        let result = top_k(&query, &memories, 5);
        assert_eq!(result.len(), 5);
        // All should be present; ids 4 and 5 have sim = 0.0
        let ids: Vec<i64> = result.iter().map(|(id, _)| *id).collect();
        assert!(ids.contains(&4));
        assert!(ids.contains(&5));

        // First should be id 1 (sim ≈ 1.0), second should be id 3 (sim ≈ 0.707)
        assert_eq!(result[0].0, 1);
        assert_eq!(result[1].0, 3);
        // Mismatched entries should have 0.0
        let mis_4 = result.iter().find(|(id, _)| *id == 4).unwrap();
        let mis_5 = result.iter().find(|(id, _)| *id == 5).unwrap();
        assert!((mis_4.1 - 0.0).abs() < 1e-6);
        assert!((mis_5.1 - 0.0).abs() < 1e-6);
    }

    /// k is larger than the number of memories → return all sorted.
    #[test]
    fn test_top_k_k_greater_than_count() {
        let query = vec![1.0, 0.0];
        let memories = vec![
            (1, vec![0.0, 1.0]),   // sim = 0.0
            (2, vec![1.0, 0.0]),   // sim = 1.0
            (3, vec![-1.0, 0.0]),  // sim = -1.0
        ];

        let result = top_k(&query, &memories, 10);
        assert_eq!(result.len(), 3);
        // Sorted descending: id 2 (1.0), id 1 (0.0), id 3 (-1.0)
        assert_eq!(result[0].0, 2);
        assert_eq!(result[1].0, 1);
        assert_eq!(result[2].0, 3);
    }

    // -----------------------------------------------------------------------
    // top_k_with_threshold tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_top_k_with_threshold_filters_negative() {
        let query = vec![1.0, 0.0];
        let memories = vec![
            (1, vec![1.0, 0.0]),   // sim = 1.0
            (2, vec![-1.0, 0.0]),  // sim = -1.0
            (3, vec![0.0, 1.0]),   // sim = 0.0
        ];
        // threshold 0.0 → same as top_k (all returned, sorted)
        let result = top_k_with_threshold(&query, &memories, 10, 0.0);
        assert_eq!(result.len(), 3);
        // threshold 0.5 → only sim >= 0.5 passes
        let result = top_k_with_threshold(&query, &memories, 10, 0.5);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].0, 1);
    }

    #[test]
    fn test_top_k_with_threshold_exact_boundary() {
        let query = vec![1.0, 0.0];
        let memories = vec![
            (1, vec![1.0, 0.0]),     // sim = 1.0
            (3, vec![0.707, 0.707]), // sim ≈ 0.707
        ];
        // threshold = 0.707 → both pass (>=)
        let result = top_k_with_threshold(&query, &memories, 10, 0.707);
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].0, 1); // sim = 1.0 > 0.707
        assert_eq!(result[1].0, 3); // sim ≈ 0.707 >= 0.707
    }

    #[test]
    fn test_top_k_with_threshold_filters_all() {
        let query = vec![1.0, 0.0];
        let memories = vec![
            (1, vec![-1.0, 0.0]),  // sim = -1.0
            (2, vec![0.0, 1.0]),   // sim = 0.0
        ];
        // threshold 0.5 → nothing passes
        let result = top_k_with_threshold(&query, &memories, 10, 0.5);
        assert!(result.is_empty());
    }

    // -----------------------------------------------------------------------
    // find_merge_candidate tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_find_merge_candidate_no_match() {
        let new = vec![1.0, 0.0, 0.0];
        let existing = vec![
            (1, vec![0.0, 1.0, 0.0]), // sim = 0.0
            (2, vec![0.0, 0.0, 1.0]), // sim = 0.0
        ];
        let result = find_merge_candidate(&new, &existing, 0.85);
        assert!(result.is_none());
    }

    #[test]
    fn test_find_merge_candidate_exact_match() {
        let new = vec![1.0, 0.0, 0.0];
        let existing = vec![
            (1, vec![1.0, 0.0, 0.0]), // sim = 1.0
        ];
        let result = find_merge_candidate(&new, &existing, 0.85);
        assert_eq!(result, Some((1, 1.0)));
    }

    #[test]
    fn test_find_merge_candidate_partial_match() {
        let new = vec![1.0, 0.0, 0.0];
        let existing = vec![
            (1, vec![0.0, 1.0, 0.0]),   // sim = 0.0
            (2, vec![0.9, 0.1, 0.0]),   // sim ≈ 0.995
        ];
        let result = find_merge_candidate(&new, &existing, 0.85);
        assert_eq!(result.map(|r| r.0), Some(2));
        let sim = result.unwrap().1;
        assert!(sim >= 0.85);
    }

    #[test]
    fn test_find_merge_candidate_threshold_boundary() {
        let new = vec![1.0, 0.0, 0.0];
        let existing = vec![
            (1, vec![0.85, 0.526, 0.0]), // sim = 0.85
        ];
        // threshold = 0.85 → passes (>=)
        let result = find_merge_candidate(&new, &existing, 0.85);
        assert!(result.is_some());
        assert_eq!(result.unwrap().0, 1);

        // threshold = 0.851 → fails
        let result = find_merge_candidate(&new, &existing, 0.851);
        assert!(result.is_none());
    }
}
