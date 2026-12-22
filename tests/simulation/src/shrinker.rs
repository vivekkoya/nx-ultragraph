/// Deterministic delta-debugging shrinker (ddmin algorithm):
/// Reduces a failing simulation action trace of N steps into a minimal reproducing subset
/// that still triggers the exact predicate failure.
pub fn ddmin_shrink<T: Clone, F>(trace: &[T], mut fails: F) -> Vec<T>
where
    F: FnMut(&[T]) -> bool,
{
    assert!(fails(trace), "Initial trace must fail predicate before shrinking");
    let mut current = trace.to_vec();
    let mut granularity = 2usize;

    while current.len() >= 2 {
        let chunk_size = (current.len() + granularity - 1) / granularity;
        let mut reduced = false;

        // 1. Try each individual chunk alone
        for start in (0..current.len()).step_by(chunk_size) {
            let end = (start + chunk_size).min(current.len());
            let candidate = &current[start..end];
            if candidate.len() < current.len() && fails(candidate) {
                current = candidate.to_vec();
                granularity = 2;
                reduced = true;
                break;
            }
        }
        if reduced {
            continue;
        }

        // 2. Try complements (removing one chunk at a time)
        for start in (0..current.len()).step_by(chunk_size) {
            let end = (start + chunk_size).min(current.len());
            let mut complement = Vec::with_capacity(current.len() - (end - start));
            complement.extend_from_slice(&current[..start]);
            complement.extend_from_slice(&current[end..]);
            if !complement.is_empty() && fails(&complement) {
                current = complement;
                granularity = (granularity - 1).max(2);
                reduced = true;
                break;
            }
        }
        if reduced {
            continue;
        }

        if granularity >= current.len() {
            break;
        }
        granularity = (granularity * 2).min(current.len());
    }

    current
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shrinks_large_trace_to_minimal_pair() {
        let trace: Vec<u32> = (0..100).collect();
        let minimal = ddmin_shrink(&trace, |sub| sub.contains(&17) && sub.contains(&83));
        assert_eq!(minimal, vec![17, 83]);
    }
}
