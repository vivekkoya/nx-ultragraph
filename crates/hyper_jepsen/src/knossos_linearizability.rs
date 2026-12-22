//! Native Knossos-style Wing-Gong linearizability checker for monotonic MVCC epoch register.

#[derive(Clone, Debug)]
pub enum EpochOp {
    Read { observed: u64 },
    Commit { new_epoch: u64 },
}

#[derive(Clone, Debug)]
pub struct CompletedOp {
    pub id: usize,
    pub invoke_ns: u64,
    pub complete_ns: u64,
    pub op: EpochOp,
}

/// Verifies whether a concurrent history of MVCC epoch reads and commits is strictly
/// linearizable with respect to a monotonically incrementing register starting at `initial_epoch`.
pub fn check_epoch_linearizable(initial_epoch: u64, ops: &[CompletedOp]) -> bool {
    let mut used = vec![false; ops.len()];
    backtrack(initial_epoch, ops, &mut used, 0)
}

fn backtrack(state: u64, ops: &[CompletedOp], used: &mut [bool], count: usize) -> bool {
    if count == ops.len() {
        return true;
    }

    // Minimal completion time among all remaining operations defines the set of minimal
    // elements in the real-time partial order (Wing-Gong pruning rule).
    let min_complete = ops
        .iter()
        .enumerate()
        .filter(|&(i, _)| !used[i])
        .map(|(_, o)| o.complete_ns)
        .min()
        .unwrap();

    for (i, item) in ops.iter().enumerate() {
        if used[i] || item.invoke_ns > min_complete {
            continue;
        }
        let next_state = match item.op {
            EpochOp::Read { observed } if observed == state => Some(state),
            EpochOp::Commit { new_epoch } if new_epoch == state + 1 => Some(new_epoch),
            _ => None,
        };
        if let Some(ns) = next_state {
            used[i] = true;
            if backtrack(ns, ops, used, count + 1) {
                return true;
            }
            used[i] = false;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_concurrent_linearizable_history() {
        let ops = vec![
            CompletedOp { id: 0, invoke_ns: 0, complete_ns: 10, op: EpochOp::Commit { new_epoch: 1 } },
            CompletedOp { id: 1, invoke_ns: 5, complete_ns: 15, op: EpochOp::Read { observed: 1 } },
            CompletedOp { id: 2, invoke_ns: 2, complete_ns: 12, op: EpochOp::Read { observed: 0 } },
        ];
        assert!(check_epoch_linearizable(0, &ops));
    }

    #[test]
    fn rejects_stale_read_after_commit_completion() {
        let ops = vec![
            CompletedOp { id: 0, invoke_ns: 0, complete_ns: 10, op: EpochOp::Commit { new_epoch: 1 } },
            CompletedOp { id: 1, invoke_ns: 11, complete_ns: 20, op: EpochOp::Read { observed: 0 } },
        ];
        assert!(!check_epoch_linearizable(0, &ops));
    }
}
