use hyper_jepsen::history::{ElleAnomaly, ElleListAppendChecker, EventType, GraphOp, HistoryEvent};
use hyper_jepsen::knossos_linearizability::{check_epoch_linearizable, CompletedOp, EpochOp};

#[test]
fn elle_accepts_strictly_serializable_append_history() {
    let history = vec![
        HistoryEvent { index: 0, time_ns: 1, process: 0, event_type: EventType::Invoke, op: GraphOp::AppendEdge { u: 1, v: 2, op_tag: 10 } },
        HistoryEvent { index: 1, time_ns: 2, process: 0, event_type: EventType::Ok, op: GraphOp::AppendEdge { u: 1, v: 2, op_tag: 10 } },
        HistoryEvent { index: 2, time_ns: 3, process: 1, event_type: EventType::Ok, op: GraphOp::ReadAdj { u: 1, observed: Some(vec![10]) } },
        HistoryEvent { index: 3, time_ns: 4, process: 0, event_type: EventType::Ok, op: GraphOp::AppendEdge { u: 1, v: 3, op_tag: 20 } },
        HistoryEvent { index: 4, time_ns: 5, process: 1, event_type: EventType::Ok, op: GraphOp::ReadAdj { u: 1, observed: Some(vec![10, 20]) } },
    ];
    assert!(ElleListAppendChecker::check(&history).is_ok());

    let edn = ElleListAppendChecker::export_edn(&history);
    assert!(edn.contains(":append 1 10"));
    assert!(edn.contains(":r 1 [10 20]"));
}

#[test]
fn elle_detects_g1a_aborted_read_anomaly() {
    let history = vec![
        HistoryEvent { index: 0, time_ns: 1, process: 0, event_type: EventType::Fail, op: GraphOp::AppendEdge { u: 1, v: 2, op_tag: 99 } },
        HistoryEvent { index: 1, time_ns: 2, process: 1, event_type: EventType::Ok, op: GraphOp::ReadAdj { u: 1, observed: Some(vec![99]) } },
    ];
    let err = ElleListAppendChecker::check(&history).unwrap_err();
    assert!(err.contains(&ElleAnomaly::G1aAbortedRead { reader_idx: 1, aborted_tag: 99 }));
}

#[test]
fn elle_detects_incompatible_prefix_and_ww_cycle() {
    let history = vec![
        HistoryEvent { index: 0, time_ns: 1, process: 0, event_type: EventType::Ok, op: GraphOp::AppendEdge { u: 5, v: 1, op_tag: 1 } },
        HistoryEvent { index: 1, time_ns: 2, process: 1, event_type: EventType::Ok, op: GraphOp::AppendEdge { u: 5, v: 2, op_tag: 2 } },
        // Reader A observes [1, 2], Reader B observes [2, 1] -> WW cycle + incompatible prefix!
        HistoryEvent { index: 2, time_ns: 3, process: 2, event_type: EventType::Ok, op: GraphOp::ReadAdj { u: 5, observed: Some(vec![1, 2]) } },
        HistoryEvent { index: 3, time_ns: 4, process: 3, event_type: EventType::Ok, op: GraphOp::ReadAdj { u: 5, observed: Some(vec![2, 1]) } },
    ];
    let err = ElleListAppendChecker::check(&history).unwrap_err();
    assert!(
        err.iter().any(|a| matches!(a, ElleAnomaly::IncompatiblePrefix { vertex: 5, .. })),
        "Expected IncompatiblePrefix anomaly, got {err:?}"
    );
    assert!(
        err.iter().any(|a| matches!(a, ElleAnomaly::DependencyCycle { .. })),
        "Expected DependencyCycle anomaly, got {err:?}"
    );
}

#[test]
fn knossos_linearizability_kills_boundary_mutants() {
    // Concurrent overlapping commits 1 -> 2 with valid reads 0, 1, 2
    let valid_ops = vec![
        CompletedOp { id: 0, invoke_ns: 0, complete_ns: 10, op: EpochOp::Commit { new_epoch: 1 } },
        CompletedOp { id: 1, invoke_ns: 5, complete_ns: 20, op: EpochOp::Commit { new_epoch: 2 } },
        CompletedOp { id: 2, invoke_ns: 2, complete_ns: 8, op: EpochOp::Read { observed: 0 } },
        CompletedOp { id: 3, invoke_ns: 6, complete_ns: 18, op: EpochOp::Read { observed: 1 } },
        CompletedOp { id: 4, invoke_ns: 15, complete_ns: 25, op: EpochOp::Read { observed: 2 } },
    ];
    assert!(check_epoch_linearizable(0, &valid_ops));

    // Skipped epoch (0 -> 2 directly without 1) must be rejected
    let gap_ops = vec![
        CompletedOp { id: 0, invoke_ns: 0, complete_ns: 10, op: EpochOp::Commit { new_epoch: 2 } },
    ];
    assert!(!check_epoch_linearizable(0, &gap_ops));

    // Real-time violation: read starts strictly after commit completes but observes old epoch
    let stale_ops = vec![
        CompletedOp { id: 0, invoke_ns: 0, complete_ns: 10, op: EpochOp::Commit { new_epoch: 1 } },
        CompletedOp { id: 1, invoke_ns: 11, complete_ns: 15, op: EpochOp::Read { observed: 0 } },
    ];
    assert!(!check_epoch_linearizable(0, &stale_ops));
}
