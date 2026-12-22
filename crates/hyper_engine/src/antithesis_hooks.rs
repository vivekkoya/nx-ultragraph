use serde_json::json;

/// Production instrumentation hooks for Antithesis immutable hypervisor deterministic exploration.
/// Compiles cleanly with or without `--features antithesis`.
pub fn verify_compaction_commit(
    prev_epoch: u64,
    next_epoch: u64,
    pre_edges: u64,
    post_edges: u64,
    recovered_from_torn_write: bool,
    hub_sharded: bool,
) {
    #[cfg(feature = "antithesis")]
    {
        antithesis_sdk::assert_always!(
            next_epoch == prev_epoch + 1,
            "MVCC epoch strictly monotonic across compaction",
            &json!({ "prev_epoch": prev_epoch, "next_epoch": next_epoch })
        );
        antithesis_sdk::assert_always!(
            post_edges == pre_edges,
            "2D-grid compaction preserves exact logical edge cardinality",
            &json!({ "pre_edges": pre_edges, "post_edges": post_edges })
        );
        antithesis_sdk::assert_sometimes!(
            recovered_from_torn_write,
            "Engine exercised torn-write WAL recovery during hypervisor power-loss",
            &json!({ "epoch": next_epoch })
        );
        antithesis_sdk::assert_sometimes!(
            hub_sharded,
            "Power-law high-degree hub triggered horizontal tile sharding",
            &json!({ "epoch": next_epoch })
        );
        antithesis_sdk::assert_reachable!(
            "2D-grid compaction manifest swap completed",
            &json!({ "epoch": next_epoch })
        );
    }

    #[cfg(not(feature = "antithesis"))]
    {
        let _ = (recovered_from_torn_write, hub_sharded, json!({}));
        assert_eq!(
            next_epoch,
            prev_epoch + 1,
            "MVCC epoch invariant violated: {prev_epoch} -> {next_epoch}"
        );
        assert_eq!(
            post_edges, pre_edges,
            "Compaction cardinality invariant violated: {pre_edges} -> {post_edges}"
        );
    }
}

pub fn flag_impossible_corruption(tile_id: u32, expected_digest: [u8; 32], actual_digest: [u8; 32]) {
    #[cfg(feature = "antithesis")]
    {
        antithesis_sdk::assert_unreachable!(
            "Silent tile corruption bypassed BLAKE3 verification gate",
            &json!({
                "tile_id": tile_id,
                "expected": format!("{expected_digest:02x?}"),
                "actual": format!("{actual_digest:02x?}")
            })
        );
    }

    #[cfg(not(feature = "antithesis"))]
    {
        panic!(
            "Impossible corruption on tile {tile_id}: expected {expected_digest:02x?}, got {actual_digest:02x?}"
        );
    }
}
