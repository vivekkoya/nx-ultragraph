use hyper_dst::shrinker::ddmin_shrink;
use hyper_dst::whopper::{run_whopper_seed, WhopperMode};

#[test]
fn dst_bit_exact_deterministic_reproducibility() {
    let r1 = run_whopper_seed(777, WhopperMode::Chaos).expect("seed 777 first run");
    let r2 = run_whopper_seed(777, WhopperMode::Chaos).expect("seed 777 second run");
    assert_eq!(r1.steps_executed, r2.steps_executed);
    assert_eq!(r1.compactions_completed, r2.compactions_completed);
    assert_eq!(r1.crashes_recovered, r2.crashes_recovered);
    assert_eq!(r1.faults_injected, r2.faults_injected);
    assert!(r1.canonical_digest_verified);
}

#[test]
fn dst_chaos_and_scale_growth_non_vacuous_fault_saturation() {
    let mut total_faults = 0u64;
    let mut total_crashes = 0u64;
    let mut total_compactions = 0u64;

    for seed in 100..115 {
        let rep = run_whopper_seed(seed, WhopperMode::Chaos).expect("chaos seed must pass");
        assert!(rep.canonical_digest_verified);
        total_faults += rep.faults_injected;
        total_crashes += rep.crashes_recovered;
        total_compactions += rep.compactions_completed;
    }

    for seed in 200..208 {
        let rep = run_whopper_seed(seed, WhopperMode::ScaleGrowth)
            .expect("scale-growth seed must pass");
        assert!(rep.canonical_digest_verified);
        total_faults += rep.faults_injected;
        total_crashes += rep.crashes_recovered;
        total_compactions += rep.compactions_completed;
    }

    // Liveness / non-vacuity assertions (Antithesis `assert_sometimes!` equivalent)
    assert!(total_faults > 0, "Chaos/ScaleGrowth suite must inject real NVMe faults");
    assert!(total_crashes > 0, "Suite must exercise power-loss crash recovery");
    assert!(total_compactions > 0, "Suite must exercise 2D-grid compaction");
}

#[test]
fn ddmin_shrinker_reduces_order_dependent_bug_trace() {
    let trace: Vec<u32> = (0..120).collect();
    // Bug only triggers if event 9 precedes event 45 which precedes event 103
    let minimal = ddmin_shrink(&trace, |sub| {
        let p9 = sub.iter().position(|&x| x == 9);
        let p45 = sub.iter().position(|&x| x == 45);
        let p103 = sub.iter().position(|&x| x == 103);
        matches!((p9, p45, p103), (Some(a), Some(b), Some(c)) if a < b && b < c)
    });
    assert_eq!(minimal, vec![9, 45, 103]);
}


#[test]
fn vopr_fault_injection_verifies_lsm_tiered_and_vmcache_recovery() {
    use std::sync::atomic::Ordering;
    use std::sync::Arc;
    use hyper_dst::vopr_storage::{SimulatedNvmeDevice, VoprFaultConfig};
    use hyper_engine::lsm_tiers::{LsmTierConfig, LsmTieredEngine};
    use hyper_engine::tile_format::{
        pack_aligned_tile_with_codec, DecodedEdge, TileCodec, TileDescriptor, ALIGNMENT,
    };
    use hyper_engine::vmcache::VmCachePool;
    use hyper_engine::BlockDevice;

    let prim = Arc::new(SimulatedNvmeDevice::new(
        0,
        2 * 1024 * 1024,
        12345,
        VoprFaultConfig {
            unfsynced_drop_prob: 0.0,
            torn_write_prob: 0.0,
            misdirected_write_prob: 0.0,
            bit_rot_read_prob: 0.45,
            phantom_write_prob: 0.0,
            io_error_prob: 0.25,
        },
    ));
    let mirr = Arc::new(SimulatedNvmeDevice::new(
        1,
        2 * 1024 * 1024,
        67890,
        VoprFaultConfig::fault_free(),
    ));

    // Disable faults during initial ingestion writes so all batches commit cleanly
    prim.set_faults_enabled(false);

    let eng = LsmTieredEngine::new(
        prim.clone(),
        mirr.clone(),
        LsmTierConfig {
            num_vertices: 128,
            num_partitions: 2,
            l0_flush_threshold: 16,
            l1_compact_threshold: 48,
            l2_compact_threshold: 128,
            cold_codec: TileCodec::EliasFanoUnweighted,
        },
    );

    let mut truth = std::collections::BTreeMap::new();
    for b in 0..4u64 {
        let mut adds = Vec::new();
        for j in 0..18u64 {
            let u = (b * 18 + j) % 120;
            let v = (u + 5) % 120;
            adds.push((u, v, 1.0f32));
            truth.insert((u, v), 1.0f32);
        }
        eng.insert_batch(&adds, &[]).unwrap();
    }
    eng.flush_l0_to_l1().unwrap();

    // Enable hostile VOPR read bit-rot + EIO faults and verify transparent mirror recovery
    prim.set_faults_enabled(true);
    for _ in 0..5 {
        let (obs, _) = eng.materialize_all().unwrap();
        assert_eq!(obs, truth);
    }

    // Write a standalone Elias-Fano tile for VmCachePool fault-failover stress
    prim.set_faults_enabled(false);
    let block = pack_aligned_tile_with_codec(
        9,
        0,
        0,
        1,
        vec![DecodedEdge { src_local: 3, dst_local: 7, weight: 1.0 }],
        TileCodec::EliasFanoUnweighted,
    );
    let offset = (2 * 1024 * 1024 - ALIGNMENT) as u64;
    prim.pwrite_aligned(offset, &block).unwrap();
    mirr.pwrite_aligned(offset, &block).unwrap();
    prim.fsync().unwrap();
    mirr.fsync().unwrap();
    prim.set_faults_enabled(true);

    let desc = TileDescriptor {
        tile_id: 9,
        row_part: 0,
        col_part: 0,
        device_id: 0,
        flags: TileCodec::EliasFanoUnweighted as u16,
        byte_offset: offset,
        byte_len: ALIGNMENT as u32,
        edge_count: 1,
        epoch: 1,
    };
    for _ in 0..20 {
        let cache = VmCachePool::new(4);
        let tile = cache.get_or_load_tile(&desc, prim.as_ref(), mirr.as_ref()).unwrap();
        assert_eq!(tile.edges[0].src_local, 3);
        assert_eq!(tile.edges[0].dst_local, 7);
    }
    assert!(
        prim.faults_injected.load(Ordering::Relaxed) > 0,
        "Expected VOPR primary device to inject bit-rot / EIO faults"
    );
}
