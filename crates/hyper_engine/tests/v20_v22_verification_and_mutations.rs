use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;

use hyper_engine::cxl_slab::{MemoryTier, TieredCsrSlab};
use hyper_engine::elastic_hash::{ElasticTableError, StaticElasticHashTable, EMPTY_KEY};
use hyper_engine::formal_model::{
    verify_lsm_tiered_cow_exhaustively, verify_vmcache_olc_exhaustively,
};
use hyper_engine::lsm_tiers::{resolve_edge_across_tiers, LsmTierConfig, LsmTieredEngine};
use hyper_engine::radix_sort_index::{optimize_sort_fanouts, SortError, StaticSortRadixPool};
use hyper_engine::storage_trait::{BlockDevice, InMemoryBlockDevice};
use hyper_engine::succinct_codec::{community_reorder_vertices, EliasFanoCodec};
use hyper_engine::tile_format::{
    pack_aligned_tile_with_codec, unpack_and_verify_tile, DecodedEdge, StreamVByteCodec,
    TileCodec, TileDescriptor, TileFormatError, ALIGNMENT, TILE_HEADER_SIZE,
};
use hyper_engine::vmcache::{AutonomousCommitLog, OlcVersionLock, VmCachePool};

struct ToggleFaultDevice {
    inner: InMemoryBlockDevice,
    corrupt_reads: AtomicBool,
    fail_reads: AtomicBool,
}

impl ToggleFaultDevice {
    fn new(id: u16, cap: usize) -> Self {
        Self {
            inner: InMemoryBlockDevice::new(id, cap),
            corrupt_reads: AtomicBool::new(false),
            fail_reads: AtomicBool::new(false),
        }
    }
}

impl BlockDevice for ToggleFaultDevice {
    fn device_id(&self) -> u16 {
        self.inner.device_id()
    }
    fn capacity_bytes(&self) -> usize {
        self.inner.capacity_bytes()
    }
    fn pread_aligned(&self, offset: u64, out: &mut [u8]) -> io::Result<usize> {
        if self.fail_reads.load(Ordering::SeqCst) {
            return Err(io::Error::from_raw_os_error(5));
        }
        let n = self.inner.pread_aligned(offset, out)?;
        if self.corrupt_reads.load(Ordering::SeqCst) && out.len() > TILE_HEADER_SIZE {
            out[TILE_HEADER_SIZE] ^= 0xFF;
        }
        Ok(n)
    }
    fn pwrite_aligned(&self, offset: u64, data: &[u8]) -> io::Result<usize> {
        self.inner.pwrite_aligned(offset, data)
    }
    fn fsync(&self) -> io::Result<()> {
        self.inner.fsync()
    }
    fn durable_checksum(&self) -> [u8; 32] {
        self.inner.durable_checksum()
    }
}

#[test]
fn elastic_hash_kills_capacity_update_clear_and_reserved_mutants() {
    let mut tbl = StaticElasticHashTable::new(64);
    assert!(tbl.is_empty());
    assert!(tbl.level_count() >= 2);
    assert_eq!(tbl.insert(EMPTY_KEY, 1), Err(ElasticTableError::ReservedKey));
    assert_eq!(tbl.get(EMPTY_KEY), None);
    assert_eq!(tbl.get(12345), None);

    let cap = tbl.capacity();
    for i in 0..cap {
        let k = (i as u64).wrapping_mul(1_000_003) + 7;
        assert_eq!(tbl.insert(k, i as u32), Ok(None));
    }
    assert_eq!(tbl.len(), cap);
    assert!((tbl.load_factor() - 1.0).abs() < 1e-9);
    assert_eq!(tbl.insert(999_999_999, 1), Err(ElasticTableError::TableFull));

    let k0 = 7u64;
    assert_eq!(tbl.insert(k0, 4242), Ok(Some(0)));
    assert_eq!(tbl.get(k0), Some(4242));

    tbl.clear();
    assert!(tbl.is_empty());
    assert_eq!(tbl.get(k0), None);
    assert_eq!(tbl.insert(k0, 77), Ok(None));
    assert_eq!(tbl.get(k0), Some(77));
}

#[test]
fn lsm_tiered_engine_reduces_write_amp_preserves_tombstones_and_recovers_mirror() {
    let prim = Arc::new(ToggleFaultDevice::new(0, 2 * 1024 * 1024));
    let mirr = Arc::new(ToggleFaultDevice::new(1, 2 * 1024 * 1024));
    let cfg = LsmTierConfig {
        num_vertices: 256,
        num_partitions: 2,
        l0_flush_threshold: 20,
        l1_compact_threshold: 80,
        l2_compact_threshold: 160,
        cold_codec: TileCodec::StreamVByte,
    };
    let eng = LsmTieredEngine::new(prim.clone(), mirr.clone(), cfg);

    let mut expected_count = 0usize;
    for batch in 0..10u64 {
        let mut adds = Vec::new();
        for j in 0..25u64 {
            let u = (batch * 25 + j) % 250;
            let v = (u + 3 + batch) % 250;
            adds.push((u, v, (batch + 1) as f32));
            expected_count += 1;
        }
        eng.insert_batch(&adds, &[]).unwrap();
    }
    eng.flush_l0_to_l1().unwrap();
    let stats = eng.stats();
    assert!(stats.level_compactions[0] >= 5, "Expected multiple L0->L1 flushes: {stats:?}");
    assert!(stats.level_compactions[1] >= 1, "Expected L1->L2 compaction: {stats:?}");
    assert!(
        stats.write_amplification() < 5.0,
        "Expected bounded write amplification, got {:.2}",
        stats.write_amplification()
    );

    eng.compact_level(1).unwrap();
    let epochs = eng.level_epochs();
    assert!(epochs[0] > 0 && epochs[1] > 0 && epochs[2] > epochs[1], "Expected monotonic tier epochs: {epochs:?}");
    let (all_before, _) = eng.materialize_all().unwrap();
    assert_eq!(all_before.len(), expected_count);

    eng.insert_batch(&[], &[(0, 3)]).unwrap();
    eng.flush_l0_to_l1().unwrap();
    let (after_del, _) = eng.materialize_all().unwrap();
    assert!(!after_del.contains_key(&(0, 3)));
    assert_eq!(after_del.len(), expected_count - 1);

    eng.insert_batch(&[(0, 3, 99.0)], &[]).unwrap();
    let (after_res, _) = eng.materialize_all().unwrap();
    assert_eq!(after_res.get(&(0, 3)), Some(&99.0));

    prim.corrupt_reads.store(true, Ordering::SeqCst);
    let (after_rot, recovered) = eng.materialize_all().unwrap();
    assert!(recovered, "Expected mirror failover recovery on primary bit-rot");
    assert_eq!(after_rot.get(&(0, 3)), Some(&99.0));
    assert_eq!(after_rot.len(), expected_count);

    assert_eq!(resolve_edge_across_tiers(Some(None), Some(Some(1.0)), None, Some(2.0)), None);
    assert_eq!(resolve_edge_across_tiers(None, Some(Some(4.0)), Some(None), Some(2.0)), Some(4.0));
    assert_eq!(resolve_edge_across_tiers(None, None, Some(None), Some(2.0)), None);
    assert_eq!(resolve_edge_across_tiers(None, None, None, Some(2.0)), Some(2.0));
}

#[test]
fn sort_radix_pool_kills_exhaustion_bounds_update_and_clear_mutants() {
    let f = optimize_sort_fanouts(16, 4096);
    assert_eq!(f.iter().copied().sum::<u8>(), 16);

    let mut tiny = StaticSortRadixPool::with_fanouts(8, &[4, 4], 16, 16);
    assert_eq!(tiny.insert(0x00, 10), Ok(None));
    assert_eq!(tiny.insert(0x00, 11), Ok(Some(10)));
    assert_eq!(tiny.get(0x00), Some(11));
    assert_eq!(tiny.len(), 1);
    assert_eq!(tiny.insert(0x10, 20), Err(SortError::PoolExhausted));
    assert_eq!(tiny.insert(0x100, 20), Err(SortError::KeyOutOfRange));
    assert_eq!(tiny.get(0x100), None);

    tiny.clear();
    assert!(tiny.is_empty());
    assert_eq!(tiny.get(0x00), None);
}

#[test]
fn vmcache_olc_hit_miss_eviction_failover_and_concurrent_readers() {
    let prim = Arc::new(ToggleFaultDevice::new(0, 256 * 1024));
    let mirr = Arc::new(ToggleFaultDevice::new(1, 256 * 1024));

    let mut descs = Vec::new();
    for i in 0..6u32 {
        let edges = vec![DecodedEdge {
            src_local: i,
            dst_local: i + 10,
            weight: (i + 1) as f32,
        }];
        let block = pack_aligned_tile_with_codec(i + 1, 0, i as u16, 1, edges, TileCodec::StreamVByte);
        let offset = (i as u64) * (ALIGNMENT as u64);
        prim.pwrite_aligned(offset, &block).unwrap();
        mirr.pwrite_aligned(offset, &block).unwrap();
        descs.push(TileDescriptor {
            tile_id: i + 1,
            row_part: 0,
            col_part: i as u16,
            device_id: 0,
            flags: 0,
            byte_offset: offset,
            byte_len: ALIGNMENT as u32,
            edge_count: 1,
            epoch: 1,
        });
    }

    let pool = Arc::new(VmCachePool::new(3));
    assert_eq!(pool.capacity(), 3);

    let t0 = pool.get_or_load_tile(&descs[0], prim.as_ref(), mirr.as_ref()).unwrap();
    assert_eq!(t0.edges[0].src_local, 0);
    let _t0_hit = pool.get_or_load_tile(&descs[0], prim.as_ref(), mirr.as_ref()).unwrap();
    assert!(pool.stats().hits >= 1);
    assert_eq!(pool.stats().misses, 1);

    for d in &descs[1..] {
        let loaded = pool.get_or_load_tile(d, prim.as_ref(), mirr.as_ref()).unwrap();
        assert_eq!(loaded.tile_id, d.tile_id);
    }
    assert!(pool.stats().evictions >= 3);

    let fresh_pool = VmCachePool::new(2);
    prim.corrupt_reads.store(true, Ordering::SeqCst);
    let rec1 = fresh_pool.get_or_load_tile(&descs[2], prim.as_ref(), mirr.as_ref()).unwrap();
    assert_eq!(rec1.edges[0].dst_local, 12);
    assert_eq!(fresh_pool.stats().mirror_failovers, 1);

    prim.corrupt_reads.store(false, Ordering::SeqCst);
    prim.fail_reads.store(true, Ordering::SeqCst);
    let rec2 = fresh_pool.get_or_load_tile(&descs[3], prim.as_ref(), mirr.as_ref()).unwrap();
    assert_eq!(rec2.edges[0].dst_local, 13);
    assert_eq!(fresh_pool.stats().mirror_failovers, 2);
    prim.fail_reads.store(false, Ordering::SeqCst);

    thread::scope(|s| {
        for tid in 0..4usize {
            let p = Arc::clone(&pool);
            let pr = Arc::clone(&prim);
            let mr = Arc::clone(&mirr);
            let ds = descs.clone();
            s.spawn(move || {
                for step in 0..100usize {
                    let idx = (step + tid * 3) % ds.len();
                    let tile = p.get_or_load_tile(&ds[idx], pr.as_ref(), mr.as_ref()).unwrap();
                    assert_eq!(tile.tile_id, ds[idx].tile_id);
                    assert_eq!(tile.edges[0].src_local, idx as u32);
                }
            });
        }
    });

    let olc = OlcVersionLock::new();
    let v0 = olc.begin_optimistic().unwrap();
    assert_eq!(v0, 0);
    let lv = olc.try_lock().unwrap();
    assert_eq!(lv, 1);
    assert!(olc.begin_optimistic().is_none());
    assert!(!olc.validate_optimistic(v0));
    olc.unlock(lv);
    assert_eq!(olc.raw_version(), 2);

    let log = Arc::new(AutonomousCommitLog::new(4));
    thread::scope(|s| {
        for core in 0..4usize {
            let l = Arc::clone(&log);
            s.spawn(move || {
                for _ in 0..25 {
                    let lsn = l.commit_on_core(core, 10);
                    assert!(lsn >= 1);
                }
            });
        }
    });
    assert_eq!(log.global_committed_ops(), 4 * 25 * 10);
    for core in 0..4 {
        assert_eq!(log.core_durable_lsn(core), 25);
    }
}

#[test]
fn elias_fano_tile_codec_community_reordering_and_cxl_slab() {
    let mut raw_pairs = Vec::new();
    for i in 0..16u32 {
        for j in 0..16u32 {
            if i != j {
                raw_pairs.push((i * 2, j * 2));
                raw_pairs.push((i * 2 + 1, j * 2 + 1));
            }
        }
    }

    let (old_to_new, new_to_old) = community_reorder_vertices(32, &raw_pairs);
    for old_v in 0..32u32 {
        assert_eq!(new_to_old[old_to_new[old_v as usize] as usize], old_v);
    }

    let mut reordered_edges: Vec<DecodedEdge> = raw_pairs
        .iter()
        .map(|&(u, v)| DecodedEdge {
            src_local: old_to_new[u as usize],
            dst_local: old_to_new[v as usize],
            weight: 1.0,
        })
        .collect();
    reordered_edges.sort_unstable_by(|a, b| a.src_local.cmp(&b.src_local).then(a.dst_local.cmp(&b.dst_local)));

    let svb_bytes = StreamVByteCodec::encode_edges(&reordered_edges);
    let ef_bytes = EliasFanoCodec::encode_unweighted(&reordered_edges);
    assert!(
        ef_bytes.len() < svb_bytes.len() / 2,
        "Expected Elias-Fano ({}B) < half of StreamVByte ({}B)",
        ef_bytes.len(),
        svb_bytes.len()
    );

    let block = pack_aligned_tile_with_codec(77, 1, 2, 5, reordered_edges.clone(), TileCodec::EliasFanoUnweighted);
    let (hdr, decoded) = unpack_and_verify_tile(77, 5, &block).unwrap();
    assert_eq!(hdr.edge_count as usize, reordered_edges.len());
    assert_eq!(decoded, reordered_edges);

    let mut bad_ef = ef_bytes.clone();
    bad_ef.truncate(10);
    assert!(matches!(
        EliasFanoCodec::decode_unweighted(reordered_edges.len(), &bad_ef),
        Err(TileFormatError::CorruptPayload)
    ));

    let slab = TieredCsrSlab::from_csr(
        3,
        vec![0, 1, 2, 3].into_boxed_slice(),
        vec![1, 2, 0].into_boxed_slice(),
        vec![1.0, 1.0, 1.0].into_boxed_slice(),
        2,
    );
    assert_eq!(slab.vertex_tier, MemoryTier::LocalDram);
    assert_eq!(slab.edge_tier, MemoryTier::CxlPooled);
    let r_in = [0.5f32, 0.25, 0.25];
    let mut r_out = [0.0f32; 3];
    let l1 = slab.pagerank_step_prefetched(&r_in, &mut r_out, 0.85);
    assert!(l1.is_finite());
    let sum: f32 = r_out.iter().sum();
    assert!((sum - 1.0).abs() < 1e-5);
}

#[test]
fn v21_v22_formal_bfs_models_verified_in_integration() {
    assert!(verify_lsm_tiered_cow_exhaustively(5).unwrap() > 50);
    assert!(verify_vmcache_olc_exhaustively(4).unwrap() > 20);
}

#[test]
fn v30_pure_shared_nothing_tpc_engine_kills_routing_spsc_and_quiescence_mutants() {
    use hyper_engine::formal_model::verify_pure_tpc_spsc_exhaustively;
    use hyper_engine::tpc_runtime::{
        global_vertex_of, local_index_of, owner_core_of, PureTpcGraphEngine, SpscRing,
    };

    assert!(verify_pure_tpc_spsc_exhaustively().unwrap() >= 8);

    // Partition bijection invariants
    for cores in 1..=8 {
        for v in 0..50u32 {
            let cid = owner_core_of(v, cores);
            let lidx = local_index_of(v, cores);
            assert!(cid < cores);
            assert_eq!(global_vertex_of(cid, lidx, cores), v);
        }
    }

    // SPSC ring boundary & FIFO guarantees
    let ring = SpscRing::<u32>::new(2);
    assert_eq!(ring.try_push(10), Ok(()));
    assert_eq!(ring.try_push(20), Ok(()));
    assert_eq!(ring.try_push(30), Err(30));
    assert_eq!(ring.try_pop(), Some(10));
    assert_eq!(ring.try_pop(), Some(20));
    assert_eq!(ring.try_pop(), None);

    // Multi-core cross-partition pathfinding (every hop crosses a core boundary!)
    // 0 (core 0) -> 1 (core 1) -> 2 (core 2) -> 3 (core 3) -> 4 (core 0) -> 5 (core 1)
    let edges = vec![
        (0, 1, 1.0),
        (1, 2, 1.0),
        (2, 3, 1.0),
        (3, 4, 1.0),
        (4, 5, 1.0),
        (0, 2, 1.0), // shortcut 0 -> 2 -> 3 -> 4 -> 5 (4 hops)
    ];
    let tpc = PureTpcGraphEngine::from_edges(7, 4, &edges);
    assert_eq!(tpc.num_vertices(), 7);
    assert_eq!(tpc.num_cores(), 4);

    assert_eq!(tpc.shortest_path_tpc(0, 0).0, Some(vec![0]));
    let (path, msgs) = tpc.shortest_path_tpc(0, 5);
    assert_eq!(path, Some(vec![0, 2, 3, 4, 5]));
    assert!(msgs >= 4, "Expected cross-core SPSC frontier messages, got {msgs}");
    assert_eq!(tpc.shortest_path_tpc(0, 6).0, None);
    assert_eq!(tpc.shortest_path_tpc(99, 0).0, None);

    // Pure Shared-Nothing TPC PageRank probability mass conservation
    let (ranks, pr_msgs) = tpc.pagerank_tpc(0.85, 30, 1e-6);
    assert_eq!(ranks.len(), 7);
    assert!(pr_msgs > 0);
    let sum: f32 = ranks.iter().sum();
    assert!((sum - 1.0).abs() < 1e-4, "Expected PageRank sum ~ 1.0, got {sum}");
}
