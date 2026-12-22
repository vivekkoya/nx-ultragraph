use std::env;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use hyper_engine::elastic_hash::StaticElasticHashTable;
use hyper_engine::radix_sort_index::StaticSortRadixPool;
use hyper_engine::succinct_codec::EliasFanoCodec;
use hyper_engine::tile_format::DecodedEdge;
use hyper_engine::tpc_runtime::{pin_current_thread_to_core, SpscRing};
use hyper_static_stress::alloc_guard::StrictZeroAlloc;
use hyper_static_stress::histogram::StaticLatencyHistogram;
use hyper_static_stress::rusage::max_rss_bytes;
use hyper_static_stress::static_graph::{
    StaticCapacityError, StaticCsrGraph, StaticDeltaRing, StaticScratchpad,
};

#[global_allocator]
static GLOBAL_ALLOC: StrictZeroAlloc = StrictZeroAlloc::new();

#[derive(Clone, Debug)]
struct StressConfig {
    profile: String,
    vertices: usize,
    edges: usize,
    queries_per_thread: usize,
    threads: usize,
    pagerank_iters: usize,
    delta_ring_cap: usize,
    delta_ops: usize,
    seed: u64,
    verify_tripwire: bool,
}

impl StressConfig {
    fn from_profile(name: &str) -> Self {
        let avail = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        match name {
            "pi5" => Self {
                profile: "pi5".to_string(),
                vertices: 100_000,
                edges: 1_000_000,
                queries_per_thread: 4_000,
                threads: avail.min(4),
                pagerank_iters: 15,
                delta_ring_cap: 32_768,
                delta_ops: 250_000,
                seed: 20261127,
                verify_tripwire: true,
            },
            "m4pro" => Self {
                profile: "m4pro".to_string(),
                vertices: 500_000,
                edges: 5_000_000,
                queries_per_thread: 5_000,
                threads: avail.min(10), // Cap to P-core count to avoid E-core tail stragglers
                pagerank_iters: 20,
                delta_ring_cap: 65_536,
                delta_ops: 1_000_000,
                seed: 20261127,
                verify_tripwire: true,
            },
            "server" => Self {
                profile: "server".to_string(),
                vertices: 2_000_000,
                edges: 20_000_000,
                queries_per_thread: 4_000,
                threads: avail,
                pagerank_iters: 20,
                delta_ring_cap: 262_144,
                delta_ops: 4_000_000,
                seed: 20261127,
                verify_tripwire: true,
            },
            _ => Self {
                profile: "quick".to_string(),
                vertices: 50_000,
                edges: 400_000,
                queries_per_thread: 2_000,
                threads: avail.min(8),
                pagerank_iters: 12,
                delta_ring_cap: 16_384,
                delta_ops: 200_000,
                seed: 20261127,
                verify_tripwire: true,
            },
        }
    }
}

fn parse_args() -> StressConfig {
    let args: Vec<String> = env::args().collect();
    let mut profile = "quick".to_string();
    for i in 0..args.len() {
        if args[i] == "--profile" && i + 1 < args.len() {
            profile = args[i + 1].clone();
        }
    }
    let mut cfg = StressConfig::from_profile(&profile);
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--vertices" if i + 1 < args.len() => {
                cfg.vertices = args[i + 1].parse().expect("valid --vertices");
                i += 2;
            }
            "--edges" if i + 1 < args.len() => {
                cfg.edges = args[i + 1].parse().expect("valid --edges");
                i += 2;
            }
            "--queries" if i + 1 < args.len() => {
                cfg.queries_per_thread = args[i + 1].parse().expect("valid --queries");
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                cfg.threads = args[i + 1].parse().expect("valid --threads");
                i += 2;
            }
            "--pagerank-iters" if i + 1 < args.len() => {
                cfg.pagerank_iters = args[i + 1].parse().expect("valid --pagerank-iters");
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                cfg.seed = args[i + 1].parse().expect("valid --seed");
                i += 2;
            }
            "--no-tripwire" => {
                cfg.verify_tripwire = false;
                i += 1;
            }
            _ => i += 1,
        }
    }
    cfg
}

fn verify_allocator_tripwire() -> Result<(), String> {
    GLOBAL_ALLOC.arm();
    // Deliberate 64-byte allocation to prove the global allocator guard catches leaks
    let leaked: Vec<u8> = Vec::with_capacity(64);
    std::hint::black_box(&leaked);
    drop(leaked);
    let stats = GLOBAL_ALLOC.disarm();
    if stats.guarded_alloc_violations == 0 || stats.guarded_dealloc_violations == 0 {
        return Err("Allocator tripwire FAILED to detect deliberate 64-byte allocation!".to_string());
    }
    Ok(())
}

fn main() -> ExitCode {
    let cfg = parse_args();

    println!("==========================================================================");
    println!("  nx-ultragraph Static-Allocation Zero-Runtime-Alloc Local Stress Harness");
    println!("==========================================================================");
    println!(
        "Profile: {} | V={} | E={} | Threads={} | Queries/Thread={} | PageRank Iters={}",
        cfg.profile, cfg.vertices, cfg.edges, cfg.threads, cfg.queries_per_thread, cfg.pagerank_iters
    );

    if cfg.verify_tripwire {
        if let Err(e) = verify_allocator_tripwire() {
            eprintln!("[FATAL] {e}");
            return ExitCode::FAILURE;
        }
        println!("[OK] Allocator tripwire verified (deliberate 64B leak caught cleanly).");
    }

    // -----------------------------------------------------------------------
    // BOOT PHASE (ALL HEAP ALLOCATION HAPPENS HERE AND ONLY HERE)
    // -----------------------------------------------------------------------
    let boot_start = Instant::now();
    let mut boot_rng = ChaCha8Rng::seed_from_u64(cfg.seed);

    let general_graph = Arc::new(StaticCsrGraph::generate_upfront(
        cfg.vertices,
        cfg.edges,
        false,
        &mut boot_rng,
    ));
    let dag_graph = Arc::new(StaticCsrGraph::generate_upfront(
        cfg.vertices,
        cfg.edges,
        true,
        &mut boot_rng,
    ));

    // Pre-generate deterministic query pairs so query generation allocates zero bytes
    let mut worker_queries: Vec<Box<[(u32, u32)]>> = Vec::with_capacity(cfg.threads);
    let mut worker_scratches: Vec<StaticScratchpad> = Vec::with_capacity(cfg.threads);
    let heap_cap = (cfg.edges / 2).max(cfg.vertices * 4);

    for _ in 0..cfg.threads {
        let mut pairs = Vec::with_capacity(cfg.queries_per_thread);
        for _ in 0..cfg.queries_per_thread {
            let s = boot_rng.gen_range(0..cfg.vertices) as u32;
            let t = boot_rng.gen_range(0..cfg.vertices) as u32;
            pairs.push((s, t));
        }
        worker_queries.push(pairs.into_boxed_slice());
        worker_scratches.push(StaticScratchpad::new(cfg.vertices, heap_cap));
    }

    let mut delta_ring = StaticDeltaRing::new(cfg.delta_ring_cap);
    let mut delta_input = Vec::with_capacity(cfg.delta_ops);
    for _ in 0..cfg.delta_ops {
        delta_input.push((
            boot_rng.gen_range(0..cfg.vertices) as u32,
            boot_rng.gen_range(0..cfg.vertices) as u32,
            1.5f32,
        ));
    }
    let delta_input = delta_input.into_boxed_slice();

    let static_graph_bytes = general_graph.allocated_bytes() + dag_graph.allocated_bytes();
    let static_scratch_bytes: usize = worker_scratches.iter().map(|s| s.allocated_bytes()).sum();
    let static_delta_bytes = delta_ring.allocated_bytes();
    let total_static_mb =
        (static_graph_bytes + static_scratch_bytes + static_delta_bytes) as f64 / (1024.0 * 1024.0);
    let rss_before_mb = max_rss_bytes() as f64 / (1024.0 * 1024.0);
    let snap_before = GLOBAL_ALLOC.snapshot();

    println!(
        "[BOOT] Pre-allocated {:.2} MiB upfront in {:.2} ms (graphs={:.2} MiB, scratches={:.2} MiB, delta_ring={:.2} MiB, live={:.2} MiB, maxrss={:.2} MiB)",
        total_static_mb,
        boot_start.elapsed().as_secs_f64() * 1_000.0,
        static_graph_bytes as f64 / (1024.0 * 1024.0),
        static_scratch_bytes as f64 / (1024.0 * 1024.0),
        static_delta_bytes as f64 / (1024.0 * 1024.0),
        snap_before.live_bytes as f64 / (1024.0 * 1024.0),
        rss_before_mb,
    );

    // -----------------------------------------------------------------------
    // PHASE 1 & 2: MULTI-THREADED ZERO-ALLOC BFS + DIJKSTRA STORM
    // Uses pure atomic phase gates instead of `std::sync::Barrier` because
    // macOS stdlib lazily heap-allocates 64B `pthread` primitives on first
    // `Barrier::wait()`. Workers also remain parked on `release` until AFTER
    // `GLOBAL_ALLOC.disarm()` so thread teardown never races with the guard.
    // -----------------------------------------------------------------------
    struct AtomicPhaseGates {
        ready: AtomicUsize,
        go: AtomicBool,
        done: AtomicUsize,
        release: AtomicBool,
    }

    let gates = Arc::new(AtomicPhaseGates {
        ready: AtomicUsize::new(0),
        go: AtomicBool::new(false),
        done: AtomicUsize::new(0),
        release: AtomicBool::new(false),
    });

    let mut bfs_hists: Vec<StaticLatencyHistogram> = vec![StaticLatencyHistogram::new(); cfg.threads];
    let mut dij_hists: Vec<StaticLatencyHistogram> = vec![StaticLatencyHistogram::new(); cfg.threads];
    let mut hit_counts: Vec<u64> = vec![0u64; cfg.threads];
    let mut heap_overflows: Vec<u64> = vec![0u64; cfg.threads];

    let mut phase12_elapsed_s = 0.0f64;
    let mut phase12_stats = snap_before;

    thread::scope(|scope| {
        let mut scratch_iter = worker_scratches.iter_mut();
        let mut query_iter = worker_queries.iter();
        let mut bfs_iter = bfs_hists.iter_mut();
        let mut dij_iter = dij_hists.iter_mut();
        let mut hits_iter = hit_counts.iter_mut();
        let mut ovf_iter = heap_overflows.iter_mut();

        for _ in 0..cfg.threads {
            let g = Arc::clone(&general_graph);
            let gates = Arc::clone(&gates);
            let scratch = scratch_iter.next().unwrap();
            let queries = query_iter.next().unwrap();
            let bfs_h = bfs_iter.next().unwrap();
            let dij_h = dij_iter.next().unwrap();
            let hits = hits_iter.next().unwrap();
            let ovf = ovf_iter.next().unwrap();

            scope.spawn(move || {
                // Signal worker spawned & ready before allocator guard arms
                gates.ready.fetch_add(1, Ordering::Release);
                let mut spins = 0u32;
                while !gates.go.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                    spins = spins.wrapping_add(1);
                    if spins & 0xFF == 0 {
                        thread::yield_now();
                    }
                }

                let mut local_hits = 0u64;
                let mut local_ovf = 0u64;
                let dij_cap = (queries.len() / 8).max(1);

                for &(s, t) in queries.iter() {
                    let t0 = Instant::now();
                    if let Some((_hops, len)) = scratch.bfs_shortest_path(&g, s, t) {
                        debug_assert!(len >= 1);
                        local_hits += 1;
                    }
                    bfs_h.record_ns(t0.elapsed().as_nanos() as u64);
                }

                for &(s, t) in queries.iter().take(dij_cap) {
                    let t0 = Instant::now();
                    match scratch.dijkstra_shortest_path(&g, s, t) {
                        Ok(Some((cost, len))) => {
                            debug_assert!(cost >= 0.0 && len >= 1);
                            local_hits += 1;
                        }
                        Ok(None) => {}
                        Err(StaticCapacityError::HeapFull) => local_ovf += 1,
                        Err(_) => {}
                    }
                    dij_h.record_ns(t0.elapsed().as_nanos() as u64);
                }

                *hits = local_hits;
                *ovf = local_ovf;

                // Signal completion and hold thread alive until main disarms guard
                gates.done.fetch_add(1, Ordering::Release);
                let mut r_spins = 0u32;
                while !gates.release.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                    r_spins = r_spins.wrapping_add(1);
                    if r_spins & 0xFF == 0 {
                        thread::yield_now();
                    }
                }
            });
        }

        // Wait until all worker threads are live, then arm global zero-alloc guard
        while gates.ready.load(Ordering::Acquire) < cfg.threads {
            thread::yield_now();
        }
        let t_wall = Instant::now();
        GLOBAL_ALLOC.arm();
        gates.go.store(true, Ordering::Release);

        let mut m_spins = 0u32;
        while gates.done.load(Ordering::Acquire) < cfg.threads {
            std::hint::spin_loop();
            m_spins = m_spins.wrapping_add(1);
            if m_spins & 0xFF == 0 {
                thread::yield_now();
            }
        }
        phase12_stats = GLOBAL_ALLOC.disarm();
        phase12_elapsed_s = t_wall.elapsed().as_secs_f64();
        gates.release.store(true, Ordering::Release);
    });

    if phase12_stats.total_violations() > 0 {
        eprintln!(
            "[FAIL] Phase 1&2 violated zero-allocation invariant! allocs={} reallocs={} deallocs={} first_size={} first_align={}",
            phase12_stats.guarded_alloc_violations,
            phase12_stats.guarded_realloc_violations,
            phase12_stats.guarded_dealloc_violations,
            phase12_stats.first_violation_size,
            phase12_stats.first_violation_align,
        );
        return ExitCode::FAILURE;
    }

    let mut total_bfs = StaticLatencyHistogram::new();
    let mut total_dij = StaticLatencyHistogram::new();
    for h in &bfs_hists {
        total_bfs.merge_from(h);
    }
    for h in &dij_hists {
        total_dij.merge_from(h);
    }
    let total_hits: u64 = hit_counts.iter().sum();
    let total_ovf: u64 = heap_overflows.iter().sum();

    println!(
        "[PASS] Phase 1 (Parallel BFS)      : {} queries | {:.0} qps | p50={:.1}us p99={:.1}us p99.9={:.1}us | alloc_violations=0",
        total_bfs.count(),
        total_bfs.count() as f64 / phase12_elapsed_s,
        total_bfs.quantile_us(0.50),
        total_bfs.quantile_us(0.99),
        total_bfs.quantile_us(0.999),
    );
    println!(
        "[PASS] Phase 2 (Parallel Dijkstra) : {} queries | p50={:.1}us p99={:.1}us p99.9={:.1}us | hits={} heap_cap_hits={} | alloc_violations=0",
        total_dij.count(),
        total_dij.quantile_us(0.50),
        total_dij.quantile_us(0.99),
        total_dij.quantile_us(0.999),
        total_hits,
        total_ovf,
    );

    // -----------------------------------------------------------------------
    // PHASE 3: KAHN TOPOLOGICAL SORT (DAG + CYCLIC DETECTION) ZERO-ALLOC
    // -----------------------------------------------------------------------
    let scratch0 = &mut worker_scratches[0];
    let t_topo = Instant::now();
    GLOBAL_ALLOC.arm();
    let dag_count = scratch0.topological_sort(&dag_graph);
    let cyc_count = scratch0.topological_sort(&general_graph);
    let phase3_stats = GLOBAL_ALLOC.disarm();
    let topo_ms = t_topo.elapsed().as_secs_f64() * 1_000.0;

    if phase3_stats.total_violations() > 0 || dag_count != Some(cfg.vertices) {
        eprintln!(
            "[FAIL] Phase 3 failed: violations={} dag_count={dag_count:?}",
            phase3_stats.total_violations()
        );
        return ExitCode::FAILURE;
    }
    println!(
        "[PASS] Phase 3 (Topological Sort)  : DAG sorted {} nodes (cyclic_check={}) in {:.2} ms | alloc_violations=0",
        dag_count.unwrap(),
        cyc_count.is_none(),
        topo_ms
    );

    // -----------------------------------------------------------------------
    // PHASE 4: PAGERANK MEMORY-BANDWIDTH SATURATION ZERO-ALLOC
    // -----------------------------------------------------------------------
    let t_pr = Instant::now();
    GLOBAL_ALLOC.arm();
    let residual = scratch0.pagerank_iterations(&general_graph, 0.85, cfg.pagerank_iters);
    let phase4_stats = GLOBAL_ALLOC.disarm();
    let pr_secs = t_pr.elapsed().as_secs_f64();

    if phase4_stats.total_violations() > 0 {
        eprintln!("[FAIL] Phase 4 violated zero-alloc: {:?}", phase4_stats);
        return ExitCode::FAILURE;
    }
    // Effective bytes moved per iter: col_idx (4B*E) + row_ptr (4B*V) + rank reads/writes (8B*E + 8B*V)
    let bytes_per_iter = (cfg.edges * 12 + cfg.vertices * 12) as f64;
    let eff_gbps = (bytes_per_iter * cfg.pagerank_iters as f64) / (pr_secs * 1e9);
    println!(
        "[PASS] Phase 4 (PageRank Scan)     : {} iters in {:.2} ms ({:.2} ms/iter, ~{:.2} GB/s eff, L1={:.2e}) | alloc_violations=0",
        cfg.pagerank_iters,
        pr_secs * 1_000.0,
        (pr_secs * 1_000.0) / cfg.pagerank_iters as f64,
        eff_gbps,
        residual,
    );

    // -----------------------------------------------------------------------
    // PHASE 5: BOUNDED LSM DELTA-RING BACKPRESSURE & ZERO-ALLOC FLUSH
    // -----------------------------------------------------------------------
    let t_ring = Instant::now();
    GLOBAL_ALLOC.arm();
    let mut backpressure_events = 0u64;
    for &(u, v, w) in delta_input.iter() {
        if let Err(StaticCapacityError::DeltaRingFull) = delta_ring.push(u, v, w) {
            backpressure_events += 1;
            delta_ring.flush_in_place();
            delta_ring.push(u, v, w).expect("ring empty after flush");
        }
    }
    delta_ring.flush_in_place();
    let phase5_stats = GLOBAL_ALLOC.disarm();
    let ring_ms = t_ring.elapsed().as_secs_f64() * 1_000.0;

    if phase5_stats.total_violations() > 0 {
        eprintln!("[FAIL] Phase 5 violated zero-alloc: {:?}", phase5_stats);
        return ExitCode::FAILURE;
    }
    println!(
        "[PASS] Phase 5 (LSM Delta Ring)    : {} edges ingested in {:.2} ms | flushes={} backpressure_hits={} checksum={:#x} | alloc_violations=0",
        cfg.delta_ops,
        ring_ms,
        delta_ring.flushes(),
        backpressure_events,
        delta_ring.checksum(),
    );

    // -----------------------------------------------------------------------
    // PHASE 6 (v20): ELASTIC HASH TABLE AT 95% LOAD FACTOR (ZERO-ALLOC)
    // -----------------------------------------------------------------------
    let mut elastic_tbl = StaticElasticHashTable::new(cfg.vertices.min(65_536));
    let elastic_n = (elastic_tbl.capacity() * 95 + 99) / 100;
    let elastic_keys: Box<[u64]> = (0..elastic_n)
        .map(|i| (i as u64).wrapping_mul(11400714819323198485) ^ 0x5A5A)
        .collect::<Vec<_>>()
        .into_boxed_slice();

    let t_el = Instant::now();
    GLOBAL_ALLOC.arm();
    for (i, &k) in elastic_keys.iter().enumerate() {
        let _ = elastic_tbl.insert(k, i as u32).expect("elastic insert within 95% cap");
    }
    let mut el_found = 0usize;
    for (i, &k) in elastic_keys.iter().enumerate() {
        if elastic_tbl.get(k) == Some(i as u32) {
            el_found += 1;
        }
    }
    let phase6_stats = GLOBAL_ALLOC.disarm();
    let el_ms = t_el.elapsed().as_secs_f64() * 1_000.0;
    if phase6_stats.total_violations() > 0 || el_found != elastic_n {
        eprintln!(
            "[FAIL] Phase 6 (Elastic Hash) failed: violations={} found={el_found}/{elastic_n}",
            phase6_stats.total_violations()
        );
        return ExitCode::FAILURE;
    }
    println!(
        "[PASS] Phase 6 (Elastic Hash 95%)  : {} insert+get ({:.1}% load, {:.2} avg probes/ins) in {:.2} ms | alloc_violations=0",
        elastic_n,
        elastic_tbl.load_factor() * 100.0,
        elastic_tbl.total_probes() as f64 / elastic_n as f64,
        el_ms,
    );

    // -----------------------------------------------------------------------
    // PHASE 7 (v21): RADIXGRAPH `SORT` STATIC ARENA INDEX (ZERO-ALLOC)
    // -----------------------------------------------------------------------
    let sort_n = cfg.vertices.min(16_384);
    let mut sort_pool = StaticSortRadixPool::for_max_keys(20, sort_n);
    let sort_keys: Box<[u64]> = (0..sort_n as u64)
        .map(|i| (i.wrapping_mul(61)) & ((1u64 << 20) - 1))
        .collect::<Vec<_>>()
        .into_boxed_slice();

    let t_sort = Instant::now();
    GLOBAL_ALLOC.arm();
    for (i, &k) in sort_keys.iter().enumerate() {
        let _ = sort_pool.insert(k, i as u32).expect("SORT pool sized for keys");
    }
    let mut sort_found = 0usize;
    for (i, &k) in sort_keys.iter().enumerate() {
        if sort_pool.get(k) == Some(i as u32) {
            sort_found += 1;
        }
    }
    let phase7_stats = GLOBAL_ALLOC.disarm();
    let sort_ms = t_sort.elapsed().as_secs_f64() * 1_000.0;
    if phase7_stats.total_violations() > 0 || sort_found != sort_n {
        eprintln!(
            "[FAIL] Phase 7 (SORT Radix) failed: violations={} found={sort_found}/{sort_n}",
            phase7_stats.total_violations()
        );
        return ExitCode::FAILURE;
    }
    println!(
        "[PASS] Phase 7 (RadixGraph SORT)   : {} insert+get (depth={}, fanouts={:?}) in {:.2} ms | alloc_violations=0",
        sort_n,
        sort_pool.depth(),
        sort_pool.fanouts(),
        sort_ms,
    );

    // -----------------------------------------------------------------------
    // PHASE 8 (v22): ZERO-ALLOC ELIAS-FANO SUCCINCT TILE DECODE STORM
    // -----------------------------------------------------------------------
    let ef_edge_count = 4096usize;
    let mut ef_edges = Vec::with_capacity(ef_edge_count);
    for u in 0..256u32 {
        for off in 1..=16u32 {
            ef_edges.push(DecodedEdge {
                src_local: u,
                dst_local: (u + off) % 256,
                weight: 1.0,
            });
        }
    }
    ef_edges.sort_unstable_by(|a, b| a.src_local.cmp(&b.src_local).then(a.dst_local.cmp(&b.dst_local)));
    let ef_encoded = EliasFanoCodec::encode_unweighted(&ef_edges).into_boxed_slice();
    let mut ef_out =
        vec![DecodedEdge { src_local: 0, dst_local: 0, weight: 0.0 }; ef_edge_count].into_boxed_slice();

    let ef_iters = 500usize;
    let t_ef = Instant::now();
    GLOBAL_ALLOC.arm();
    let mut ef_total_decoded = 0usize;
    for _ in 0..ef_iters {
        ef_total_decoded += EliasFanoCodec::decode_into_buf(ef_edge_count, &ef_encoded, &mut ef_out)
            .expect("valid Elias-Fano block");
    }
    let phase8_stats = GLOBAL_ALLOC.disarm();
    let ef_secs = t_ef.elapsed().as_secs_f64();
    if phase8_stats.total_violations() > 0 || ef_total_decoded != ef_edge_count * ef_iters {
        eprintln!(
            "[FAIL] Phase 8 (Elias-Fano Decode) failed: violations={}",
            phase8_stats.total_violations()
        );
        return ExitCode::FAILURE;
    }
    let bits_per_edge = (ef_encoded.len() as f64 * 8.0) / ef_edge_count as f64;
    println!(
        "[PASS] Phase 8 (Elias-Fano Decode) : {:.2}M edges decoded in {:.2} ms ({:.1} bits/edge, {:.1} M edges/s) | alloc_violations=0",
        ef_total_decoded as f64 / 1e6,
        ef_secs * 1_000.0,
        bits_per_edge,
        (ef_total_decoded as f64 / 1e6) / ef_secs.max(1e-9),
    );

    // -----------------------------------------------------------------------
    // PHASE 9 (v30): PURE SHARED-NOTHING TPC SPSC MESH MESSAGE STORM (ZERO-ALLOC)
    // -----------------------------------------------------------------------
    let tpc_cores = cfg.threads.max(2);
    let ring_cap = 1024usize;
    let spsc_mesh: Vec<Vec<SpscRing<u64>>> = (0..tpc_cores)
        .map(|_| (0..tpc_cores).map(|_| SpscRing::new(ring_cap)).collect())
        .collect();
    let msgs_per_core = 25_000usize;
    let total_tpc_msgs = (tpc_cores * msgs_per_core) as u64;
    let tpc_gates = Arc::new(AtomicPhaseGates {
        ready: AtomicUsize::new(0),
        go: AtomicBool::new(false),
        done: AtomicUsize::new(0),
        release: AtomicBool::new(false),
    });

    let t_tpc = Instant::now();
    let mut phase9_stats = GLOBAL_ALLOC.snapshot();
    thread::scope(|scope| {
        for cid in 0..tpc_cores {
            let mesh_ref = &spsc_mesh;
            let gates = Arc::clone(&tpc_gates);
            scope.spawn(move || {
                let _ = pin_current_thread_to_core(cid);
                gates.ready.fetch_add(1, Ordering::Release);
                while !gates.go.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }

                let dst_core = (cid + 1) % tpc_cores;
                let src_core = (cid + tpc_cores - 1) % tpc_cores;
                let mut sent = 0usize;
                let mut recvd = 0usize;
                while sent < msgs_per_core || recvd < msgs_per_core {
                    if sent < msgs_per_core {
                        if mesh_ref[cid][dst_core].try_push((cid as u64) << 32 | sent as u64).is_ok() {
                            sent += 1;
                        }
                    }
                    while mesh_ref[src_core][cid].try_pop().is_some() {
                        recvd += 1;
                    }
                }

                gates.done.fetch_add(1, Ordering::Release);
                while !gates.release.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }
            });
        }

        while tpc_gates.ready.load(Ordering::Acquire) < tpc_cores {
            thread::yield_now();
        }
        GLOBAL_ALLOC.arm();
        tpc_gates.go.store(true, Ordering::Release);

        while tpc_gates.done.load(Ordering::Acquire) < tpc_cores {
            std::hint::spin_loop();
        }
        phase9_stats = GLOBAL_ALLOC.disarm();
        tpc_gates.release.store(true, Ordering::Release);
    });
    let tpc_secs = t_tpc.elapsed().as_secs_f64();
    if phase9_stats.total_violations() > 0 {
        eprintln!("[FAIL] Phase 9 (Pure TPC SPSC Mesh) violated zero-alloc: {:?}", phase9_stats);
        return ExitCode::FAILURE;
    }
    println!(
        "[PASS] Phase 9 (Pure TPC SPSC Mesh): {} msgs across {} pinned cores in {:.2} ms ({:.2} M msg/s) | alloc_violations=0",
        total_tpc_msgs,
        tpc_cores,
        tpc_secs * 1_000.0,
        (total_tpc_msgs as f64 / 1e6) / tpc_secs.max(1e-9),
    );

    let rss_after_mb = max_rss_bytes() as f64 / (1024.0 * 1024.0);
    println!("--------------------------------------------------------------------------");
    println!(
        "[SUMMARY] ALL 9 STRESS PHASES PASSED WITH 0 RUNTIME ALLOCATIONS | RSS before={:.2} MiB -> after={:.2} MiB",
        rss_before_mb, rss_after_mb
    );
    ExitCode::SUCCESS
}
