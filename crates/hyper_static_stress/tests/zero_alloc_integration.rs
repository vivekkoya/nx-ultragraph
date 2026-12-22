//! Harness-free (`harness = false`) zero-allocation integration suite covering v19 + v20 + v21 + v22.
//!
//! Running without `libtest` guarantees zero background runner or stdout-capture threads
//! allocate concurrently while `TEST_ALLOC` (`StrictZeroAlloc`) is globally armed.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use hyper_engine::cxl_slab::TieredCsrSlab;
use hyper_engine::elastic_hash::StaticElasticHashTable;
use hyper_engine::radix_sort_index::StaticSortRadixPool;
use hyper_engine::succinct_codec::EliasFanoCodec;
use hyper_engine::tile_format::DecodedEdge;
use hyper_engine::tpc_runtime::{pin_current_thread_to_core, SpscRing};
use hyper_static_stress::alloc_guard::StrictZeroAlloc;
use hyper_static_stress::static_graph::{
    StaticCapacityError, StaticCsrGraph, StaticDHeap, StaticDeltaRing, StaticScratchpad,
    WorkingSetDHeap,
};

#[global_allocator]
static TEST_ALLOC: StrictZeroAlloc = StrictZeroAlloc::new();

fn tripwire_detects_accidental_heap_allocation() {
    TEST_ALLOC.arm();
    let v: Vec<u64> = Vec::with_capacity(16);
    std::hint::black_box(&v);
    drop(v);
    let stats = TEST_ALLOC.disarm();

    assert_eq!(stats.guarded_alloc_violations, 1, "expected 1 alloc: {stats:?}");
    assert_eq!(stats.guarded_dealloc_violations, 1, "expected 1 dealloc: {stats:?}");
    assert_eq!(stats.guarded_realloc_violations, 0, "expected 0 reallocs: {stats:?}");
    assert_eq!(stats.first_violation_size, 16 * std::mem::size_of::<u64>());
    assert_eq!(stats.first_violation_align, std::mem::align_of::<u64>());
}

fn all_graph_kernels_execute_with_strictly_zero_runtime_allocations() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let n = 1_000;
    let m = 8_000;
    let graph = StaticCsrGraph::generate_upfront(n, m, false, &mut rng);
    let dag = StaticCsrGraph::generate_upfront(n, m, true, &mut rng);
    let mut scratch = StaticScratchpad::new(n, m * 2);
    let mut ring = StaticDeltaRing::new(128);

    TEST_ALLOC.arm();

    for q in 0..500u32 {
        let s = (q * 17) % (n as u32);
        let t = (q * 31 + 7) % (n as u32);
        let _ = scratch.bfs_shortest_path(&graph, s, t);
        let _ = scratch.dijkstra_shortest_path(&graph, s, t);
    }

    let topo = scratch.topological_sort(&dag);
    let residual = scratch.pagerank_iterations(&graph, 0.85, 5);

    for i in 0..500u32 {
        if let Err(StaticCapacityError::DeltaRingFull) =
            ring.push(i % n as u32, (i + 1) % n as u32, 1.0)
        {
            ring.flush_in_place();
            ring.push(i % n as u32, (i + 1) % n as u32, 1.0).unwrap();
        }
    }
    ring.flush_in_place();

    let stats = TEST_ALLOC.disarm();
    assert_eq!(topo, Some(n));
    assert!(residual.is_finite());
    assert_eq!(
        stats.total_violations(),
        0,
        "Expected 0 runtime allocations/reallocs/deallocs, observed: {stats:?}"
    );
}

fn v20_v21_v22_research_structures_strictly_zero_alloc() {
    let mut d4_heap = StaticDHeap::<4>::new(2048);
    let mut ws_heap = WorkingSetDHeap::new(2048);
    let mut elastic = StaticElasticHashTable::new(2048);
    let elastic_cap = elastic.capacity();
    let elastic_target = (elastic_cap * 95 + 99) / 100;

    let mut sort_pool = StaticSortRadixPool::for_max_keys(20, 1024);

    let mut sample_edges = Vec::with_capacity(512);
    for u in 0..64u32 {
        for off in 1..=8u32 {
            sample_edges.push(DecodedEdge {
                src_local: u,
                dst_local: (u + off) % 64,
                weight: 1.0,
            });
        }
    }
    sample_edges.sort_unstable_by(|a, b| a.src_local.cmp(&b.src_local).then(a.dst_local.cmp(&b.dst_local)));
    let ef_bytes = EliasFanoCodec::encode_unweighted(&sample_edges).into_boxed_slice();
    let mut ef_decode_out = vec![
        DecodedEdge { src_local: 0, dst_local: 0, weight: 0.0 };
        sample_edges.len()
    ]
    .into_boxed_slice();

    let mut rng = ChaCha8Rng::seed_from_u64(99);
    let g = StaticCsrGraph::generate_upfront(512, 4096, false, &mut rng);
    let slab = TieredCsrSlab::from_csr(g.num_vertices, g.row_ptr, g.col_idx, g.weights, 4);
    let mut r_in = vec![1.0f32 / 512.0; 512].into_boxed_slice();
    let mut r_out = vec![0.0f32; 512].into_boxed_slice();

    TEST_ALLOC.arm();

    // 1. 4-ary StaticDHeap & WorkingSetDHeap
    for i in 0..1024u32 {
        let cost = ((i.wrapping_mul(2654435761)) % 10_000) as f64 * 0.01;
        d4_heap.push((cost, i)).unwrap();
        ws_heap.push((cost, i)).unwrap();
    }
    let mut prev_d4 = -1.0f64;
    let mut prev_ws = -1.0f64;
    while let Some((c, _)) = d4_heap.pop() {
        assert!(c >= prev_d4);
        prev_d4 = c;
    }
    while let Some((c, _)) = ws_heap.pop() {
        assert!(c >= prev_ws);
        prev_ws = c;
    }

    // 2. Elastic Hash Table at 95% load factor
    for i in 0..elastic_target {
        let key = (i as u64).wrapping_mul(11400714819323198485) ^ 0xBEEF;
        let _ = elastic.insert(key, i as u32).unwrap();
    }
    let mut elastic_hits = 0usize;
    for i in 0..elastic_target {
        let key = (i as u64).wrapping_mul(11400714819323198485) ^ 0xBEEF;
        if elastic.get(key) == Some(i as u32) {
            elastic_hits += 1;
        }
    }

    // 3. RadixGraph SORT static pool
    let mut sort_hits = 0usize;
    for i in 0..1024u64 {
        let k = (i * 977) & ((1u64 << 20) - 1);
        sort_pool.insert(k, i as u32).unwrap();
    }
    for i in 0..1024u64 {
        let k = (i * 977) & ((1u64 << 20) - 1);
        if sort_pool.get(k) == Some(i as u32) {
            sort_hits += 1;
        }
    }

    // 4. Zero-alloc Elias-Fano succinct decode
    let decoded_n = EliasFanoCodec::decode_into_buf(sample_edges.len(), &ef_bytes, &mut ef_decode_out).unwrap();

    // 5. CXL-tiered prefetched PageRank step
    let l1_res = slab.pagerank_step_prefetched(&r_in, &mut r_out, 0.85);
    std::mem::swap(&mut r_in, &mut r_out);

    let stats = TEST_ALLOC.disarm();

    assert_eq!(elastic_hits, elastic_target);
    assert!(elastic.load_factor() >= 0.95);
    assert_eq!(sort_hits, 1024);
    assert_eq!(decoded_n, sample_edges.len());
    assert_eq!(ef_decode_out[0].src_local, sample_edges[0].src_local);
    assert!(l1_res.is_finite());
    assert_eq!(
        stats.total_violations(),
        0,
        "v20-v22 kernels violated zero-allocation invariant: {stats:?}"
    );
}

fn multithreaded_atomic_phase_gates_zero_alloc() {
    struct AtomicPhaseGates {
        ready: AtomicUsize,
        go: AtomicBool,
        done: AtomicUsize,
        release: AtomicBool,
    }

    let mut rng = ChaCha8Rng::seed_from_u64(1337);
    let n = 512;
    let m = 4_096;
    let num_threads = 4usize;

    let graph = Arc::new(StaticCsrGraph::generate_upfront(n, m, false, &mut rng));
    let mut scratches: Vec<StaticScratchpad> = (0..num_threads)
        .map(|_| StaticScratchpad::new(n, m * 2))
        .collect();
    let gates = Arc::new(AtomicPhaseGates {
        ready: AtomicUsize::new(0),
        go: AtomicBool::new(false),
        done: AtomicUsize::new(0),
        release: AtomicBool::new(false),
    });

    let mut stats = TEST_ALLOC.snapshot();
    thread::scope(|scope| {
        for (tid, scratch) in scratches.iter_mut().enumerate() {
            let g = Arc::clone(&graph);
            let gates = Arc::clone(&gates);
            scope.spawn(move || {
                gates.ready.fetch_add(1, Ordering::Release);
                while !gates.go.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }

                for q in 0..200u32 {
                    let s = ((q + tid as u32 * 13) * 17) % (n as u32);
                    let t = ((q + tid as u32 * 29) * 31 + 3) % (n as u32);
                    let _ = scratch.bfs_shortest_path(&g, s, t);
                    let _ = scratch.dijkstra_shortest_path(&g, s, t);
                }

                gates.done.fetch_add(1, Ordering::Release);
                while !gates.release.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }
            });
        }

        while gates.ready.load(Ordering::Acquire) < num_threads {
            thread::yield_now();
        }
        TEST_ALLOC.arm();
        gates.go.store(true, Ordering::Release);

        while gates.done.load(Ordering::Acquire) < num_threads {
            std::hint::spin_loop();
        }
        stats = TEST_ALLOC.disarm();
        gates.release.store(true, Ordering::Release);
    });

    assert_eq!(
        stats.total_violations(),
        0,
        "Expected 0 allocations across {num_threads} concurrent worker threads, observed: {stats:?}"
    );
}

fn pure_tpc_spsc_mesh_zero_alloc() {
    struct AtomicPhaseGates {
        ready: AtomicUsize,
        go: AtomicBool,
        done: AtomicUsize,
        release: AtomicBool,
    }

    let cores = 4usize;
    let mesh: Vec<Vec<SpscRing<u64>>> = (0..cores)
        .map(|_| (0..cores).map(|_| SpscRing::new(128)).collect())
        .collect();
    let gates = Arc::new(AtomicPhaseGates {
        ready: AtomicUsize::new(0),
        go: AtomicBool::new(false),
        done: AtomicUsize::new(0),
        release: AtomicBool::new(false),
    });

    let mut stats = TEST_ALLOC.snapshot();
    thread::scope(|scope| {
        for cid in 0..cores {
            let mesh_ref = &mesh;
            let gates = Arc::clone(&gates);
            scope.spawn(move || {
                let _ = pin_current_thread_to_core(cid);
                gates.ready.fetch_add(1, Ordering::Release);
                while !gates.go.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }

                let dst = (cid + 1) % cores;
                let src = (cid + cores - 1) % cores;
                let mut sent = 0u64;
                let mut recvd = 0u64;
                while sent < 2_000 || recvd < 2_000 {
                    if sent < 2_000 && mesh_ref[cid][dst].try_push(sent).is_ok() {
                        sent += 1;
                    }
                    if let Some(v) = mesh_ref[src][cid].try_pop() {
                        assert_eq!(v, recvd);
                        recvd += 1;
                    }
                }

                gates.done.fetch_add(1, Ordering::Release);
                while !gates.release.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }
            });
        }

        while gates.ready.load(Ordering::Acquire) < cores {
            thread::yield_now();
        }
        TEST_ALLOC.arm();
        gates.go.store(true, Ordering::Release);

        while gates.done.load(Ordering::Acquire) < cores {
            std::hint::spin_loop();
        }
        stats = TEST_ALLOC.disarm();
        gates.release.store(true, Ordering::Release);
    });

    assert_eq!(
        stats.total_violations(),
        0,
        "Pure TPC SPSC mesh violated zero-allocation invariant: {stats:?}"
    );
}

fn main() {
    let cases: [(&str, fn()); 5] = [
        (
            "tripwire_detects_accidental_heap_allocation",
            tripwire_detects_accidental_heap_allocation,
        ),
        (
            "all_graph_kernels_execute_with_strictly_zero_runtime_allocations",
            all_graph_kernels_execute_with_strictly_zero_runtime_allocations,
        ),
        (
            "v20_v21_v22_research_structures_strictly_zero_alloc",
            v20_v21_v22_research_structures_strictly_zero_alloc,
        ),
        (
            "multithreaded_atomic_phase_gates_zero_alloc",
            multithreaded_atomic_phase_gates_zero_alloc,
        ),
        (
            "pure_tpc_spsc_mesh_zero_alloc",
            pure_tpc_spsc_mesh_zero_alloc,
        ),
    ];

    println!("running {} tests (harness = false, strict process-wide zero-alloc)", cases.len());
    for (name, func) in cases {
        func();
        println!("test {name} ... ok");
    }
    println!("\ntest result: ok. {} passed; 0 failed; 0 ignored", cases.len());
}
