use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use hyper_static_stress::histogram::StaticLatencyHistogram;
use hyper_static_stress::static_graph::{
    StaticCapacityError, StaticCsrGraph, StaticDHeap, StaticDeltaRing, StaticMinHeap, StaticScratchpad, WorkingSetDHeap,
};

#[test]
fn static_min_heap_kills_sift_and_tiebreak_mutants() {
    let mut h = StaticMinHeap::new(6);
    assert!(h.pop().is_none());

    // Push unsorted with duplicate costs to verify secondary tie-breaking by node ID
    let items = [(5.0, 10), (1.0, 20), (3.0, 30), (1.0, 5), (2.0, 1), (4.0, 2)];
    for &it in &items {
        h.push(it).unwrap();
    }
    assert_eq!(h.push((0.0, 99)), Err(StaticCapacityError::HeapFull));

    let mut popped = Vec::new();
    while let Some(x) = h.pop() {
        popped.push(x);
    }
    assert_eq!(
        popped,
        vec![(1.0, 5), (1.0, 20), (2.0, 1), (3.0, 30), (4.0, 2), (5.0, 10)]
    );

    // Clear and reuse without reallocation
    h.push((9.0, 1)).unwrap();
    h.clear();
    assert!(h.pop().is_none());
    assert!(h.allocated_bytes() >= 6 * std::mem::size_of::<(f64, u32)>());
}

#[test]
fn static_scratchpad_kills_bfs_dijkstra_topo_and_pagerank_mutants() {
    // Hand-constructed 5-node CSR where shortest hop path != lowest weighted path:
    // 0 -> 3 (weight 10.0, 1 hop)
    // 0 -> 1 (weight 1.0) -> 2 (weight 1.0) -> 3 (weight 1.0) (total weight 3.0, 3 hops)
    // Node 4 is disconnected.
    let graph = StaticCsrGraph {
        num_vertices: 5,
        num_edges: 4,
        row_ptr: vec![0, 2, 3, 4, 4, 4].into_boxed_slice(),
        col_idx: vec![3, 1, 2, 3].into_boxed_slice(),
        weights: vec![10.0, 1.0, 1.0, 1.0].into_boxed_slice(),
    };
    let mut scratch = StaticScratchpad::new(5, 32);

    // Self-path fast path
    assert_eq!(scratch.bfs_shortest_path(&graph, 2, 2), Some((0, 1)));
    assert_eq!(scratch.path_out[0], 2);
    assert_eq!(scratch.dijkstra_shortest_path(&graph, 2, 2), Ok(Some((0.0, 1))));

    // BFS must pick 1-hop path [0, 3]
    let (hops, plen) = scratch.bfs_shortest_path(&graph, 0, 3).unwrap();
    assert_eq!(hops, 1);
    assert_eq!(&scratch.path_out[..plen], &[0, 3]);

    // Dijkstra must pick 3-hop weight-3.0 path [0, 1, 2, 3]
    let (cost, dlen) = scratch.dijkstra_shortest_path(&graph, 0, 3).unwrap().unwrap();
    assert!((cost - 3.0).abs() < 1e-9);
    assert_eq!(&scratch.path_out[..dlen], &[0, 1, 2, 3]);

    // Unreachable returns None
    assert_eq!(scratch.bfs_shortest_path(&graph, 0, 4), None);
    assert_eq!(scratch.dijkstra_shortest_path(&graph, 0, 4), Ok(None));

    // Topological sort succeeds on DAG and validates edge direction
    assert_eq!(scratch.topological_sort(&graph), Some(5));
    let mut pos = [0usize; 5];
    for i in 0..5 {
        pos[scratch.topo_out[i] as usize] = i;
    }
    assert!(pos[0] < pos[1] && pos[1] < pos[2] && pos[2] < pos[3]);

    // Cyclic graph must return None
    let cyclic = StaticCsrGraph {
        num_vertices: 2,
        num_edges: 2,
        row_ptr: vec![0, 1, 2].into_boxed_slice(),
        col_idx: vec![1, 0].into_boxed_slice(),
        weights: vec![1.0, 1.0].into_boxed_slice(),
    };
    assert_eq!(scratch.topological_sort(&cyclic), None);

    // PageRank preserves probability sum = 1.0
    let _res = scratch.pagerank_iterations(&graph, 0.85, 25);
    let pr_sum: f32 = scratch.rank_cur[..5].iter().sum();
    assert!((pr_sum - 1.0).abs() < 1e-4, "PR sum was {pr_sum}");
}

#[test]
fn static_histogram_and_delta_ring_kill_boundary_mutants() {
    let mut h1 = StaticLatencyHistogram::new();
    assert_eq!(h1.count(), 0);
    assert_eq!(h1.mean_us(), 0.0);
    assert_eq!(h1.quantile_us(0.99), 0.0);

    h1.record_ns(0);
    h1.record_ns(1_000);
    h1.record_ns(10_000);
    h1.record_ns(100_000);

    let mut h2 = StaticLatencyHistogram::new();
    h2.record_ns(500_000);
    h1.merge_from(&h2);

    assert_eq!(h1.count(), 5);
    assert!((h1.max_us() - 500.0).abs() < 1e-6);
    assert!(h1.quantile_us(0.50) <= h1.quantile_us(0.99));
    assert!(h1.quantile_us(0.99) <= h1.max_us());

    let mut ring = StaticDeltaRing::new(3);
    ring.push(0, 1, 1.0).unwrap();
    ring.push(1, 2, 2.0).unwrap();
    ring.push(2, 3, 3.0).unwrap();
    assert_eq!(ring.push(3, 4, 4.0), Err(StaticCapacityError::DeltaRingFull));
    assert_eq!(ring.flush_in_place(), 3);
    assert_eq!(ring.flushes(), 1);
    assert_ne!(ring.checksum(), 0);

    // Determinism of StaticCsrGraph::generate_upfront
    let mut rng1 = ChaCha8Rng::seed_from_u64(99);
    let mut rng2 = ChaCha8Rng::seed_from_u64(99);
    let g1 = StaticCsrGraph::generate_upfront(32, 128, true, &mut rng1);
    let g2 = StaticCsrGraph::generate_upfront(32, 128, true, &mut rng2);
    assert_eq!(g1.row_ptr, g2.row_ptr);
    assert_eq!(g1.col_idx, g2.col_idx);
}


#[test]
fn working_set_dheap_and_d4_heap_kill_eviction_and_ordering_mutants() {
    let mut ws = WorkingSetDHeap::new(12);
    assert!(ws.is_empty());
    assert_eq!(ws.pop(), None);

    let mut expected = Vec::new();
    for i in 0..20u32 {
        let cost = ((i * 13 + 5) % 9) as f64;
        ws.push((cost, i)).unwrap();
        expected.push((cost, i));
    }
    assert_eq!(ws.len(), 20);
    assert_eq!(ws.push((0.0, 99)), Err(StaticCapacityError::HeapFull));

    expected.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut got = Vec::new();
    while let Some(x) = ws.pop() {
        got.push(x);
    }
    assert_eq!(got, expected);
    assert!(ws.is_empty());

    let mut h8 = StaticDHeap::<8>::new(16);
    for i in (0..16u32).rev() {
        h8.push((i as f64, i)).unwrap();
    }
    assert_eq!(h8.peek(), Some((0.0, 0)));
    for i in 0..16u32 {
        assert_eq!(h8.pop(), Some((i as f64, i)));
    }
}
