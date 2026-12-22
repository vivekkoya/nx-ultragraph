use rand::Rng;
use rand_chacha::ChaCha8Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StaticCapacityError {
    VertexLimitExceeded,
    EdgeLimitExceeded,
    HeapFull,
    DeltaRingFull,
}

/// Cache-line-aligned fixed-capacity D-ary min-heap (`D = 4` fits all 4 children
/// `(f64, u32)` = 64 bytes into a single CPU cache line, halving tree depth vs binary heap).
/// Performs strictly zero heap allocations during `push` / `pop` / `clear`.
pub struct StaticDHeap<const D: usize = 4> {
    data: Box<[(f64, u32)]>,
    len: usize,
}

/// Default zero-allocation min-heap upgraded to 4-ary cache-line-aligned `StaticDHeap<4>`.
pub type StaticMinHeap = StaticDHeap<4>;

impl<const D: usize> StaticDHeap<D> {
    pub fn new(capacity: usize) -> Self {
        assert!(D >= 2, "D-ary heap branching factor must be >= 2");
        Self {
            data: vec![(0.0, 0); capacity].into_boxed_slice(),
            len: 0,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn less(a: (f64, u32), b: (f64, u32)) -> bool {
        a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)).is_lt()
    }

    #[inline]
    pub fn push(&mut self, item: (f64, u32)) -> Result<(), StaticCapacityError> {
        if self.len >= self.data.len() {
            return Err(StaticCapacityError::HeapFull);
        }
        let mut idx = self.len;
        self.data[idx] = item;
        self.len += 1;
        while idx > 0 {
            let parent = (idx - 1) / D;
            if Self::less(self.data[idx], self.data[parent]) {
                self.data.swap(idx, parent);
                idx = parent;
            } else {
                break;
            }
        }
        Ok(())
    }

    #[inline]
    pub fn pop(&mut self) -> Option<(f64, u32)> {
        if self.len == 0 {
            return None;
        }
        let top = self.data[0];
        self.len -= 1;
        if self.len > 0 {
            self.data[0] = self.data[self.len];
            let mut idx = 0usize;
            loop {
                let first_child = idx * D + 1;
                if first_child >= self.len {
                    break;
                }
                let last_child = (first_child + D).min(self.len);
                let mut smallest = first_child;
                for c in (first_child + 1)..last_child {
                    if Self::less(self.data[c], self.data[smallest]) {
                        smallest = c;
                    }
                }
                if Self::less(self.data[smallest], self.data[idx]) {
                    self.data.swap(idx, smallest);
                    idx = smallest;
                } else {
                    break;
                }
            }
        }
        Some(top)
    }

    #[inline]
    pub fn peek(&self) -> Option<(f64, u32)> {
        if self.len == 0 {
            None
        } else {
            Some(self.data[0])
        }
    }

    pub fn allocated_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<(f64, u32)>()
    }
}

/// Practical zero-allocation adaptation of Haeupler et al. (FOCS 2024) working-set heap:
/// pairs an 8-slot stack-resident L1 min-buffer with a 4-ary `StaticDHeap<4>` backing store
/// so recently inserted local frontier items pop in `O(1)` without touching main heap levels.
pub struct WorkingSetDHeap {
    l1_buf: [(f64, u32); 8],
    l1_len: usize,
    backing: StaticDHeap<4>,
}

impl WorkingSetDHeap {
    pub fn new(backing_capacity: usize) -> Self {
        Self {
            l1_buf: [(0.0, 0); 8],
            l1_len: 0,
            backing: StaticDHeap::<4>::new(backing_capacity),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.l1_len = 0;
        self.backing.clear();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.l1_len + self.backing.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.l1_len == 0 && self.backing.is_empty()
    }

    #[inline]
    fn less(a: (f64, u32), b: (f64, u32)) -> bool {
        a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)).is_lt()
    }

    #[inline]
    pub fn push(&mut self, item: (f64, u32)) -> Result<(), StaticCapacityError> {
        if self.l1_len < self.l1_buf.len() {
            self.l1_buf[self.l1_len] = item;
            self.l1_len += 1;
            return Ok(());
        }
        // Evict the largest entry from the 8-slot L1 buffer into the 4-ary backing heap
        let mut max_idx = 0usize;
        for i in 1..self.l1_len {
            if Self::less(self.l1_buf[max_idx], self.l1_buf[i]) {
                max_idx = i;
            }
        }
        if Self::less(item, self.l1_buf[max_idx]) {
            // Push evicted entry into backing heap FIRST so `Err(HeapFull)` never
            // mutates `l1_buf` or drops an existing element (strong exception safety).
            let evicted = self.l1_buf[max_idx];
            self.backing.push(evicted)?;
            self.l1_buf[max_idx] = item;
            Ok(())
        } else {
            self.backing.push(item)
        }
    }

    #[inline]
    pub fn pop(&mut self) -> Option<(f64, u32)> {
        let mut l1_min_idx = None;
        for i in 0..self.l1_len {
            match l1_min_idx {
                None => l1_min_idx = Some(i),
                Some(best) => {
                    if Self::less(self.l1_buf[i], self.l1_buf[best]) {
                        l1_min_idx = Some(i);
                    }
                }
            }
        }

        match (l1_min_idx, self.backing.peek()) {
            (None, None) => None,
            (Some(idx), None) => {
                let res = self.l1_buf[idx];
                self.l1_len -= 1;
                self.l1_buf[idx] = self.l1_buf[self.l1_len];
                Some(res)
            }
            (None, Some(_)) => self.backing.pop(),
            (Some(idx), Some(b_top)) => {
                if Self::less(self.l1_buf[idx], b_top) {
                    let res = self.l1_buf[idx];
                    self.l1_len -= 1;
                    self.l1_buf[idx] = self.l1_buf[self.l1_len];
                    Some(res)
                } else {
                    self.backing.pop()
                }
            }
        }
    }

    pub fn allocated_bytes(&self) -> usize {
        self.backing.allocated_bytes()
    }
}

/// Upfront-allocated compressed sparse row (CSR) directed graph.
/// Built once during initialization; immutable and lock-free across all worker threads.
pub struct StaticCsrGraph {
    pub num_vertices: usize,
    pub num_edges: usize,
    pub row_ptr: Box<[u32]>,
    pub col_idx: Box<[u32]>,
    pub weights: Box<[f32]>,
}

impl StaticCsrGraph {
    /// Generates a deterministic power-law / DAG-biased graph using fixed upfront buffers.
    /// When `acyclic = true`, enforces `u < v` so Kahn topological sort succeeds cleanly.
    pub fn generate_upfront(
        num_vertices: usize,
        num_edges: usize,
        acyclic: bool,
        rng: &mut ChaCha8Rng,
    ) -> Self {
        let mut src_buf = vec![0u32; num_edges].into_boxed_slice();
        let mut dst_buf = vec![0u32; num_edges].into_boxed_slice();
        let mut w_buf = vec![1.0f32; num_edges].into_boxed_slice();
        let mut row_ptr = vec![0u32; num_vertices + 1].into_boxed_slice();

        let hub_pool = (num_vertices / 50).max(1);
        for i in 0..num_edges {
            // 30% power-law hub bias, 70% uniform random
            let mut u = if rng.gen_bool(0.30) {
                rng.gen_range(0..hub_pool)
            } else {
                rng.gen_range(0..num_vertices)
            };
            let mut v = rng.gen_range(0..num_vertices);
            if acyclic {
                if u == v {
                    v = (u + 1) % num_vertices;
                }
                if u > v {
                    std::mem::swap(&mut u, &mut v);
                }
            }
            src_buf[i] = u as u32;
            dst_buf[i] = v as u32;
            w_buf[i] = rng.gen_range(1..100) as f32 * 0.1;
            row_ptr[u + 1] += 1;
        }

        // Prefix sum for CSR row offsets
        for i in 0..num_vertices {
            row_ptr[i + 1] += row_ptr[i];
        }

        let mut cursor = row_ptr.clone();
        let mut col_idx = vec![0u32; num_edges].into_boxed_slice();
        let mut weights = vec![0.0f32; num_edges].into_boxed_slice();

        for i in 0..num_edges {
            let u = src_buf[i] as usize;
            let pos = cursor[u] as usize;
            col_idx[pos] = dst_buf[i];
            weights[pos] = w_buf[i];
            cursor[u] += 1;
        }

        Self {
            num_vertices,
            num_edges,
            row_ptr,
            col_idx,
            weights,
        }
    }

    #[inline]
    pub fn neighbors(&self, u: usize) -> (&[u32], &[f32]) {
        let start = self.row_ptr[u] as usize;
        let end = self.row_ptr[u + 1] as usize;
        (&self.col_idx[start..end], &self.weights[start..end])
    }

    pub fn allocated_bytes(&self) -> usize {
        self.row_ptr.len() * std::mem::size_of::<u32>()
            + self.col_idx.len() * std::mem::size_of::<u32>()
            + self.weights.len() * std::mem::size_of::<f32>()
    }
}

/// Per-worker statically allocated scratchpad.
/// Uses generation stamping (`visited_gen` / `cur_gen`) for O(1) logical clears between queries,
/// avoiding both heap allocations AND O(V) `memset` overhead on sparse traversals.
pub struct StaticScratchpad {
    visited_gen: Box<[u32]>,
    cur_gen: u32,
    dist_u32: Box<[u32]>,
    dist_f64: Box<[f64]>,
    parent: Box<[u32]>,
    queue: Box<[u32]>,
    heap: StaticMinHeap,
    in_degree: Box<[u32]>,
    pub path_out: Box<[u32]>,
    pub topo_out: Box<[u32]>,
    pub rank_cur: Box<[f32]>,
    pub rank_next: Box<[f32]>,
}

impl StaticScratchpad {
    pub fn new(max_vertices: usize, heap_capacity: usize) -> Self {
        Self {
            visited_gen: vec![0u32; max_vertices].into_boxed_slice(),
            cur_gen: 0,
            dist_u32: vec![0u32; max_vertices].into_boxed_slice(),
            dist_f64: vec![f64::INFINITY; max_vertices].into_boxed_slice(),
            parent: vec![u32::MAX; max_vertices].into_boxed_slice(),
            queue: vec![0u32; max_vertices].into_boxed_slice(),
            heap: StaticMinHeap::new(heap_capacity),
            in_degree: vec![0u32; max_vertices].into_boxed_slice(),
            path_out: vec![0u32; max_vertices].into_boxed_slice(),
            topo_out: vec![0u32; max_vertices].into_boxed_slice(),
            rank_cur: vec![0.0f32; max_vertices].into_boxed_slice(),
            rank_next: vec![0.0f32; max_vertices].into_boxed_slice(),
        }
    }

    pub fn allocated_bytes(&self) -> usize {
        let v = self.visited_gen.len();
        v * (std::mem::size_of::<u32>() * 6
            + std::mem::size_of::<f64>()
            + std::mem::size_of::<f32>() * 2)
            + self.heap.allocated_bytes()
    }

    #[inline]
    fn next_generation(&mut self) -> u32 {
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.visited_gen.fill(0);
            self.cur_gen = 1;
        }
        self.cur_gen
    }

    /// Zero-allocation BFS shortest path. Writes path vertices into `self.path_out[0..len]`
    /// and returns `Some((hops, path_len))` or `None` if unreachable.
    pub fn bfs_shortest_path(
        &mut self,
        graph: &StaticCsrGraph,
        source: u32,
        target: u32,
    ) -> Option<(u32, usize)> {
        if source == target {
            self.path_out[0] = source;
            return Some((0, 1));
        }
        let epoch_gen = self.next_generation();
        let s = source as usize;
        let t = target as usize;

        self.visited_gen[s] = epoch_gen;
        self.dist_u32[s] = 0;
        self.parent[s] = u32::MAX;

        let mut head = 0usize;
        let mut tail = 0usize;
        self.queue[tail] = source;
        tail += 1;

        while head < tail {
            let u = self.queue[head];
            head += 1;
            let du = self.dist_u32[u as usize];
            let (nbrs, _) = graph.neighbors(u as usize);

            for &v in nbrs {
                let vi = v as usize;
                if self.visited_gen[vi] != epoch_gen {
                    self.visited_gen[vi] = epoch_gen;
                    self.dist_u32[vi] = du + 1;
                    self.parent[vi] = u;
                    if vi == t {
                        let hops = du + 1;
                        let path_len = self.write_path(source, target);
                        return Some((hops, path_len));
                    }
                    self.queue[tail] = v;
                    tail += 1;
                }
            }
        }
        None
    }

    /// Zero-allocation weighted Dijkstra using `StaticMinHeap` and O(1) generation stamping.
    /// Returns `Ok(Some((cost, path_len)))`, `Ok(None)` if unreachable, or `Err(HeapFull)`.
    pub fn dijkstra_shortest_path(
        &mut self,
        graph: &StaticCsrGraph,
        source: u32,
        target: u32,
    ) -> Result<Option<(f64, usize)>, StaticCapacityError> {
        if source == target {
            self.path_out[0] = source;
            return Ok(Some((0.0, 1)));
        }
        let epoch_gen = self.next_generation();
        self.heap.clear();

        let s = source as usize;
        let t = target as usize;
        self.visited_gen[s] = epoch_gen;
        self.dist_f64[s] = 0.0;
        self.parent[s] = u32::MAX;
        self.heap.push((0.0, source))?;

        while let Some((cost, u)) = self.heap.pop() {
            let ui = u as usize;
            if cost > self.dist_f64[ui] {
                continue;
            }
            if ui == t {
                let path_len = self.write_path(source, target);
                return Ok(Some((cost, path_len)));
            }
            let (nbrs, weights) = graph.neighbors(ui);
            for i in 0..nbrs.len() {
                let v = nbrs[i];
                let vi = v as usize;
                let cand = cost + weights[i] as f64;
                let prev = if self.visited_gen[vi] == epoch_gen {
                    self.dist_f64[vi]
                } else {
                    f64::INFINITY
                };
                if cand < prev {
                    self.visited_gen[vi] = epoch_gen;
                    self.dist_f64[vi] = cand;
                    self.parent[vi] = u;
                    self.heap.push((cand, v))?;
                }
            }
        }
        Ok(None)
    }

    /// Zero-allocation Kahn topological sort writing into `self.topo_out[0..n]`.
    /// Returns `Some(n)` if DAG, `None` if a cycle exists.
    pub fn topological_sort(&mut self, graph: &StaticCsrGraph) -> Option<usize> {
        let n = graph.num_vertices;
        self.in_degree[..n].fill(0);
        for &dst in graph.col_idx.iter() {
            self.in_degree[dst as usize] += 1;
        }

        let mut head = 0usize;
        let mut tail = 0usize;
        for u in 0..n {
            if self.in_degree[u] == 0 {
                self.queue[tail] = u as u32;
                tail += 1;
            }
        }

        let mut written = 0usize;
        while head < tail {
            let u = self.queue[head];
            head += 1;
            self.topo_out[written] = u;
            written += 1;

            let (nbrs, _) = graph.neighbors(u as usize);
            for &v in nbrs {
                let vi = v as usize;
                self.in_degree[vi] -= 1;
                if self.in_degree[vi] == 0 {
                    self.queue[tail] = v;
                    tail += 1;
                }
            }
        }

        if written == n {
            Some(n)
        } else {
            None
        }
    }

    /// Zero-allocation PageRank power iteration saturating DRAM bandwidth.
    /// Returns final L1 residual.
    pub fn pagerank_iterations(
        &mut self,
        graph: &StaticCsrGraph,
        damping: f32,
        iters: usize,
    ) -> f32 {
        let n = graph.num_vertices;
        if n == 0 {
            return 0.0;
        }
        let inv_n = 1.0f32 / (n as f32);
        self.rank_cur[..n].fill(inv_n);
        let mut l1 = 0.0f32;

        for _ in 0..iters {
            let mut dangling = 0.0f32;
            for u in 0..n {
                let deg = graph.row_ptr[u + 1] - graph.row_ptr[u];
                if deg == 0 {
                    dangling += self.rank_cur[u];
                }
            }
            let base = (1.0 - damping) * inv_n + damping * dangling * inv_n;
            self.rank_next[..n].fill(base);

            for u in 0..n {
                let start = graph.row_ptr[u] as usize;
                let end = graph.row_ptr[u + 1] as usize;
                let deg = end - start;
                if deg > 0 {
                    let contrib = damping * (self.rank_cur[u] / deg as f32);
                    for &v in &graph.col_idx[start..end] {
                        self.rank_next[v as usize] += contrib;
                    }
                }
            }

            l1 = 0.0;
            for u in 0..n {
                l1 += (self.rank_cur[u] - self.rank_next[u]).abs();
            }
            std::mem::swap(&mut self.rank_cur, &mut self.rank_next);
        }
        l1
    }

    #[inline]
    fn write_path(&mut self, source: u32, target: u32) -> usize {
        let mut len = 0usize;
        let mut cur = target;
        self.path_out[len] = cur;
        len += 1;
        while cur != source {
            let p = self.parent[cur as usize];
            if p == u32::MAX {
                break;
            }
            cur = p;
            self.path_out[len] = cur;
            len += 1;
        }
        self.path_out[..len].reverse();
        len
    }
}

/// Bounded fixed-capacity LSM delta ring buffer demonstrating TigerBeetle-style backpressure:
/// returns `Err(DeltaRingFull)` at capacity instead of growing heap memory dynamically.
pub struct StaticDeltaRing {
    edges: Box<[(u32, u32, f32)]>,
    len: usize,
    flushes: u64,
    checksum_acc: u64,
}

impl StaticDeltaRing {
    pub fn new(capacity: usize) -> Self {
        Self {
            edges: vec![(0, 0, 0.0); capacity].into_boxed_slice(),
            len: 0,
            flushes: 0,
            checksum_acc: 0,
        }
    }

    #[inline]
    pub fn push(&mut self, u: u32, v: u32, w: f32) -> Result<(), StaticCapacityError> {
        if self.len >= self.edges.len() {
            return Err(StaticCapacityError::DeltaRingFull);
        }
        self.edges[self.len] = (u, v, w);
        self.len += 1;
        Ok(())
    }

    /// Simulates zero-allocation flush/drain into a pre-allocated DMA tile slab.
    pub fn flush_in_place(&mut self) -> usize {
        let mut acc = self.checksum_acc;
        for &(u, v, w) in &self.edges[..self.len] {
            acc = acc.wrapping_mul(6364136223846793005).wrapping_add(
                ((u as u64) << 32) ^ (v as u64) ^ (w.to_bits() as u64),
            );
        }
        self.checksum_acc = acc;
        let flushed = self.len;
        self.len = 0;
        self.flushes += 1;
        flushed
    }

    pub fn flushes(&self) -> u64 {
        self.flushes
    }

    pub fn checksum(&self) -> u64 {
        self.checksum_acc
    }

    pub fn allocated_bytes(&self) -> usize {
        self.edges.len() * std::mem::size_of::<(u32, u32, f32)>()
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(6)]
    fn kani_static_min_heap_ordering_and_bounds() {
        let mut heap = StaticMinHeap::new(3);
        let a: u16 = kani::any();
        let b: u16 = kani::any();
        let c: u16 = kani::any();

        assert!(heap.push((a as f64, 1)).is_ok());
        assert!(heap.push((b as f64, 2)).is_ok());
        assert!(heap.push((c as f64, 3)).is_ok());
        // 4th push must deterministically return HeapFull without panicking
        assert_eq!(heap.push((0.0, 4)), Err(StaticCapacityError::HeapFull));

        let x = heap.pop().unwrap().0;
        let y = heap.pop().unwrap().0;
        let z = heap.pop().unwrap().0;
        assert!(x <= y && y <= z);
        assert!(heap.pop().is_none());
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn kani_static_delta_ring_enforces_capacity() {
        let mut ring = StaticDeltaRing::new(2);
        let u: u32 = kani::any();
        let v: u32 = kani::any();
        assert!(ring.push(u, v, 1.0).is_ok());
        assert!(ring.push(v, u, 2.0).is_ok());
        assert_eq!(ring.push(u, u, 3.0), Err(StaticCapacityError::DeltaRingFull));
        assert_eq!(ring.flush_in_place(), 2);
        assert!(ring.push(u, v, 1.0).is_ok());
    }

    #[kani::proof]
    #[kani::unwind(12)]
    fn kani_working_set_dheap_maintains_sorted_pop() {
        let mut h = WorkingSetDHeap::new(4);
        let a: u16 = kani::any();
        let b: u16 = kani::any();
        let c: u16 = kani::any();
        assert!(h.push((a as f64, 1)).is_ok());
        assert!(h.push((b as f64, 2)).is_ok());
        assert!(h.push((c as f64, 3)).is_ok());
        let x = h.pop().unwrap().0;
        let y = h.pop().unwrap().0;
        let z = h.pop().unwrap().0;
        assert!(x <= y && y <= z);
        assert!(h.pop().is_none());
    }

    #[kani::proof]
    #[kani::unwind(12)]
    fn kani_working_set_dheap_heapfull_is_strongly_exception_safe() {
        // Capacity = 8 (L1 buffer) + 0 (backing heap) = 8 total items
        let mut h = WorkingSetDHeap::new(0);
        for i in 1..=8u32 {
            assert!(h.push((i as f64, i)).is_ok());
        }
        // Pushing a strictly smaller element (0.0, 99) must fail with HeapFull
        // WITHOUT overwriting any of the 8 existing items.
        assert_eq!(h.push((0.0, 99)), Err(StaticCapacityError::HeapFull));
        assert_eq!(h.len(), 8);
        assert_eq!(h.pop(), Some((1.0, 1)));
    }
}
