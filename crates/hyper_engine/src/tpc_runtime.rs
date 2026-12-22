//! Pure Shared-Nothing Thread-Per-Core (TPC) Runtime & Partitioned Graph Engine.
//!
//! Eliminates Rayon work-stealing, task migration misses, condvar wake jitter, and MESI
//! false sharing:
//!   - Every physical P-core `c in 0..C` owns an exclusive vertex partition `V_c = {v | v % C == c}`,
//!     its own private adjacency shard, and its own private scratchpad buffers.
//!   - Cores NEVER read or write another core's partition state directly.
//!   - All cross-core frontier hops and PageRank mass updates travel exclusively over
//!     128-byte cache-line-aligned (`#[repr(align(128))]`), bounded lock-free SPSC rings
//!     (`SpscRing<T>`) performing strictly **zero runtime heap allocations**.

use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::thread;

/// 128-byte cache-line wrapper preventing MESI/MOESI false sharing on both x86_64 (64B)
/// and Apple Silicon M-series (128B) L1/L2 lines.
#[repr(align(128))]
pub struct CacheLinePadded<T> {
    pub value: T,
}

impl<T> CacheLinePadded<T> {
    pub const fn new(value: T) -> Self {
        Self { value }
    }
}

/// Upfront-allocated, bounded, lock-free Single-Producer Single-Consumer (SPSC) ring buffer.
/// Producer exclusively updates `tail`; consumer exclusively updates `head` on a separate
/// 128-byte cache line. Performs strictly zero heap allocations after `new()`.
pub struct SpscRing<T> {
    head: CacheLinePadded<AtomicUsize>,
    tail: CacheLinePadded<AtomicUsize>,
    mask: usize,
    buf: Box<[UnsafeCell<MaybeUninit<T>>]>,
}

// SAFETY: `SpscRing<T>` enforces single-producer (`tail`) and single-consumer (`head`) ownership
// with Acquire/Release memory ordering, transferring `T: Send` values exclusively across cores.
unsafe impl<T: Send> Send for SpscRing<T> {}
unsafe impl<T: Send> Sync for SpscRing<T> {}

impl<T> SpscRing<T> {
    /// Allocates a ring buffer rounded up to the next power of two (`>= 2`).
    pub fn new(min_capacity: usize) -> Self {
        let cap = min_capacity.max(2).next_power_of_two();
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(UnsafeCell::new(MaybeUninit::uninit()));
        }
        Self {
            head: CacheLinePadded::new(AtomicUsize::new(0)),
            tail: CacheLinePadded::new(AtomicUsize::new(0)),
            mask: cap - 1,
            buf: slots.into_boxed_slice(),
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.mask + 1
    }

    #[inline]
    pub fn len(&self) -> usize {
        let t = self.tail.value.load(Ordering::Acquire);
        let h = self.head.value.load(Ordering::Acquire);
        t.wrapping_sub(h)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.len() >= self.capacity()
    }

    /// Producer-only non-blocking push. Returns `Err(val)` if ring is at capacity.
    #[inline]
    pub fn try_push(&self, val: T) -> Result<(), T> {
        let tail = self.tail.value.load(Ordering::Relaxed);
        let head = self.head.value.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= self.capacity() {
            return Err(val);
        }
        let idx = tail & self.mask;
        // SAFETY: Producer exclusively owns slot `idx` while `tail - head < capacity`.
        unsafe {
            (*self.buf[idx].get()).write(val);
        }
        self.tail.value.store(tail.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    /// Consumer-only non-blocking pop. Returns `None` if ring is empty.
    #[inline]
    pub fn try_pop(&self) -> Option<T> {
        let head = self.head.value.load(Ordering::Relaxed);
        let tail = self.tail.value.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let idx = head & self.mask;
        // SAFETY: Consumer exclusively reads initialized slot `idx` published by producer Release.
        let val = unsafe { (*self.buf[idx].get()).assume_init_read() };
        self.head.value.store(head.wrapping_add(1), Ordering::Release);
        Some(val)
    }
}

impl<T> Drop for SpscRing<T> {
    fn drop(&mut self) {
        while self.try_pop().is_some() {}
    }
}

/// Pins the calling OS thread to physical core `core_id` (best-effort on Linux; no-op fallback
/// in restricted containers or platforms without hard affinity syscalls).
pub fn pin_current_thread_to_core(core_id: usize) -> bool {
    #[cfg(target_os = "linux")]
    unsafe {
        let mut cpuset: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut cpuset);
        libc::CPU_SET(core_id % libc::CPU_SETSIZE as usize, &mut cpuset);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &cpuset) == 0
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = core_id;
        true
    }
}

/// Returns recommended physical P-core worker count (`1..=10` on Apple Silicon, physical cores
/// capped cleanly on general hosts).
pub fn recommended_tpc_cores() -> usize {
    let avail = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    #[cfg(target_os = "macos")]
    {
        avail.min(10)
    }
    #[cfg(not(target_os = "macos"))]
    {
        avail.min(16)
    }
}

#[inline]
pub const fn owner_core_of(vertex: u32, num_cores: usize) -> usize {
    (vertex as usize) % num_cores
}

#[inline]
pub const fn local_index_of(vertex: u32, num_cores: usize) -> usize {
    (vertex as usize) / num_cores
}

#[inline]
pub const fn global_vertex_of(core_id: usize, local_idx: usize, num_cores: usize) -> u32 {
    (local_idx * num_cores + core_id) as u32
}

/// Core-private adjacency shard owned exclusively by a single TPC worker thread.
#[derive(Clone, Debug)]
struct CorePartitionShard {
    core_id: usize,
    num_cores: usize,
    local_adj: Vec<Vec<(u32, f32)>>,
}

impl CorePartitionShard {
    #[inline]
    fn local_vertex_count(&self) -> usize {
        self.local_adj.len()
    }
}

#[derive(Clone, Copy, Debug)]
struct BfsHopMsg {
    dst_global: u32,
    dist: u32,
    parent_global: u32,
}

#[derive(Clone, Copy, Debug)]
struct RankMassMsg {
    dst_global: u32,
    mass: f32,
}

/// Pure Shared-Nothing Thread-Per-Core (TPC) Partitioned Graph Engine.
///
/// - Zero Rayon work-stealing, zero shared locks (`Mutex`/`RwLock`), zero cross-core direct reads.
/// - Vertex `v` is owned exclusively by core `v % num_cores`.
/// - Multi-hop traversals and PageRank scatter execute via dedicated `SpscRing` message channels.
pub struct PureTpcGraphEngine {
    num_vertices: usize,
    num_cores: usize,
    shards: Vec<CorePartitionShard>,
}

impl PureTpcGraphEngine {
    pub fn from_edges(
        num_vertices: usize,
        num_cores: usize,
        edges: &[(u32, u32, f32)],
    ) -> Self {
        let c = num_cores.max(1).min(num_vertices.max(1));
        let mut shards = Vec::with_capacity(c);
        for cid in 0..c {
            let local_n = if num_vertices > cid {
                (num_vertices - cid + c - 1) / c
            } else {
                0
            };
            shards.push(CorePartitionShard {
                core_id: cid,
                num_cores: c,
                local_adj: vec![Vec::new(); local_n],
            });
        }

        for &(u, v, w) in edges {
            if (u as usize) < num_vertices && (v as usize) < num_vertices {
                let cid = owner_core_of(u, c);
                let lidx = local_index_of(u, c);
                shards[cid].local_adj[lidx].push((v, w));
            }
        }

        Self {
            num_vertices,
            num_cores: c,
            shards,
        }
    }

    pub fn num_vertices(&self) -> usize {
        self.num_vertices
    }

    pub fn num_cores(&self) -> usize {
        self.num_cores
    }

    /// Pure Shared-Nothing BFS shortest path using `C x C` lock-free `SpscRing` frontier channels
    /// and deterministic lock-free BSP superstep synchronization (zero startup races, zero mutexes).
    /// Returns `(path, total_spsc_messages_transferred)`.
    pub fn shortest_path_tpc(&self, source: u32, target: u32) -> (Option<Vec<u32>>, u64) {
        let s = source as usize;
        let t = target as usize;
        if s >= self.num_vertices || t >= self.num_vertices {
            return (None, 0);
        }
        if source == target {
            return (Some(vec![source]), 0);
        }

        let c = self.num_cores;
        let ring_cap = (self.num_vertices / c).max(64).next_power_of_two();
        let mesh: Vec<Vec<SpscRing<BfsHopMsg>>> = (0..c)
            .map(|_| (0..c).map(|_| SpscRing::new(ring_cap)).collect())
            .collect();

        let phase_step = AtomicUsize::new(0);
        let phase_done = AtomicUsize::new(0);
        let core_has_work: Vec<CacheLinePadded<AtomicBool>> = (0..c)
            .map(|_| CacheLinePadded::new(AtomicBool::new(false)))
            .collect();

        let per_core_parents: Vec<(Vec<(u32, u32)>, u64)> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(c);
            for cid in 0..c {
                let shard = self.shards[cid].clone();
                let mesh_ref = &mesh;
                let step_ref = &phase_step;
                let done_ref = &phase_done;
                let work_ref = &core_has_work;

                handles.push(scope.spawn(move || {
                    let _ = pin_current_thread_to_core(shard.core_id);
                    let sc = shard.num_cores;
                    let local_n = shard.local_vertex_count();
                    let mut dist = vec![u32::MAX; local_n];
                    let mut parent = vec![u32::MAX; local_n];
                    let mut local_q = VecDeque::new();
                    let mut overflow: Vec<VecDeque<BfsHopMsg>> = vec![VecDeque::new(); sc];
                    let mut msgs_sent = 0u64;
                    let mut expected_step = 0usize;

                    let sync_superstep = |step: &mut usize| {
                        let target_step = *step + 1;
                        let arrived = done_ref.fetch_add(1, Ordering::AcqRel) + 1;
                        if arrived == sc {
                            done_ref.store(0, Ordering::Release);
                            step_ref.store(target_step, Ordering::Release);
                        } else {
                            while step_ref.load(Ordering::Acquire) < target_step {
                                std::hint::spin_loop();
                            }
                        }
                        *step = target_step;
                    };

                    if owner_core_of(source, sc) == shard.core_id {
                        let lidx = local_index_of(source, sc);
                        dist[lidx] = 0;
                        local_q.push_back(lidx);
                    }

                    loop {
                        // 1. Expand all currently queued core-local frontier vertices
                        while let Some(u_loc) = local_q.pop_front() {
                            let u_glob = global_vertex_of(shard.core_id, u_loc, sc);
                            let next_d = dist[u_loc] + 1;
                            for &(v_glob, _) in &shard.local_adj[u_loc] {
                                let dst_core = owner_core_of(v_glob, sc);
                                if dst_core == shard.core_id {
                                    let v_loc = local_index_of(v_glob, sc);
                                    if next_d < dist[v_loc] {
                                        dist[v_loc] = next_d;
                                        parent[v_loc] = u_glob;
                                        local_q.push_back(v_loc);
                                    }
                                } else {
                                    let msg = BfsHopMsg {
                                        dst_global: v_glob,
                                        dist: next_d,
                                        parent_global: u_glob,
                                    };
                                    if overflow[dst_core].is_empty()
                                        && mesh_ref[shard.core_id][dst_core].try_push(msg).is_ok()
                                    {
                                        msgs_sent += 1;
                                    } else {
                                        overflow[dst_core].push_back(msg);
                                    }
                                }
                            }
                            // Drain incoming SPSC rings incrementally so bounded rings never stall
                            for peer in 0..sc {
                                if peer != shard.core_id {
                                    while let Some(msg) = mesh_ref[peer][shard.core_id].try_pop() {
                                        let lidx = local_index_of(msg.dst_global, sc);
                                        if msg.dist < dist[lidx] {
                                            dist[lidx] = msg.dist;
                                            parent[lidx] = msg.parent_global;
                                            local_q.push_back(lidx);
                                        }
                                    }
                                }
                            }
                        }

                        // 2. Drain any remaining core-private overflow while draining incoming SPSC rings
                        loop {
                            let mut any_left = false;
                            for dst_core in 0..sc {
                                if dst_core == shard.core_id {
                                    continue;
                                }
                                while let Some(&front) = overflow[dst_core].front() {
                                    if mesh_ref[shard.core_id][dst_core].try_push(front).is_ok() {
                                        overflow[dst_core].pop_front();
                                        msgs_sent += 1;
                                    } else {
                                        any_left = true;
                                        break;
                                    }
                                }
                            }
                            for peer in 0..sc {
                                if peer != shard.core_id {
                                    while let Some(msg) = mesh_ref[peer][shard.core_id].try_pop() {
                                        let lidx = local_index_of(msg.dst_global, sc);
                                        if msg.dist < dist[lidx] {
                                            dist[lidx] = msg.dist;
                                            parent[lidx] = msg.parent_global;
                                            local_q.push_back(lidx);
                                        }
                                    }
                                }
                            }
                            if !any_left {
                                break;
                            }
                            thread::yield_now();
                        }

                        // Superstep barrier A: all producers finished pushing this wave's messages
                        sync_superstep(&mut expected_step);

                        // 3. Final inbox drain for this superstep
                        for peer in 0..sc {
                            if peer != shard.core_id {
                                while let Some(msg) = mesh_ref[peer][shard.core_id].try_pop() {
                                    let lidx = local_index_of(msg.dst_global, sc);
                                    if msg.dist < dist[lidx] {
                                        dist[lidx] = msg.dist;
                                        parent[lidx] = msg.parent_global;
                                        local_q.push_back(lidx);
                                    }
                                }
                            }
                        }

                        work_ref[shard.core_id]
                            .value
                            .store(!local_q.is_empty(), Ordering::Release);

                        // Superstep barrier B: global quiescence check across all cores
                        sync_superstep(&mut expected_step);

                        let any_active = (0..sc)
                            .any(|k| work_ref[k].value.load(Ordering::Acquire));
                        if !any_active {
                            break;
                        }
                    }

                    let mut pairs = Vec::new();
                    for lidx in 0..local_n {
                        if parent[lidx] != u32::MAX {
                            pairs.push((global_vertex_of(shard.core_id, lidx, sc), parent[lidx]));
                        }
                    }
                    (pairs, msgs_sent)
                }));
            }
            handles.into_iter().map(|h| h.join().expect("TPC worker")).collect()
        });

        let mut global_parent = vec![u32::MAX; self.num_vertices];
        let mut total_msgs = 0u64;
        for (pairs, sent) in per_core_parents {
            total_msgs += sent;
            for (v, p) in pairs {
                global_parent[v as usize] = p;
            }
        }

        if global_parent[t] == u32::MAX {
            return (None, total_msgs);
        }

        let mut path = Vec::new();
        let mut cur = target;
        while cur != u32::MAX {
            path.push(cur);
            if cur == source {
                break;
            }
            cur = global_parent[cur as usize];
        }
        path.reverse();
        if path.first() == Some(&source) {
            (Some(path), total_msgs)
        } else {
            (None, total_msgs)
        }
    }

    /// Pure Shared-Nothing PageRank executing across `num_cores` pinned threads with zero mutexes.
    /// Outgoing contributions are exchanged strictly via `SpscRing<RankMassMsg>` channels.
    pub fn pagerank_tpc(&self, damping: f32, max_iters: usize, tol: f32) -> (Vec<f32>, u64) {
        let n = self.num_vertices;
        if n == 0 {
            return (Vec::new(), 0);
        }
        let c = self.num_cores;
        let inv_n = 1.0f32 / (n as f32);
        let ring_cap = (n / c).max(64).next_power_of_two();
        let mesh: Vec<Vec<SpscRing<RankMassMsg>>> = (0..c)
            .map(|_| (0..c).map(|_| SpscRing::new(ring_cap)).collect())
            .collect();

        let phase_step = AtomicUsize::new(0);
        let phase_done = AtomicUsize::new(0);
        let dangling_slots: Vec<CacheLinePadded<AtomicU32>> = (0..c)
            .map(|_| CacheLinePadded::new(AtomicU32::new(0.0f32.to_bits())))
            .collect();
        let l1_slots: Vec<CacheLinePadded<AtomicU32>> = (0..c)
            .map(|_| CacheLinePadded::new(AtomicU32::new(0.0f32.to_bits())))
            .collect();

        let core_outputs: Vec<(Vec<(u32, f32)>, u64)> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(c);
            for cid in 0..c {
                let shard = self.shards[cid].clone();
                let mesh_ref = &mesh;
                let step_ref = &phase_step;
                let done_ref = &phase_done;
                let dang_ref = &dangling_slots;
                let l1_ref = &l1_slots;

                handles.push(scope.spawn(move || {
                    let _ = pin_current_thread_to_core(shard.core_id);
                    let sc = shard.num_cores;
                    let local_n = shard.local_vertex_count();
                    let mut rank = vec![inv_n; local_n];
                    let mut next_rank = vec![0.0f32; local_n];
                    let mut msgs_sent = 0u64;
                    let mut expected_step = 0usize;

                    let sync_superstep = |step: &mut usize| {
                        let target_step = *step + 1;
                        let arrived = done_ref.fetch_add(1, Ordering::AcqRel) + 1;
                        if arrived == sc {
                            done_ref.store(0, Ordering::Release);
                            step_ref.store(target_step, Ordering::Release);
                        } else {
                            while step_ref.load(Ordering::Acquire) < target_step {
                                std::hint::spin_loop();
                            }
                        }
                        *step = target_step;
                    };

                    for _iter in 0..max_iters {
                        let mut local_dangling = 0.0f32;
                        for u_loc in 0..local_n {
                            if shard.local_adj[u_loc].is_empty() {
                                local_dangling += rank[u_loc];
                            }
                        }
                        dang_ref[shard.core_id]
                            .value
                            .store(local_dangling.to_bits(), Ordering::Release);
                        sync_superstep(&mut expected_step);

                        let total_dangling: f32 = (0..sc)
                            .map(|k| f32::from_bits(dang_ref[k].value.load(Ordering::Acquire)))
                            .sum();
                        let base = (1.0 - damping) * inv_n + damping * total_dangling * inv_n;
                        next_rank.fill(base);

                        let mut overflow: Vec<VecDeque<RankMassMsg>> = vec![VecDeque::new(); sc];
                        for u_loc in 0..local_n {
                            let deg = shard.local_adj[u_loc].len();
                            if deg > 0 {
                                let mass = damping * (rank[u_loc] / deg as f32);
                                for &(v_glob, _) in &shard.local_adj[u_loc] {
                                    let dst_core = owner_core_of(v_glob, sc);
                                    if dst_core == shard.core_id {
                                        next_rank[local_index_of(v_glob, sc)] += mass;
                                    } else {
                                        let msg = RankMassMsg { dst_global: v_glob, mass };
                                        if overflow[dst_core].is_empty()
                                            && mesh_ref[shard.core_id][dst_core].try_push(msg).is_ok()
                                        {
                                            msgs_sent += 1;
                                        } else {
                                            overflow[dst_core].push_back(msg);
                                        }
                                    }
                                }
                            }
                            for peer in 0..sc {
                                if peer != shard.core_id {
                                    while let Some(m) = mesh_ref[peer][shard.core_id].try_pop() {
                                        next_rank[local_index_of(m.dst_global, sc)] += m.mass;
                                    }
                                }
                            }
                        }

                        loop {
                            let mut any_left = false;
                            for dst_core in 0..sc {
                                if dst_core == shard.core_id {
                                    continue;
                                }
                                while let Some(&front) = overflow[dst_core].front() {
                                    if mesh_ref[shard.core_id][dst_core].try_push(front).is_ok() {
                                        overflow[dst_core].pop_front();
                                        msgs_sent += 1;
                                    } else {
                                        any_left = true;
                                        break;
                                    }
                                }
                            }
                            for peer in 0..sc {
                                if peer != shard.core_id {
                                    while let Some(m) = mesh_ref[peer][shard.core_id].try_pop() {
                                        next_rank[local_index_of(m.dst_global, sc)] += m.mass;
                                    }
                                }
                            }
                            if !any_left {
                                break;
                            }
                            thread::yield_now();
                        }

                        sync_superstep(&mut expected_step);

                        for peer in 0..sc {
                            if peer != shard.core_id {
                                while let Some(m) = mesh_ref[peer][shard.core_id].try_pop() {
                                    next_rank[local_index_of(m.dst_global, sc)] += m.mass;
                                }
                            }
                        }

                        let mut local_l1 = 0.0f32;
                        for i in 0..local_n {
                            local_l1 += (rank[i] - next_rank[i]).abs();
                        }
                        l1_ref[shard.core_id]
                            .value
                            .store(local_l1.to_bits(), Ordering::Release);
                        std::mem::swap(&mut rank, &mut next_rank);

                        sync_superstep(&mut expected_step);

                        let total_l1: f32 = (0..sc)
                            .map(|k| f32::from_bits(l1_ref[k].value.load(Ordering::Acquire)))
                            .sum();
                        if total_l1 < tol {
                            break;
                        }
                    }

                    let mut out = Vec::with_capacity(local_n);
                    for lidx in 0..local_n {
                        out.push((global_vertex_of(shard.core_id, lidx, sc), rank[lidx]));
                    }
                    (out, msgs_sent)
                }));
            }
            handles.into_iter().map(|h| h.join().expect("TPC PageRank worker")).collect()
        });

        let mut final_rank = vec![0.0f32; n];
        let mut total_msgs = 0u64;
        for (pairs, sent) in core_outputs {
            total_msgs += sent;
            for (v, r) in pairs {
                final_rank[v as usize] = r;
            }
        }
        (final_rank, total_msgs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spsc_ring_fifo_capacity_and_wraparound() {
        let ring = SpscRing::<u32>::new(4);
        assert_eq!(ring.capacity(), 4);
        assert!(ring.is_empty());
        assert_eq!(ring.try_pop(), None);

        for i in 0..4 {
            assert_eq!(ring.try_push(i * 10), Ok(()));
        }
        assert!(ring.is_full());
        assert_eq!(ring.try_push(99), Err(99));

        assert_eq!(ring.try_pop(), Some(0));
        assert_eq!(ring.try_pop(), Some(10));
        assert_eq!(ring.try_push(40), Ok(()));
        assert_eq!(ring.try_push(50), Ok(()));
        assert_eq!(ring.try_pop(), Some(20));
        assert_eq!(ring.try_pop(), Some(30));
        assert_eq!(ring.try_pop(), Some(40));
        assert_eq!(ring.try_pop(), Some(50));
        assert!(ring.is_empty());
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(6)]
    fn kani_spsc_ring_fifo_and_bounds() {
        let ring = SpscRing::<u16>::new(2);
        let a: u16 = kani::any();
        let b: u16 = kani::any();
        let c: u16 = kani::any();

        assert_eq!(ring.try_push(a), Ok(()));
        assert_eq!(ring.try_push(b), Ok(()));
        assert_eq!(ring.try_push(c), Err(c));
        assert_eq!(ring.try_pop(), Some(a));
        assert_eq!(ring.try_push(c), Ok(()));
        assert_eq!(ring.try_pop(), Some(b));
        assert_eq!(ring.try_pop(), Some(c));
        assert_eq!(ring.try_pop(), None);
    }

    #[kani::proof]
    fn kani_tpc_owner_partition_bijection() {
        let v: u32 = kani::any();
        let cores: usize = kani::any();
        kani::assume(cores >= 1 && cores <= 16 && v < 10_000);

        let cid = owner_core_of(v, cores);
        let lidx = local_index_of(v, cores);
        assert!(cid < cores);
        assert_eq!(global_vertex_of(cid, lidx, cores), v);
    }
}
