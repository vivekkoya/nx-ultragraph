use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::sync::Arc;
use numpy::PyArray2;
use parking_lot::RwLock;
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use hyper_engine::{pin_current_thread_to_core, recommended_tpc_cores};
use ultragraph::{
    CsmGraph, DynamicGraph, Freezable, GraphMut, PathfindingGraphAlgorithms,
    TopologicalGraphAlgorithms, Unfreezable,
};

enum GraphPhase {
    Mutable(DynamicGraph<usize, f64>),
    Frozen(Arc<CsmGraph<usize, f64>>),
}

struct GraphCore {
    directed: bool,
    phase: GraphPhase,
    idx_to_py: Vec<Option<Py<PyAny>>>,
    hash_buckets: HashMap<isize, Vec<usize>>,
    /// Synchronized weighted adjacency lists (out & in) for Dijkstra, Bellman-Ford,
    /// all-pairs/single-target traversals, and lossless `convert_to_nx` round-tripping.
    out_adj: Vec<Vec<(usize, f64)>>,
    in_adj: Vec<Vec<(usize, f64)>>,
    /// v21 `RadixGraph` Snapshot-Log: O(1) incremental edge appends buffered without
    /// unfreezing `CsmGraph` until compaction or a `CsmGraph` topology query runs.
    snapshot_log: Vec<(usize, usize, f64)>,
    has_self_loop: bool,
    freeze_count: u64,
}

#[derive(Copy, Clone)]
struct HeapState {
    cost: f64,
    node: usize,
}

impl PartialEq for HeapState {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits() && self.node == other.node
    }
}
impl Eq for HeapState {}

impl Ord for HeapState {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.node.cmp(&self.node))
    }
}

impl PartialOrd for HeapState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Copy, Clone)]
struct BrandesHeapState {
    cost: f64,
    seq: u64,
    pred: usize,
    node: usize,
}

impl PartialEq for BrandesHeapState {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits() && self.seq == other.seq
    }
}
impl Eq for BrandesHeapState {}

impl Ord for BrandesHeapState {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

impl PartialOrd for BrandesHeapState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Copy, Clone)]
struct BidirHeapState {
    cost: f64,
    seq: u64,
    node: usize,
}

impl PartialEq for BidirHeapState {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits() && self.seq == other.seq
    }
}
impl Eq for BidirHeapState {}

impl Ord for BidirHeapState {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

impl PartialOrd for BidirHeapState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

enum SpError {
    NegativeWeight,
    NegativeCycle,
    InvalidMethod(String),
}

impl GraphCore {
    fn ensure_frozen(&mut self) -> Arc<CsmGraph<usize, f64>> {
        if !self.snapshot_log.is_empty() {
            let _ = self.ensure_mutable();
        }
        match &self.phase {
            GraphPhase::Frozen(csm) => Arc::clone(csm),
            GraphPhase::Mutable(_) => {
                let prev = std::mem::replace(
                    &mut self.phase,
                    GraphPhase::Mutable(DynamicGraph::new()),
                );
                if let GraphPhase::Mutable(dyn_g) = prev {
                    let frozen = Arc::new(dyn_g.freeze());
                    self.phase = GraphPhase::Frozen(Arc::clone(&frozen));
                    self.freeze_count += 1;
                    frozen
                } else {
                    unreachable!()
                }
            }
        }
    }

    fn ensure_mutable(&mut self) -> &mut DynamicGraph<usize, f64> {
        if let GraphPhase::Frozen(_) = &self.phase {
            let prev = std::mem::replace(
                &mut self.phase,
                GraphPhase::Mutable(DynamicGraph::new()),
            );
            if let GraphPhase::Frozen(csm) = prev {
                let owned = Arc::try_unwrap(csm).unwrap_or_else(|arc| (*arc).clone());
                self.phase = GraphPhase::Mutable(owned.unfreeze());
            }
        }
        let pending = std::mem::take(&mut self.snapshot_log);
        match &mut self.phase {
            GraphPhase::Mutable(dyn_g) => {
                for (u, v, w) in pending {
                    let _ = dyn_g.add_edge(u, v, w);
                }
                dyn_g
            }
            GraphPhase::Frozen(_) => unreachable!(),
        }
    }

    fn ensure_adj_len(&mut self, len: usize) {
        if self.out_adj.len() < len {
            self.out_adj.resize_with(len, Vec::new);
            self.in_adj.resize_with(len, Vec::new);
        }
    }

    fn upsert_directed_adj(&mut self, u: usize, v: usize, w: f64) {
        self.ensure_adj_len(u.max(v) + 1);
        if let Some(entry) = self.out_adj[u].iter_mut().find(|(dst, _)| *dst == v) {
            entry.1 = w;
        } else {
            self.out_adj[u].push((v, w));
        }
        if let Some(entry) = self.in_adj[v].iter_mut().find(|(src, _)| *src == u) {
            entry.1 = w;
        } else {
            self.in_adj[v].push((u, w));
        }
        if u == v {
            self.has_self_loop = true;
        }
    }
}

fn bfs_single_source(adj: &[Vec<(usize, f64)>], source: usize) -> (Vec<Option<usize>>, Vec<Option<usize>>) {
    let n = adj.len();
    let mut dist: Vec<Option<usize>> = vec![None; n];
    let mut parent: Vec<Option<usize>> = vec![None; n];
    let mut q = VecDeque::new();

    dist[source] = Some(0);
    q.push_back(source);
    while let Some(u) = q.pop_front() {
        let d = dist[u].unwrap();
        for &(v, _) in &adj[u] {
            if dist[v].is_none() {
                dist[v] = Some(d + 1);
                parent[v] = Some(u);
                q.push_back(v);
            }
        }
    }
    (dist, parent)
}

fn dijkstra_single_source(
    adj: &[Vec<(usize, f64)>],
    source: usize,
) -> Result<(Vec<f64>, Vec<Option<usize>>), SpError> {
    let n = adj.len();
    let mut dist = vec![f64::INFINITY; n];
    let mut parent: Vec<Option<usize>> = vec![None; n];
    let mut heap = BinaryHeap::new();

    dist[source] = 0.0;
    heap.push(HeapState { cost: 0.0, node: source });

    while let Some(HeapState { cost, node }) = heap.pop() {
        if cost > dist[node] {
            continue;
        }
        for &(next, w) in &adj[node] {
            if w < 0.0 {
                return Err(SpError::NegativeWeight);
            }
            let next_cost = cost + w;
            if next_cost < dist[next] {
                dist[next] = next_cost;
                parent[next] = Some(node);
                heap.push(HeapState {
                    cost: next_cost,
                    node: next,
                });
            }
        }
    }
    Ok((dist, parent))
}

/// Bidirectional Dijkstra with FIFO `seq` tie-breaking matching `nx.bidirectional_dijkstra`
/// path-for-path while reducing expanded search volume on large single-pair queries.
fn bidirectional_dijkstra(
    out_adj: &[Vec<(usize, f64)>],
    in_adj: &[Vec<(usize, f64)>],
    source: usize,
    target: usize,
) -> Result<Option<(f64, Vec<usize>)>, SpError> {
    if source == target {
        return Ok(Some((0.0, vec![source])));
    }
    let n = out_adj.len();
    let mut dists = [vec![f64::INFINITY; n], vec![f64::INFINITY; n]];
    let mut seen = [vec![f64::INFINITY; n], vec![f64::INFINITY; n]];
    let mut parent = [vec![usize::MAX; n], vec![usize::MAX; n]];
    let mut fringe: [BinaryHeap<BidirHeapState>; 2] = [BinaryHeap::new(), BinaryHeap::new()];

    seen[0][source] = 0.0;
    seen[1][target] = 0.0;
    fringe[0].push(BidirHeapState {
        cost: 0.0,
        seq: 0,
        node: source,
    });
    fringe[1].push(BidirHeapState {
        cost: 0.0,
        seq: 1,
        node: target,
    });
    let mut seq = 2u64;

    let mut final_dist = f64::INFINITY;
    let mut best_path: Option<Vec<usize>> = None;
    let mut dir = 1usize;

    let build_path = |parent: &[Vec<usize>; 2], meet: usize| -> Vec<usize> {
        let mut path = Vec::new();
        let mut cur = meet;
        while cur != usize::MAX {
            path.push(cur);
            cur = parent[0][cur];
        }
        path.reverse();
        let mut cur = parent[1][meet];
        while cur != usize::MAX {
            path.push(cur);
            cur = parent[1][cur];
        }
        path
    };

    while !fringe[0].is_empty() && !fringe[1].is_empty() {
        dir = 1 - dir;
        let BidirHeapState { cost: dist, node: v, .. } = fringe[dir].pop().unwrap();
        if dists[dir][v].is_finite() {
            continue;
        }
        dists[dir][v] = dist;
        if dists[1 - dir][v].is_finite() {
            return Ok(best_path.map(|path| (final_dist, path)));
        }

        let neighbors = if dir == 0 { &out_adj[v] } else { &in_adj[v] };
        for &(w, weight) in neighbors {
            if weight < 0.0 {
                return Err(SpError::NegativeWeight);
            }
            let vw_len = dist + weight;
            if dists[dir][w].is_finite() {
                if vw_len < dists[dir][w] {
                    return Err(SpError::NegativeWeight);
                }
            } else if vw_len < seen[dir][w] {
                seen[dir][w] = vw_len;
                parent[dir][w] = v;
                fringe[dir].push(BidirHeapState {
                    cost: vw_len,
                    seq,
                    node: w,
                });
                seq += 1;
                if seen[0][w].is_finite() && seen[1][w].is_finite() {
                    let total_dist = seen[0][w] + seen[1][w];
                    if best_path.is_none() || final_dist > total_dist {
                        final_dist = total_dist;
                        best_path = Some(build_path(&parent, w));
                    }
                }
            }
        }
    }

    Ok(None)
}

fn bellman_ford_single_source(
    adj: &[Vec<(usize, f64)>],
    source: usize,
) -> Result<(Vec<f64>, Vec<Option<usize>>), SpError> {
    let n = adj.len();
    let mut dist = vec![f64::INFINITY; n];
    let mut parent: Vec<Option<usize>> = vec![None; n];
    dist[source] = 0.0;

    for iter in 0..n {
        let mut updated = false;
        for u in 0..n {
            let du = dist[u];
            if !du.is_finite() {
                continue;
            }
            for &(v, w) in &adj[u] {
                let cand = du + w;
                if cand < dist[v] {
                    if iter == n - 1 {
                        return Err(SpError::NegativeCycle);
                    }
                    dist[v] = cand;
                    parent[v] = Some(u);
                    updated = true;
                }
            }
        }
        if !updated {
            break;
        }
    }
    Ok((dist, parent))
}

fn reconstruct_path(parent: &[Option<usize>], source: usize, target: usize, reverse: bool) -> Vec<usize> {
    let mut path = Vec::new();
    let mut cur = target;
    path.push(cur);
    while cur != source {
        if let Some(p) = parent[cur] {
            cur = p;
            path.push(cur);
        } else {
            break;
        }
    }
    if !reverse {
        path.reverse();
    }
    path
}

fn map_sp_err(err: SpError) -> PyErr {
    match err {
        SpError::NegativeWeight => {
            PyValueError::new_err("Contradictory paths found: negative weights?")
        }
        SpError::NegativeCycle => PyRuntimeError::new_err("NEGATIVE_CYCLE"),
        SpError::InvalidMethod(m) => PyValueError::new_err(format!("method not supported: {m}")),
    }
}

/// Architecture 1: Dual-Phase Lazy-Freeze Adapter mapping NetworkX's Graph & DiGraph semantics
/// onto ultragraph's DynamicGraph <-> CsmGraph lifecycle with full NetworkX 3.4+ conformance.
#[pyclass(name = "UltraDiGraph", module = "nx_ultragraph._core")]
pub struct PyUltraDiGraph {
    core: RwLock<GraphCore>,
}

impl PyUltraDiGraph {
    fn lookup_node(
        py: Python<'_>,
        guard: &GraphCore,
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<Option<usize>> {
        let h = obj.hash()?;
        if let Some(bucket) = guard.hash_buckets.get(&h) {
            for &idx in bucket {
                if let Some(existing) = &guard.idx_to_py[idx] {
                    if existing.bind(py).eq(obj)? {
                        return Ok(Some(idx));
                    }
                }
            }
        }
        Ok(None)
    }

    fn intern_node(
        py: Python<'_>,
        guard: &mut GraphCore,
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        if let Some(idx) = Self::lookup_node(py, guard, obj)? {
            return Ok(idx);
        }
        let h = obj.hash()?;
        let next_id = guard.idx_to_py.len();
        let idx = guard
            .ensure_mutable()
            .add_node(next_id)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if idx >= guard.idx_to_py.len() {
            guard.idx_to_py.resize_with(idx + 1, || None);
        }
        guard.ensure_adj_len(idx + 1);
        guard.idx_to_py[idx] = Some(obj.clone().unbind());
        guard.hash_buckets.entry(h).or_default().push(idx);
        Ok(idx)
    }
}

#[pymethods]
impl PyUltraDiGraph {
    #[classattr]
    #[allow(non_upper_case_globals)]
    const __networkx_backend__: &'static str = "ultragraph";

    #[new]
    #[pyo3(signature = (capacity=None, directed=true))]
    fn new(capacity: Option<usize>, directed: bool) -> Self {
        let dyn_g = capacity
            .map(|c| DynamicGraph::with_capacity(c, None))
            .unwrap_or_else(DynamicGraph::new);
        Self {
            core: RwLock::new(GraphCore {
                directed,
                phase: GraphPhase::Mutable(dyn_g),
                idx_to_py: Vec::new(),
                hash_buckets: HashMap::new(),
                out_adj: Vec::new(),
                in_adj: Vec::new(),
                snapshot_log: Vec::new(),
                has_self_loop: false,
                freeze_count: 0,
            }),
        }
    }

    fn is_directed(&self) -> bool {
        self.core.read().directed
    }

    fn is_multigraph(&self) -> bool {
        false
    }

    fn number_of_nodes(&self) -> usize {
        let guard = self.core.read();
        guard.idx_to_py.iter().filter(|n| n.is_some()).count()
    }

    fn number_of_edges(&self) -> usize {
        let guard = self.core.read();
        let directed_edges: usize = guard.out_adj.iter().map(|nbrs| nbrs.len()).sum();
        if guard.directed {
            directed_edges
        } else {
            let self_loops: usize = guard
                .out_adj
                .iter()
                .enumerate()
                .filter(|(u, nbrs)| nbrs.iter().any(|&(v, _)| v == *u))
                .count();
            (directed_edges + self_loops) / 2
        }
    }

    fn freeze_count(&self) -> u64 {
        self.core.read().freeze_count
    }

    /// v21 `RadixGraph` Snapshot-Log append: records an edge mutation in O(1) into
    /// `out_adj`/`in_adj` and `snapshot_log` WITHOUT unfreezing an already-frozen `CsmGraph`.
    /// Weighted Dijkstra/Bellman-Ford/Brandes see the update immediately; `CsmGraph` lazily
    /// replays the log only when `flush_snapshot_log()` or a `CsmGraph` query runs.
    #[pyo3(signature = (u, v, weight=1.0))]
    fn append_edge_snapshot_log(
        &self,
        py: Python<'_>,
        u: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
        weight: f64,
    ) -> PyResult<usize> {
        if weight.is_nan() {
            return Err(PyValueError::new_err("NaN edge weights are unsupported"));
        }
        let mut guard = self.core.write();
        let u_idx = Self::intern_node(py, &mut guard, u)?;
        let v_idx = Self::intern_node(py, &mut guard, v)?;
        let directed = guard.directed;

        match &guard.phase {
            GraphPhase::Frozen(_) => {
                guard.snapshot_log.push((u_idx, v_idx, weight));
                guard.upsert_directed_adj(u_idx, v_idx, weight);
                if !directed && u_idx != v_idx {
                    guard.snapshot_log.push((v_idx, u_idx, weight));
                    guard.upsert_directed_adj(v_idx, u_idx, weight);
                }
            }
            GraphPhase::Mutable(_) => {
                guard
                    .ensure_mutable()
                    .add_edge(u_idx, v_idx, weight)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                guard.upsert_directed_adj(u_idx, v_idx, weight);
                if !directed && u_idx != v_idx {
                    guard
                        .ensure_mutable()
                        .add_edge(v_idx, u_idx, weight)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    guard.upsert_directed_adj(v_idx, u_idx, weight);
                }
            }
        }
        Ok(guard.snapshot_log.len())
    }

    fn snapshot_log_len(&self) -> usize {
        self.core.read().snapshot_log.len()
    }

    fn flush_snapshot_log(&self) -> usize {
        let mut guard = self.core.write();
        let n = guard.snapshot_log.len();
        if n > 0 {
            let _ = guard.ensure_frozen();
        }
        n
    }

    fn has_node(&self, py: Python<'_>, node: &Bound<'_, PyAny>) -> PyResult<bool> {
        let guard = self.core.read();
        Ok(Self::lookup_node(py, &guard, node)?.is_some())
    }

    fn nodes(&self, py: Python<'_>) -> Vec<Py<PyAny>> {
        let guard = self.core.read();
        guard
            .idx_to_py
            .iter()
            .filter_map(|opt| opt.as_ref().map(|obj| obj.clone_ref(py)))
            .collect()
    }

    fn edges_with_weights(&self, py: Python<'_>) -> Vec<(Py<PyAny>, Py<PyAny>, f64)> {
        let guard = self.core.read();
        let mut out = Vec::new();
        for (u, nbrs) in guard.out_adj.iter().enumerate() {
            let Some(u_obj) = &guard.idx_to_py[u] else { continue };
            for &(v, w) in nbrs {
                if !guard.directed && v < u {
                    continue;
                }
                if let Some(v_obj) = &guard.idx_to_py[v] {
                    out.push((u_obj.clone_ref(py), v_obj.clone_ref(py), w));
                }
            }
        }
        out
    }

    fn add_nodes_from(&self, py: Python<'_>, nodes: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut extracted: Vec<Py<PyAny>> = Vec::new();
        for item in nodes.try_iter()? {
            extracted.push(item?.unbind());
        }
        let mut guard = self.core.write();
        for n_py in extracted {
            Self::intern_node(py, &mut guard, n_py.bind(py))?;
        }
        Ok(())
    }

    fn add_weighted_edges_from(&self, py: Python<'_>, edges: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut extracted: Vec<(Py<PyAny>, Py<PyAny>, f64)> = Vec::new();
        for item in edges.try_iter()? {
            let tup = item?;
            let u = tup.get_item(0)?.unbind();
            let v = tup.get_item(1)?.unbind();
            let w: f64 = tup.get_item(2)?.extract()?;
            if w.is_nan() {
                return Err(PyValueError::new_err("NaN edge weights are unsupported"));
            }
            extracted.push((u, v, w));
        }

        let mut guard = self.core.write();
        let directed = guard.directed;
        for (u_py, v_py, w) in extracted {
            let u = Self::intern_node(py, &mut guard, u_py.bind(py))?;
            let v = Self::intern_node(py, &mut guard, v_py.bind(py))?;
            guard
                .ensure_mutable()
                .add_edge(u, v, w)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            guard.upsert_directed_adj(u, v, w);
            if !directed && u != v {
                guard
                    .ensure_mutable()
                    .add_edge(v, u, w)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                guard.upsert_directed_adj(v, u, w);
            }
        }
        Ok(())
    }

    /// Bulk ingestion from `G.adj.items()` preserving exact NetworkX neighbor insertion order
    /// for both undirected (`G._adj`) and directed (`G._succ`) graphs.
    fn add_directed_adj_edges_from(&self, py: Python<'_>, edges: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut extracted: Vec<(Py<PyAny>, Py<PyAny>, f64)> = Vec::new();
        for item in edges.try_iter()? {
            let tup = item?;
            let u = tup.get_item(0)?.unbind();
            let v = tup.get_item(1)?.unbind();
            let w: f64 = tup.get_item(2)?.extract()?;
            if w.is_nan() {
                return Err(PyValueError::new_err("NaN edge weights are unsupported"));
            }
            extracted.push((u, v, w));
        }

        let mut guard = self.core.write();
        let directed = guard.directed;
        for (u_py, v_py, w) in extracted {
            let u = Self::intern_node(py, &mut guard, u_py.bind(py))?;
            let v = Self::intern_node(py, &mut guard, v_py.bind(py))?;
            guard
                .ensure_mutable()
                .add_edge(u, v, w)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            guard.ensure_adj_len(u.max(v) + 1);
            if let Some(entry) = guard.out_adj[u].iter_mut().find(|(dst, _)| *dst == v) {
                entry.1 = w;
            } else {
                guard.out_adj[u].push((v, w));
            }
            if !directed {
                // For undirected graphs `out_adj` already holds both directions in exact `G._adj` order;
                // mirror into `in_adj` identically.
                if let Some(entry) = guard.in_adj[u].iter_mut().find(|(src, _)| *src == v) {
                    entry.1 = w;
                } else {
                    guard.in_adj[u].push((v, w));
                }
            }
            if u == v {
                guard.has_self_loop = true;
            }
        }
        Ok(())
    }

    /// Populates `in_adj` from `G.pred.items()` so directed reverse lookups & bidirectional Dijkstra
    /// preserve exact `G._pred` neighbor insertion order.
    fn set_in_adj_edges_from(&self, py: Python<'_>, edges: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut extracted: Vec<(Py<PyAny>, Py<PyAny>, f64)> = Vec::new();
        for item in edges.try_iter()? {
            let tup = item?;
            let v = tup.get_item(0)?.unbind();
            let u = tup.get_item(1)?.unbind();
            let w: f64 = tup.get_item(2)?.extract()?;
            if w.is_nan() {
                return Err(PyValueError::new_err("NaN edge weights are unsupported"));
            }
            extracted.push((v, u, w));
        }

        let mut guard = self.core.write();
        let n = guard.out_adj.len();
        guard.in_adj = vec![Vec::new(); n];
        for (v_py, u_py, w) in extracted {
            let v = Self::intern_node(py, &mut guard, v_py.bind(py))?;
            let u = Self::intern_node(py, &mut guard, u_py.bind(py))?;
            guard.ensure_adj_len(u.max(v) + 1);
            guard.in_adj[v].push((u, w));
        }
        Ok(())
    }

    /// Unweighted shortest path backed directly by `ultragraph::CsmGraph::shortest_path`.
    fn shortest_path(
        &self,
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        target: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Vec<Py<PyAny>>>> {
        let (csm, s_idx, t_idx) = {
            let mut guard = self.core.write();
            let s = Self::lookup_node(py, &guard, source)?
                .ok_or_else(|| PyKeyError::new_err("Source node not in graph"))?;
            let t = Self::lookup_node(py, &guard, target)?
                .ok_or_else(|| PyKeyError::new_err("Target node not in graph"))?;
            if s == t {
                return Ok(Some(vec![guard.idx_to_py[s].as_ref().unwrap().clone_ref(py)]));
            }
            let frozen = guard.ensure_frozen();
            (frozen, s, t)
        };

        let path_res = py.allow_threads(|| csm.shortest_path(s_idx, t_idx));
        let guard = self.core.read();
        match path_res {
            Ok(Some(indices)) => Ok(Some(
                indices
                    .into_iter()
                    .map(|idx| guard.idx_to_py[idx].as_ref().unwrap().clone_ref(py))
                    .collect(),
            )),
            Ok(None) => Ok(None),
            Err(e) => Err(PyValueError::new_err(e.to_string())),
        }
    }

    /// Unweighted shortest path length backed directly by `ultragraph::CsmGraph::shortest_path_len`.
    fn shortest_path_len(
        &self,
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        target: &Bound<'_, PyAny>,
    ) -> PyResult<Option<usize>> {
        let (csm, s_idx, t_idx) = {
            let mut guard = self.core.write();
            let s = Self::lookup_node(py, &guard, source)?
                .ok_or_else(|| PyKeyError::new_err("Source node not in graph"))?;
            let t = Self::lookup_node(py, &guard, target)?
                .ok_or_else(|| PyKeyError::new_err("Target node not in graph"))?;
            if s == t {
                return Ok(Some(0));
            }
            let frozen = guard.ensure_frozen();
            (frozen, s, t)
        };

        // ultragraph::CsmGraph::shortest_path_len returns vertex count (hops + 1);
        // NetworkX shortest_path_length defines distance as edge count (hops).
        let len_res = py.allow_threads(|| csm.shortest_path_len(s_idx, t_idx));
        len_res
            .map(|opt| opt.map(|node_count| node_count.saturating_sub(1)))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Weighted single-pair shortest path (Dijkstra or Bellman-Ford) off-GIL.
    fn weighted_shortest_path(
        &self,
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        target: &Bound<'_, PyAny>,
        method: &str,
    ) -> PyResult<Option<(f64, Vec<Py<PyAny>>)>> {
        if method != "dijkstra" && method != "bellman-ford" {
            return Err(map_sp_err(SpError::InvalidMethod(method.to_string())));
        }
        let (out_adj, in_adj, s_idx, t_idx) = {
            let guard = self.core.read();
            let s = Self::lookup_node(py, &guard, source)?
                .ok_or_else(|| PyKeyError::new_err("Source node not in graph"))?;
            let t = Self::lookup_node(py, &guard, target)?
                .ok_or_else(|| PyKeyError::new_err("Target node not in graph"))?;
            if s == t {
                return Ok(Some((0.0, vec![guard.idx_to_py[s].as_ref().unwrap().clone_ref(py)])));
            }
            let rev = if guard.directed {
                guard.in_adj.clone()
            } else {
                guard.out_adj.clone()
            };
            (guard.out_adj.clone(), rev, s, t)
        };

        let method_owned = method.to_string();
        let res = py.allow_threads(|| match method_owned.as_str() {
            "dijkstra" => bidirectional_dijkstra(&out_adj, &in_adj, s_idx, t_idx),
            "bellman-ford" => {
                let (dist, parent) = bellman_ford_single_source(&out_adj, s_idx)?;
                if !dist[t_idx].is_finite() {
                    return Ok(None);
                }
                let path = reconstruct_path(&parent, s_idx, t_idx, false);
                Ok(Some((dist[t_idx], path)))
            }
            other => Err(SpError::InvalidMethod(other.to_string())),
        });

        let guard = self.core.read();
        match res {
            Ok(Some((cost, indices))) => {
                let py_path = indices
                    .into_iter()
                    .map(|idx| guard.idx_to_py[idx].as_ref().unwrap().clone_ref(py))
                    .collect();
                Ok(Some((cost, py_path)))
            }
            Ok(None) => Ok(None),
            Err(e) => Err(map_sp_err(e)),
        }
    }

    /// Single-source or single-target (`reverse=true`) shortest paths off-GIL.
    #[pyo3(signature = (source, weighted=false, method="dijkstra", reverse=false))]
    fn single_source_shortest_paths(
        &self,
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        weighted: bool,
        method: &str,
        reverse: bool,
    ) -> PyResult<Py<PyDict>> {
        if method != "dijkstra" && method != "bellman-ford" {
            return Err(map_sp_err(SpError::InvalidMethod(method.to_string())));
        }
        let (adj, s_idx) = {
            let guard = self.core.read();
            let s = Self::lookup_node(py, &guard, source)?
                .ok_or_else(|| PyKeyError::new_err("Source node not in graph"))?;
            let adj_clone = if reverse && guard.directed {
                guard.in_adj.clone()
            } else {
                guard.out_adj.clone()
            };
            (adj_clone, s)
        };

        let method_owned = method.to_string();
        let paths_idx: Vec<(usize, Vec<usize>)> = py
            .allow_threads(|| -> Result<Vec<(usize, Vec<usize>)>, SpError> {
                let n = adj.len();
                let mut out = Vec::new();
                if !weighted {
                    let (dist, parent) = bfs_single_source(&adj, s_idx);
                    for v in 0..n {
                        if dist[v].is_some() {
                            out.push((v, reconstruct_path(&parent, s_idx, v, reverse)));
                        }
                    }
                } else {
                    let (dist, parent) = match method_owned.as_str() {
                        "dijkstra" => dijkstra_single_source(&adj, s_idx)?,
                        "bellman-ford" => bellman_ford_single_source(&adj, s_idx)?,
                        other => return Err(SpError::InvalidMethod(other.to_string())),
                    };
                    for v in 0..n {
                        if dist[v].is_finite() {
                            out.push((v, reconstruct_path(&parent, s_idx, v, reverse)));
                        }
                    }
                }
                Ok(out)
            })
            .map_err(map_sp_err)?;

        let guard = self.core.read();
        let dict = PyDict::new(py);
        for (node_idx, p) in paths_idx {
            let key = guard.idx_to_py[node_idx].as_ref().unwrap().bind(py);
            let py_path: Vec<Py<PyAny>> = p
                .into_iter()
                .map(|idx| guard.idx_to_py[idx].as_ref().unwrap().clone_ref(py))
                .collect();
            dict.set_item(key, py_path)?;
        }
        Ok(dict.unbind())
    }

    /// Single-source or single-target (`reverse=true`) shortest path lengths off-GIL.
    #[pyo3(signature = (source, weighted=false, method="dijkstra", reverse=false))]
    fn single_source_shortest_path_lengths(
        &self,
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        weighted: bool,
        method: &str,
        reverse: bool,
    ) -> PyResult<Py<PyDict>> {
        if method != "dijkstra" && method != "bellman-ford" {
            return Err(map_sp_err(SpError::InvalidMethod(method.to_string())));
        }
        let (adj, s_idx) = {
            let guard = self.core.read();
            let s = Self::lookup_node(py, &guard, source)?
                .ok_or_else(|| PyKeyError::new_err("Source node not in graph"))?;
            let adj_clone = if reverse && guard.directed {
                guard.in_adj.clone()
            } else {
                guard.out_adj.clone()
            };
            (adj_clone, s)
        };

        let method_owned = method.to_string();
        let guard_ref = self.core.read();
        let dict = PyDict::new(py);

        if !weighted {
            let dist = py.allow_threads(|| bfs_single_source(&adj, s_idx).0);
            for (v, d_opt) in dist.into_iter().enumerate() {
                if let Some(hops) = d_opt {
                    let key = guard_ref.idx_to_py[v].as_ref().unwrap().bind(py);
                    dict.set_item(key, hops)?;
                }
            }
        } else {
            let dist = py
                .allow_threads(|| match method_owned.as_str() {
                    "dijkstra" => dijkstra_single_source(&adj, s_idx).map(|(d, _)| d),
                    "bellman-ford" => bellman_ford_single_source(&adj, s_idx).map(|(d, _)| d),
                    other => Err(SpError::InvalidMethod(other.to_string())),
                })
                .map_err(map_sp_err)?;
            for (v, cost) in dist.into_iter().enumerate() {
                if cost.is_finite() {
                    let key = guard_ref.idx_to_py[v].as_ref().unwrap().bind(py);
                    dict.set_item(key, cost)?;
                }
            }
        }

        Ok(dict.unbind())
    }

    /// Topological sort backed by `ultragraph::CsmGraph::topological_sort`.
    /// Returns `None` if the graph contains any cycle (including self-loops).
    fn topological_sort(&self, py: Python<'_>) -> PyResult<Option<Vec<Py<PyAny>>>> {
        let (csm, has_self_loop, n_nodes) = {
            let mut guard = self.core.write();
            if !guard.directed {
                return Err(PyRuntimeError::new_err("UNDIRECTED_GRAPH"));
            }
            let n = guard.idx_to_py.iter().filter(|x| x.is_some()).count();
            if n == 0 {
                return Ok(Some(Vec::new()));
            }
            let sl = guard.has_self_loop;
            let frozen = guard.ensure_frozen();
            (frozen, sl, n)
        };

        if has_self_loop {
            return Ok(None);
        }

        let order_opt = py
            .allow_threads(|| csm.topological_sort())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        let guard = self.core.read();
        match order_opt {
            Some(order) if order.len() == n_nodes => Ok(Some(
                order
                    .into_iter()
                    .map(|idx| guard.idx_to_py[idx].as_ref().unwrap().clone_ref(py))
                    .collect(),
            )),
            _ => Ok(None),
        }
    }

    /// Pure Shared-Nothing Thread-Per-Core (TPC) Brandes betweenness centrality matching
    /// NetworkX's exact `_single_source_*_basic`, `_accumulate_basic`, `_accumulate_endpoints`,
    /// and `_rescale`. Each core-pinned worker receives a private adjacency copy and reuses
    /// a single core-private scratchpad across all assigned sources (zero Rayon, zero per-source allocs).
    #[pyo3(signature = (normalized=true, weighted=false, endpoints=false))]
    fn betweenness_centrality_parallel(
        &self,
        py: Python<'_>,
        normalized: bool,
        weighted: bool,
        endpoints: bool,
    ) -> PyResult<Py<PyDict>> {
        let (adj, directed, n) = {
            let guard = self.core.read();
            (guard.out_adj.clone(), guard.directed, guard.out_adj.len())
        };

        let scores = py
            .allow_threads(|| -> Result<Vec<f64>, SpError> {
                if n == 0 {
                    return Ok(Vec::new());
                }
                let num_workers = recommended_tpc_cores().min(n);

                let worker_partials: Vec<Result<Vec<f64>, SpError>> = std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(num_workers);
                    for tid in 0..num_workers {
                        // Pure Shared-Nothing TPC: worker `tid` owns a private clone of `adj`,
                        // private reusable scratchpad vectors, and disjoint sources `tid, tid+W, ...`
                        let adj_priv = adj.clone();
                        handles.push(scope.spawn(move || {
                            let _ = pin_current_thread_to_core(tid);
                            let mut local = vec![0.0f64; n];
                            let mut stack: Vec<usize> = Vec::with_capacity(n);
                            let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
                            let mut sigma = vec![0.0f64; n];
                            let mut delta = vec![0.0f64; n];
                            let mut dist_unw = vec![-1i32; n];
                            let mut q = VecDeque::with_capacity(n);
                            let mut dist_w = vec![f64::INFINITY; n];
                            let mut seen_w = vec![f64::INFINITY; n];
                            let mut heap = BinaryHeap::new();

                            for s in (tid..n).step_by(num_workers) {
                                stack.clear();
                                for p in &mut preds {
                                    p.clear();
                                }
                                sigma.fill(0.0);
                                sigma[s] = 1.0;

                                if !weighted {
                                    dist_unw.fill(-1);
                                    dist_unw[s] = 0;
                                    q.clear();
                                    q.push_back(s);
                                    while let Some(v) = q.pop_front() {
                                        stack.push(v);
                                        let dv = dist_unw[v];
                                        for &(w, _) in &adj_priv[v] {
                                            if dist_unw[w] < 0 {
                                                dist_unw[w] = dv + 1;
                                                q.push_back(w);
                                            }
                                            if dist_unw[w] == dv + 1 {
                                                sigma[w] += sigma[v];
                                                preds[w].push(v);
                                            }
                                        }
                                    }
                                } else {
                                    dist_w.fill(f64::INFINITY);
                                    seen_w.fill(f64::INFINITY);
                                    seen_w[s] = 0.0;
                                    heap.clear();
                                    let mut seq = 1u64;
                                    heap.push(BrandesHeapState {
                                        cost: 0.0,
                                        seq: 0,
                                        pred: s,
                                        node: s,
                                    });
                                    while let Some(BrandesHeapState {
                                        cost,
                                        pred,
                                        node: v,
                                        ..
                                    }) = heap.pop()
                                    {
                                        if dist_w[v].is_finite() {
                                            continue;
                                        }
                                        if v != s {
                                            sigma[v] += sigma[pred];
                                        }
                                        stack.push(v);
                                        dist_w[v] = cost;
                                        for &(w, weight) in &adj_priv[v] {
                                            if weight < 0.0 {
                                                return Err(SpError::NegativeWeight);
                                            }
                                            let vw_dist = cost + weight;
                                            if !dist_w[w].is_finite() && vw_dist < seen_w[w] {
                                                seen_w[w] = vw_dist;
                                                heap.push(BrandesHeapState {
                                                    cost: vw_dist,
                                                    seq,
                                                    pred: v,
                                                    node: w,
                                                });
                                                seq += 1;
                                                sigma[w] = 0.0;
                                                preds[w].clear();
                                                preds[w].push(v);
                                            } else if vw_dist == seen_w[w] {
                                                sigma[w] += sigma[v];
                                                preds[w].push(v);
                                            }
                                        }
                                    }
                                }

                                delta.fill(0.0);
                                if endpoints {
                                    local[s] += stack.len().saturating_sub(1) as f64;
                                }
                                while let Some(w) = stack.pop() {
                                    let coeff = (1.0 + delta[w]) / sigma[w];
                                    for &v in &preds[w] {
                                        delta[v] += sigma[v] * coeff;
                                    }
                                    if w != s {
                                        local[w] += if endpoints { delta[w] + 1.0 } else { delta[w] };
                                    }
                                }
                            }
                            Ok(local)
                        }));
                    }
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("TPC Brandes worker"))
                        .collect()
                });

                let mut total = vec![0.0f64; n];
                for part in worker_partials {
                    let part = part?;
                    for i in 0..n {
                        total[i] += part[i];
                    }
                }

                let scale = if normalized {
                    if endpoints {
                        if n < 2 {
                            None
                        } else {
                            Some(1.0 / (n as f64 * (n - 1) as f64))
                        }
                    } else if n <= 2 {
                        None
                    } else {
                        Some(1.0 / ((n - 1) as f64 * (n - 2) as f64))
                    }
                } else if !directed {
                    Some(0.5)
                } else {
                    None
                };

                if let Some(sc) = scale {
                    for val in &mut total {
                        *val *= sc;
                    }
                }
                Ok(total)
            })
            .map_err(map_sp_err)?;

        let guard = self.core.read();
        let dict = PyDict::new(py);
        for (idx, val) in scores.into_iter().enumerate() {
            if let Some(node_obj) = &guard.idx_to_py[idx] {
                dict.set_item(node_obj.bind(py), val)?;
            }
        }
        Ok(dict.unbind())
    }

    /// Pure Shared-Nothing Thread-Per-Core (TPC) all-pairs shortest path lengths returning a
    /// contiguous (N x N) NumPy array with zero Rayon work-stealing.
    #[pyo3(signature = (weighted=false))]
    fn all_pairs_lengths_matrix<'py>(
        &self,
        py: Python<'py>,
        weighted: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (adj, n) = {
            let guard = self.core.read();
            (guard.out_adj.clone(), guard.out_adj.len())
        };
        let rows: Result<Vec<Vec<f64>>, SpError> = py.allow_threads(|| {
            if n == 0 {
                return Ok(Vec::new());
            }
            let num_workers = recommended_tpc_cores().min(n);
            let chunk_size = (n + num_workers - 1) / num_workers;

            let worker_chunks: Vec<Result<Vec<Vec<f64>>, SpError>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(num_workers);
                for tid in 0..num_workers {
                    let start = tid * chunk_size;
                    if start >= n {
                        break;
                    }
                    let end = (start + chunk_size).min(n);
                    // Private adjacency copy per core-pinned TPC worker
                    let adj_priv = adj.clone();

                    handles.push(scope.spawn(move || {
                        let _ = pin_current_thread_to_core(tid);
                        let mut local_rows = Vec::with_capacity(end - start);
                        for s in start..end {
                            if !weighted {
                                let (dist, _) = bfs_single_source(&adj_priv, s);
                                local_rows.push(
                                    dist.into_iter()
                                        .map(|d| d.map(|x| x as f64).unwrap_or(f64::INFINITY))
                                        .collect(),
                                );
                            } else {
                                local_rows.push(dijkstra_single_source(&adj_priv, s)?.0);
                            }
                        }
                        Ok(local_rows)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("TPC APSP worker"))
                    .collect()
            });

            let mut all_rows = Vec::with_capacity(n);
            for chunk in worker_chunks {
                all_rows.extend(chunk?);
            }
            Ok(all_rows)
        });
        let rows = rows.map_err(map_sp_err)?;
        PyArray2::from_vec2(py, &rows).map_err(|e| PyValueError::new_err(e.to_string()))
    }
}
