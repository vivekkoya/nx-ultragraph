use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use arc_swap::ArcSwap;
use parking_lot::Mutex;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use ultragraph::{CsmGraph, DynamicGraph, Freezable, GraphMut, PathfindingGraphAlgorithms};

struct FrozenSnapshot {
    epoch: u64,
    graph: CsmGraph<(), f64>,
}

struct WriteState {
    epoch: u64,
    dirty: bool,
    staging: DynamicGraph<(), f64>,
}

/// Architecture 4: Epoch-Versioned Wait-Free MVCC Snapshot Engine safe for
/// free-threaded Python (PEP 703) and concurrent analytical microservices.
#[pyclass(name = "MvccUltraGraph", module = "nx_ultragraph._core", frozen)]
pub struct PyMvccUltraGraph {
    live_snapshot: ArcSwap<FrozenSnapshot>,
    published_epoch: AtomicU64,
    writer: Mutex<WriteState>,
}

#[pymethods]
impl PyMvccUltraGraph {
    #[classattr]
    #[allow(non_upper_case_globals)]
    const __networkx_backend__: &'static str = "ultragraph";

    #[new]
    fn new(num_nodes: usize) -> Self {
        let mut staging = DynamicGraph::with_capacity(num_nodes, None);
        for _ in 0..num_nodes {
            staging.add_node(()).expect("initial node allocation valid");
        }
        let initial = Arc::new(FrozenSnapshot {
            epoch: 0,
            graph: staging.clone().freeze(),
        });
        Self {
            live_snapshot: ArcSwap::new(initial),
            published_epoch: AtomicU64::new(0),
            writer: Mutex::new(WriteState {
                epoch: 0,
                dirty: false,
                staging,
            }),
        }
    }

    fn stage_edge(&self, u: usize, v: usize, weight: f64) -> PyResult<u64> {
        let mut w = self.writer.lock();
        w.staging
            .add_edge(u, v, weight)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        w.dirty = true;
        w.epoch += 1;
        Ok(w.epoch)
    }

    fn commit(&self, py: Python<'_>) -> PyResult<u64> {
        let epoch = py.allow_threads(|| {
            let mut w = self.writer.lock();
            if !w.dirty {
                return w.epoch;
            }
            let next_epoch = w.epoch;
            let frozen = w.staging.clone().freeze();
            self.live_snapshot.store(Arc::new(FrozenSnapshot {
                epoch: next_epoch,
                graph: frozen,
            }));
            self.published_epoch.store(next_epoch, Ordering::Release);
            w.dirty = false;
            next_epoch
        });
        Ok(epoch)
    }

    fn published_epoch(&self) -> u64 {
        self.published_epoch.load(Ordering::Acquire)
    }

    fn shortest_path_waitfree(
        &self,
        py: Python<'_>,
        s: usize,
        t: usize,
    ) -> PyResult<(u64, Option<Vec<usize>>)> {
        let res = py.allow_threads(|| {
            let snap = self.live_snapshot.load();
            snap.graph.shortest_path(s, t).map(|p| (snap.epoch, p))
        });
        res.map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

struct PartitionSnapshot {
    _epoch: u64,
    local_adj: Vec<Vec<(usize, f64)>>,
}

struct PartitionWriter {
    epoch: u64,
    dirty: bool,
    staging_adj: Vec<Vec<(usize, f64)>>,
}

struct PartitionShard {
    live: ArcSwap<PartitionSnapshot>,
    published_epoch: AtomicU64,
    writer: Mutex<PartitionWriter>,
}

/// v20 `RapidStore` Subgraph-Centric Partitioned MVCC Engine:
/// Splits the vertex space into `num_partitions` independent `ArcSwap` shards so concurrent
/// writers targeting disjoint vertex partitions commit with **zero cross-partition contention**
/// while analytical readers execute wait-free traversals across shard snapshots.
#[pyclass(name = "PartitionedMvccUltraGraph", module = "nx_ultragraph._core", frozen)]
pub struct PyPartitionedMvccUltraGraph {
    num_nodes: usize,
    num_partitions: usize,
    part_span: usize,
    shards: Vec<PartitionShard>,
}

impl PyPartitionedMvccUltraGraph {
    #[inline]
    fn locate(&self, u: usize) -> PyResult<(usize, usize)> {
        if u >= self.num_nodes {
            return Err(PyValueError::new_err(format!("vertex {u} out of bounds")));
        }
        let pid = (u / self.part_span).min(self.num_partitions - 1);
        let local = u - pid * self.part_span;
        Ok((pid, local))
    }
}

#[pymethods]
impl PyPartitionedMvccUltraGraph {
    #[classattr]
    #[allow(non_upper_case_globals)]
    const __networkx_backend__: &'static str = "ultragraph";

    #[new]
    #[pyo3(signature = (num_nodes, num_partitions=4))]
    fn new(num_nodes: usize, num_partitions: usize) -> Self {
        let parts = num_partitions.max(1).min(num_nodes.max(1));
        let span = (num_nodes + parts - 1) / parts;
        let mut shards = Vec::with_capacity(parts);
        for pid in 0..parts {
            let start = pid * span;
            let end = (start + span).min(num_nodes);
            let local_n = end.saturating_sub(start);
            shards.push(PartitionShard {
                live: ArcSwap::new(Arc::new(PartitionSnapshot {
                    _epoch: 0,
                    local_adj: vec![Vec::new(); local_n],
                })),
                published_epoch: AtomicU64::new(0),
                writer: Mutex::new(PartitionWriter {
                    epoch: 0,
                    dirty: false,
                    staging_adj: vec![Vec::new(); local_n],
                }),
            });
        }
        Self {
            num_nodes,
            num_partitions: parts,
            part_span: span.max(1),
            shards,
        }
    }

    fn num_partitions(&self) -> usize {
        self.num_partitions
    }

    fn partition_of(&self, u: usize) -> PyResult<usize> {
        Ok(self.locate(u)?.0)
    }

    /// Stages an edge solely within `u`'s partition lock (zero contention with other partitions).
    fn stage_edge(&self, u: usize, v: usize, weight: f64) -> PyResult<(usize, u64)> {
        if v >= self.num_nodes {
            return Err(PyValueError::new_err(format!("target vertex {v} out of bounds")));
        }
        let (pid, local_u) = self.locate(u)?;
        let mut w = self.shards[pid].writer.lock();
        if let Some(slot) = w.staging_adj[local_u].iter_mut().find(|(dst, _)| *dst == v) {
            slot.1 = weight;
        } else {
            w.staging_adj[local_u].push((v, weight));
        }
        w.dirty = true;
        w.epoch += 1;
        Ok((pid, w.epoch))
    }

    /// Commits a single partition atomically via its dedicated `ArcSwap` pointer.
    fn commit_partition(&self, py: Python<'_>, partition_id: usize) -> PyResult<u64> {
        if partition_id >= self.num_partitions {
            return Err(PyValueError::new_err("partition_id out of bounds"));
        }
        let epoch = py.allow_threads(|| {
            let shard = &self.shards[partition_id];
            let mut w = shard.writer.lock();
            if !w.dirty {
                return w.epoch;
            }
            let next_epoch = w.epoch;
            let snap = Arc::new(PartitionSnapshot {
                _epoch: next_epoch,
                local_adj: w.staging_adj.clone(),
            });
            shard.live.store(snap);
            shard.published_epoch.store(next_epoch, Ordering::Release);
            w.dirty = false;
            next_epoch
        });
        Ok(epoch)
    }

    /// Commits all dirty partitions and returns the sum of published partition epochs.
    fn commit_all(&self, py: Python<'_>) -> u64 {
        py.allow_threads(|| {
            let mut sum = 0u64;
            for shard in &self.shards {
                let mut w = shard.writer.lock();
                if w.dirty {
                    let next_epoch = w.epoch;
                    shard.live.store(Arc::new(PartitionSnapshot {
                        _epoch: next_epoch,
                        local_adj: w.staging_adj.clone(),
                    }));
                    shard.published_epoch.store(next_epoch, Ordering::Release);
                    w.dirty = false;
                }
                sum += shard.published_epoch.load(Ordering::Acquire);
            }
            sum
        })
    }

    fn partition_epoch(&self, partition_id: usize) -> PyResult<u64> {
        if partition_id >= self.num_partitions {
            return Err(PyValueError::new_err("partition_id out of bounds"));
        }
        Ok(self.shards[partition_id].published_epoch.load(Ordering::Acquire))
    }

    /// Wait-free BFS shortest path reading live per-partition `ArcSwap` snapshots off-GIL.
    fn shortest_path_waitfree(
        &self,
        py: Python<'_>,
        s: usize,
        t: usize,
    ) -> PyResult<Option<Vec<usize>>> {
        if s >= self.num_nodes || t >= self.num_nodes {
            return Err(PyValueError::new_err("source or target out of bounds"));
        }
        let path = py.allow_threads(|| {
            if s == t {
                return Some(vec![s]);
            }
            let snaps: Vec<Arc<PartitionSnapshot>> =
                self.shards.iter().map(|sh| sh.live.load_full()).collect();
            let mut visited = vec![false; self.num_nodes];
            let mut parent = vec![usize::MAX; self.num_nodes];
            let mut q = std::collections::VecDeque::new();
            visited[s] = true;
            q.push_back(s);

            while let Some(u) = q.pop_front() {
                let pid = (u / self.part_span).min(self.num_partitions - 1);
                let local_u = u - pid * self.part_span;
                for &(v, _) in &snaps[pid].local_adj[local_u] {
                    if !visited[v] {
                        visited[v] = true;
                        parent[v] = u;
                        if v == t {
                            let mut out = Vec::new();
                            let mut cur = t;
                            while cur != usize::MAX {
                                out.push(cur);
                                cur = parent[cur];
                            }
                            out.reverse();
                            return Some(out);
                        }
                        q.push_back(v);
                    }
                }
            }
            None
        });
        Ok(path)
    }
}
