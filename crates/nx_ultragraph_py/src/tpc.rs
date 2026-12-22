use std::sync::atomic::{AtomicU64, Ordering};
use hyper_engine::{recommended_tpc_cores, PureTpcGraphEngine};
use pyo3::prelude::*;

/// Pure Shared-Nothing Thread-Per-Core (TPC) Graph Engine exposed to Python.
/// Partitions vertices exclusively across core-pinned threads (`v % num_cores`) and executes
/// multi-hop shortest-path and PageRank supersteps via lock-free 128B-aligned SPSC rings.
#[pyclass(name = "PureTpcGraph", module = "nx_ultragraph._core", frozen)]
pub struct PyPureTpcGraph {
    engine: PureTpcGraphEngine,
    spsc_messages_total: AtomicU64,
}

#[pymethods]
impl PyPureTpcGraph {
    #[classattr]
    #[allow(non_upper_case_globals)]
    const __networkx_backend__: &'static str = "ultragraph";

    #[staticmethod]
    #[pyo3(signature = (num_nodes, edges, num_cores=None))]
    fn from_edges(
        py: Python<'_>,
        num_nodes: usize,
        edges: Vec<(u32, u32, f32)>,
        num_cores: Option<usize>,
    ) -> Self {
        let cores = num_cores.unwrap_or_else(recommended_tpc_cores);
        let engine = py.allow_threads(|| PureTpcGraphEngine::from_edges(num_nodes, cores, &edges));
        Self {
            engine,
            spsc_messages_total: AtomicU64::new(0),
        }
    }

    fn number_of_nodes(&self) -> usize {
        self.engine.num_vertices()
    }

    fn num_cores(&self) -> usize {
        self.engine.num_cores()
    }

    fn spsc_messages_transferred(&self) -> u64 {
        self.spsc_messages_total.load(Ordering::Acquire)
    }

    fn shortest_path_tpc(&self, py: Python<'_>, source: u32, target: u32) -> Option<Vec<u32>> {
        let (path, msgs) = py.allow_threads(|| self.engine.shortest_path_tpc(source, target));
        self.spsc_messages_total.fetch_add(msgs, Ordering::Release);
        path
    }

    #[pyo3(signature = (damping=0.85, max_iters=30, tol=1e-6))]
    fn pagerank_tpc(&self, py: Python<'_>, damping: f32, max_iters: usize, tol: f32) -> Vec<f32> {
        let (ranks, msgs) =
            py.allow_threads(|| self.engine.pagerank_tpc(damping, max_iters, tol));
        self.spsc_messages_total.fetch_add(msgs, Ordering::Release);
        ranks
    }
}
