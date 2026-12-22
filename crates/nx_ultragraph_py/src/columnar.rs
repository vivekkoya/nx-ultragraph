use std::collections::HashMap;
use std::sync::Arc;
use hyper_engine::{pin_current_thread_to_core, recommended_tpc_cores};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use ultragraph::{CsmGraph, DynamicGraph, Freezable, GraphMut, PathfindingGraphAlgorithms};

pub enum AttributeColumn {
    Float64(Vec<f64>),
    Int64(Vec<i64>),
    PyObjects(Vec<Py<PyAny>>),
}

#[derive(Default)]
pub struct ColumnarStore {
    pub node_cols: HashMap<String, AttributeColumn>,
    pub edge_cols: HashMap<String, AttributeColumn>,
}

/// Architecture 2: Topology-Detached Columnar Sidecar with Zero-Copy NumPy Ingestion
/// and Pure Shared-Nothing Thread-Per-Core (TPC) batch shortest-path execution.
#[pyclass(name = "ColumnarUltraGraph", module = "nx_ultragraph._core")]
pub struct PyColumnarUltraGraph {
    topology: Arc<CsmGraph<(), f64>>,
    node_count: usize,
    #[allow(dead_code)]
    attrs: ColumnarStore,
}

#[pymethods]
impl PyColumnarUltraGraph {
    #[classattr]
    #[allow(non_upper_case_globals)]
    const __networkx_backend__: &'static str = "ultragraph";

    #[staticmethod]
    fn from_numpy_edgelist(
        py: Python<'_>,
        num_nodes: usize,
        src: PyReadonlyArray1<'_, u64>,
        dst: PyReadonlyArray1<'_, u64>,
        weights: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Self> {
        let s_slice = src.as_slice()?;
        let d_slice = dst.as_slice()?;
        let w_slice = weights.as_slice()?;

        if s_slice.len() != d_slice.len() || s_slice.len() != w_slice.len() {
            return Err(PyValueError::new_err(
                "src, dst, and weights arrays must have identical lengths",
            ));
        }

        let frozen = py
            .allow_threads(|| -> Result<CsmGraph<(), f64>, String> {
                let mut g = DynamicGraph::<(), f64>::with_capacity(num_nodes, None);
                for _ in 0..num_nodes {
                    g.add_node(()).map_err(|e| e.to_string())?;
                }
                for i in 0..s_slice.len() {
                    g.add_edge(s_slice[i] as usize, d_slice[i] as usize, w_slice[i])
                        .map_err(|e| e.to_string())?;
                }
                Ok(g.freeze())
            })
            .map_err(PyValueError::new_err)?;

        Ok(Self {
            topology: Arc::new(frozen),
            node_count: num_nodes,
            attrs: ColumnarStore::default(),
        })
    }

    fn number_of_nodes(&self) -> usize {
        self.node_count
    }

    fn batch_shortest_path_lengths<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'py, u64>,
        targets: PyReadonlyArray1<'py, u64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let s_vec: Vec<usize> = sources.as_slice()?.iter().map(|&x| x as usize).collect();
        let t_vec: Vec<usize> = targets.as_slice()?.iter().map(|&x| x as usize).collect();
        if s_vec.len() != t_vec.len() {
            return Err(PyValueError::new_err("sources and targets must have identical lengths"));
        }

        let total = s_vec.len();
        let results: Vec<f64> = py.allow_threads(|| {
            if total == 0 {
                return Vec::new();
            }
            let num_workers = recommended_tpc_cores().min(total);
            let chunk_size = (total + num_workers - 1) / num_workers;

            let chunks: Vec<Vec<f64>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(num_workers);
                for tid in 0..num_workers {
                    let start = tid * chunk_size;
                    if start >= total {
                        break;
                    }
                    let end = (start + chunk_size).min(total);
                    // Pure Shared-Nothing TPC: each core-pinned worker owns a private clone
                    // of the frozen topology and private query slice (zero cross-core sharing).
                    let topo_priv = (*self.topology).clone();
                    let s_priv = s_vec[start..end].to_vec();
                    let t_priv = t_vec[start..end].to_vec();

                    handles.push(scope.spawn(move || {
                        let _ = pin_current_thread_to_core(tid);
                        let mut out = Vec::with_capacity(s_priv.len());
                        for (&s, &t) in s_priv.iter().zip(t_priv.iter()) {
                            if s == t {
                                out.push(0.0);
                            } else {
                                let d = topo_priv
                                    .shortest_path_len(s, t)
                                    .ok()
                                    .flatten()
                                    .map(|node_count| node_count.saturating_sub(1) as f64)
                                    .unwrap_or(f64::INFINITY);
                                out.push(d);
                            }
                        }
                        out
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("TPC batch worker"))
                    .collect()
            });

            let mut flat = Vec::with_capacity(total);
            for c in chunks {
                flat.extend(c);
            }
            flat
        });

        Ok(PyArray1::from_vec(py, results))
    }
}
