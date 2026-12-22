use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use ultragraph::{CsmGraph, DynamicGraph, Freezable, GraphMut, GraphView};

#[derive(Clone, Copy, Debug, Default)]
pub struct MultiEdgeSlot {
    pub head_offset: u32,
    pub count: u32,
    pub min_weight: f64,
}

#[derive(Default)]
pub struct EdgeKeyArena {
    pub slots: Vec<MultiEdgeSlot>,
    pub entries: Vec<(Py<PyAny>, f64)>,
}

pub enum StorageVariant {
    UnweightedDi(CsmGraph<(), ()>),
    WeightedDi(CsmGraph<(), f64>),
    SymmetricUndirected {
        graph: CsmGraph<(), f64>,
        self_loops: Vec<bool>,
    },
    MultiDi {
        graph: CsmGraph<(), usize>,
        arena: EdgeKeyArena,
    },
}

/// Architecture 3: Enum-Dispatched Multi-Topology Engine for NetworkX Graph, DiGraph,
/// and MultiDiGraph semantic parity without dynamic dispatch inside inner loops.
#[pyclass(name = "SemanticUltraGraph", module = "nx_ultragraph._core")]
pub struct PySemanticUltraGraph {
    variant: StorageVariant,
    directed: bool,
    multigraph: bool,
}

#[pymethods]
impl PySemanticUltraGraph {
    #[classattr]
    #[allow(non_upper_case_globals)]
    const __networkx_backend__: &'static str = "ultragraph";

    #[staticmethod]
    fn from_undirected_edges(
        num_nodes: usize,
        edges: Vec<(usize, usize, f64)>,
    ) -> PyResult<Self> {
        let mut g = DynamicGraph::<(), f64>::with_capacity(num_nodes, None);
        let mut self_loops = vec![false; num_nodes];
        for _ in 0..num_nodes {
            g.add_node(())
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        }
        for (u, v, w) in edges {
            if u == v {
                self_loops[u] = true;
                g.add_edge(u, v, w)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
            } else {
                g.add_edge(u, v, w)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                g.add_edge(v, u, w)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
            }
        }
        Ok(Self {
            variant: StorageVariant::SymmetricUndirected {
                graph: g.freeze(),
                self_loops,
            },
            directed: false,
            multigraph: false,
        })
    }

    fn is_directed(&self) -> bool {
        self.directed
    }

    fn is_multigraph(&self) -> bool {
        self.multigraph
    }

    fn number_of_nodes(&self) -> usize {
        match &self.variant {
            StorageVariant::UnweightedDi(g) => g.number_nodes(),
            StorageVariant::WeightedDi(g) => g.number_nodes(),
            StorageVariant::SymmetricUndirected { graph, .. } => graph.number_nodes(),
            StorageVariant::MultiDi { graph, .. } => graph.number_nodes(),
        }
    }

    fn self_loop_count(&self) -> usize {
        match &self.variant {
            StorageVariant::SymmetricUndirected { self_loops, .. } => {
                self_loops.iter().filter(|&&b| b).count()
            }
            _ => 0,
        }
    }
}
