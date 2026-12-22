use std::sync::Arc;
use numpy::PyArray1;
use pyo3::exceptions::{PyIndexError, PyKeyError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Returned by hyper-scale algorithms (`nx.pagerank(G)`, etc.) to prevent OOM from
/// materializing billion-entry Python dicts while preserving `Mapping` semantics and
/// zero-copy NumPy/Arrow interop.
#[pyclass(name = "LazyNodeMap", module = "nx_ultragraph._core", frozen, mapping)]
pub struct PyLazyNodeMap {
    values: Arc<Vec<f32>>,
}

#[pymethods]
impl PyLazyNodeMap {
    #[new]
    fn new(values: Vec<f32>) -> Self {
        Self {
            values: Arc::new(values),
        }
    }

    fn __len__(&self) -> usize {
        self.values.len()
    }

    fn __getitem__(&self, node_id: usize) -> PyResult<f32> {
        self.values
            .get(node_id)
            .copied()
            .ok_or_else(|| PyKeyError::new_err(format!("Node {node_id} not found")))
    }

    fn __contains__(&self, node_id: usize) -> bool {
        node_id < self.values.len()
    }

    fn to_numpy<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_slice(py, &self.values)
    }

    #[pyo3(signature = (limit=None))]
    fn to_dict(&self, py: Python<'_>, limit: Option<usize>) -> PyResult<Py<PyDict>> {
        let cap = limit.unwrap_or(self.values.len()).min(self.values.len());
        if cap > 5_000_000 {
            return Err(PyIndexError::new_err(
                "Refusing to materialize >5M Python dict entries without explicit limit; use to_numpy() or Arrow interop.",
            ));
        }
        let dict = PyDict::new(py);
        for (i, &val) in self.values.iter().take(cap).enumerate() {
            dict.set_item(i, val)?;
        }
        Ok(dict.unbind())
    }
}
