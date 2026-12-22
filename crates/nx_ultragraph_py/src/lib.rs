pub mod columnar;
pub mod lazy_freeze;
pub mod lazy_node_map;
pub mod multi_topology;
pub mod mvcc;
pub mod tpc;

use pyo3::prelude::*;

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<lazy_freeze::PyUltraDiGraph>()?;
    m.add_class::<columnar::PyColumnarUltraGraph>()?;
    m.add_class::<multi_topology::PySemanticUltraGraph>()?;
    m.add_class::<mvcc::PyMvccUltraGraph>()?;
    m.add_class::<mvcc::PyPartitionedMvccUltraGraph>()?;
    m.add_class::<lazy_node_map::PyLazyNodeMap>()?;
    m.add_class::<tpc::PyPureTpcGraph>()?;
    Ok(())
}
