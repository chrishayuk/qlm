//! `Capability`: an acquired capability offered to `derive`, every bound stated by the caller.

use crate::call::{id_of, operation};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_block::invoke::Invocable;
use qlm_block::Domain;

/// An acquired capability offered to `derive`: a library entry (JSON text; two inputs, one output)
/// applied only inside its `domain` ("non_negative_integers" or "any"), each application bounded by
/// `work` steps and `store_bits` of callee store. `id` is its content identity.
#[pyclass(name = "Capability", module = "qlm", frozen, skip_from_py_object)]
pub(crate) struct PyCapability {
    pub(crate) inner: Invocable,
}

#[pymethods]
impl PyCapability {
    #[new]
    #[pyo3(signature = (entry, *, name, domain, work, store_bits))]
    fn new(entry: &str, name: String, domain: &str, work: u64, store_bits: u64) -> PyResult<Self> {
        let op = operation(entry)?;
        let domain = match domain {
            "non_negative_integers" => Domain::NonNegativeIntegers,
            "any" => Domain::Any,
            d => {
                return Err(PyValueError::new_err(format!(
                    "unknown domain {d:?} (non_negative_integers, any)"
                )))
            }
        };
        if op.inputs.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "capability {name} is not binary with one output"
            )));
        }
        let inner = Invocable {
            id: id_of(&op)?,
            name,
            op,
            domain,
            work,
            store_bits,
            contract: None,
        };
        inner
            .check()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyCapability { inner })
    }
    #[getter]
    fn id(&self) -> String {
        self.inner.id.to_string()
    }
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCapability>()?;
    Ok(())
}
