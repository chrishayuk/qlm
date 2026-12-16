//! `qlm.block.AddressTable`: a native E3 address table built from its counts (model data), and written to a checkpoint
//! with `write_sections(base, out, ..., numeric_address=table, replace=True)` (the parent's numeric read with this
//! table). The construction path for the table; no transitional object is involved.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_block::compose::{AddressEstimator, AddressTable};

type Cells = Vec<(Vec<Option<String>>, u64, u64)>;

/// An address table: `families` in key order (of "R", "Q", "P", "K", "c1", "c2"), `bins` one list per family (edges
/// strictly increasing from 0 for R, Q and P; empty for the others), `classes` an acquired class per base id, END
/// included (-1: no class), `value` and `boolean` each read's cells [(key strings, n, h)] (a key component None
/// for "no word"), and CountedGate's estimator (`a`, `b`, `s`, `coarse_len`, `min_lam`).
#[pyclass(
    name = "AddressTable",
    module = "qlm.block",
    frozen,
    skip_from_py_object
)]
pub struct PyAddressTable {
    pub(crate) inner: AddressTable,
}

#[pymethods]
impl PyAddressTable {
    #[new]
    #[pyo3(signature = (families, bins, classes, value, boolean=None, *, a, b, s, coarse_len, min_lam))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        families: Vec<String>,
        bins: Vec<Vec<u64>>,
        classes: Vec<i64>,
        value: Cells,
        boolean: Option<Cells>,
        a: f64,
        b: f64,
        s: f64,
        coarse_len: usize,
        min_lam: f64,
    ) -> PyResult<Self> {
        let classes = (classes.iter())
            .map(|&k| match k {
                -1 => Ok(None),
                k if (0..u32::MAX as i64).contains(&k) => Ok(Some(k as u32)),
                k => Err(PyValueError::new_err(format!(
                    "class {k}: -1 or a class index"
                ))),
            })
            .collect::<PyResult<Vec<_>>>()?;
        let est = AddressEstimator {
            a,
            b,
            s,
            coarse_len,
            min_lam,
        };
        let inner =
            AddressTable::from_counts(families, bins, &classes, &value, boolean.as_deref(), est)
                .map_err(PyValueError::new_err)?;
        Ok(PyAddressTable { inner })
    }

    /// A read's weight under `key` (the value read's, or the Boolean read's with `boolean`; None: the table has
    /// no Boolean read).
    #[pyo3(signature = (key, boolean=false))]
    fn lam(&self, key: Vec<Option<String>>, boolean: bool) -> PyResult<Option<f64>> {
        self.inner.lam(&key, boolean).map_err(PyValueError::new_err)
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAddressTable>()
}
