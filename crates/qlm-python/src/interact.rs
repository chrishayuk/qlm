//! Bindings for the interaction block (qlm_block::interact): `Interaction` and `BlockModel.with_interaction`.

use crate::args::{err, slice2};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_block as b;

/// An interaction block: o = (((x - mu) / sd) P * ((x - mu) / sd) R) O, added to state columns
/// at .. at + dout. P, R: din x rank; O: rank x dout; mu, sd: din (sd positive).
#[pyclass(name = "Interaction", module = "qlm", skip_from_py_object)]
#[derive(Clone)]
pub struct PyInteraction {
    pub(crate) inner: b::Interaction,
}

#[pymethods]
impl PyInteraction {
    #[new]
    #[pyo3(signature = (p, r, o, mu, sd, at=0))]
    fn new(
        p: PyReadonlyArray2<'_, f64>,
        r: PyReadonlyArray2<'_, f64>,
        o: PyReadonlyArray2<'_, f64>,
        mu: PyReadonlyArray1<'_, f64>,
        sd: PyReadonlyArray1<'_, f64>,
        at: usize,
    ) -> PyResult<Self> {
        let (din, rank) = p.as_array().dim();
        let (orank, dout) = o.as_array().dim();
        if r.as_array().dim() != (din, rank) || orank != rank {
            return Err(PyValueError::new_err(
                "P and R are din x rank and O is rank x dout",
            ));
        }
        let inner = b::Interaction::new(b::InteractionParts {
            din,
            rank,
            dout,
            at,
            mu: mu.as_array().to_vec(),
            sd: sd.as_array().to_vec(),
            p: slice2(&p, "P")?.to_vec(),
            r: slice2(&r, "R")?.to_vec(),
            o: slice2(&o, "O")?.to_vec(),
        })
        .map_err(err)?;
        Ok(PyInteraction { inner })
    }

    #[getter]
    fn din(&self) -> usize {
        self.inner.din()
    }
    #[getter]
    fn rank(&self) -> usize {
        self.inner.rank()
    }
    #[getter]
    fn dout(&self) -> usize {
        self.inner.dout()
    }
    /// The first state column the output is added to.
    #[getter]
    fn at(&self) -> usize {
        self.inner.at()
    }
}

/// The model with an interaction block, or without one (None).
pub(crate) fn with_interaction(
    m: &b::Model,
    block: Option<PyRef<'_, PyInteraction>>,
) -> PyResult<b::Model> {
    m.clone()
        .with_interaction(block.map(|b| b.inner.clone()))
        .map_err(PyValueError::new_err)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyInteraction>()
}
