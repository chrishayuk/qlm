//! Bindings for the interaction block (qlm_block::interact, qlm_block::fit::interact):
//! `Interaction` (outputs, credit) and `BlockModel.with_interaction`.

use crate::args::{err, slice2};
use crate::heads::arr;
use numpy::{PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use qlm_block as b;

/// An interaction block: o = (((x - mu) / sd) P * ((x - mu) / sd) R) O, added to state columns
/// at .. at + dout. P, R: din x rank; O: rank x dout; mu, sd: din (sd positive).
#[pyclass(name = "Interaction", module = "qlm", skip_from_py_object)]
#[derive(Clone)]
pub struct PyInteraction {
    pub(crate) inner: b::Interaction,
}

fn rows<'a>(a: &'a PyReadonlyArray2<'_, f64>, width: usize, what: &str) -> PyResult<&'a [f64]> {
    if a.as_array().ncols() != width {
        return Err(PyValueError::new_err(format!(
            "{what} must have {width} columns"
        )));
    }
    slice2(a, what)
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

    /// The block's outputs (rows x dout) for states (rows x din).
    fn outputs<'py>(
        &self,
        py: Python<'py>,
        states: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = rows(&states, self.inner.din(), "states")?;
        let n = x.len() / self.inner.din();
        let out = py.detach(|| self.inner.outputs(x)).map_err(err)?;
        arr(py, out, n, self.inner.dout())
    }

    /// Credit from output credit g (rows x dout): {"p", "r", "o"} in their own shapes and
    /// "state" (rows x din), the credit of the block's input through the block.
    fn grads<'py>(
        &self,
        py: Python<'py>,
        states: PyReadonlyArray2<'_, f64>,
        g: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let blk = &self.inner;
        let x = rows(&states, blk.din(), "states")?;
        let gd = rows(&g, blk.dout(), "the output credit")?;
        let n = x.len() / blk.din();
        let r = py.detach(|| blk.grads(x, gd)).map_err(err)?;
        let out = PyDict::new(py);
        out.set_item("p", arr(py, r.p, blk.din(), blk.rank())?)?;
        out.set_item("r", arr(py, r.r, blk.din(), blk.rank())?)?;
        out.set_item("o", arr(py, r.o, blk.rank(), blk.dout())?)?;
        out.set_item("state", arr(py, r.state, n, blk.din())?)?;
        Ok(out)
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
