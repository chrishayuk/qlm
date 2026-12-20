//! Bindings for value learning by graph walk (`qlm_block::fit::values`): `ReadGraph`.

use crate::args::{check_seq, err, slice2};
use crate::block::PyBlockModel;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use qlm_block as b;

/// The read graph of sentences under an F1 model's frozen threshold routes, for learning the
/// value table by graph walk (`qlm_block::fit::values`). Tables are rows x d float64 arrays.
#[pyclass(name = "ReadGraph", module = "qlm", skip_from_py_object)]
pub struct PyReadGraph {
    inner: b::ReadGraph,
    classes: Vec<Vec<usize>>,
}

fn table<'a>(
    g: &b::ReadGraph,
    a: &'a PyReadonlyArray2<'_, f64>,
    what: &str,
) -> PyResult<&'a [f64]> {
    if a.as_array().dim() != (g.rows, g.d) {
        return Err(PyValueError::new_err(format!(
            "{what} must be rows x d = {} x {}",
            g.rows, g.d
        )));
    }
    slice2(a, what)
}

fn work_dict<'py>(py: Python<'py>, w: &b::Work, o: &Bound<'py, PyDict>) -> PyResult<()> {
    let _ = py;
    o.set_item("positions", w.positions)?;
    o.set_item("products", w.products)?;
    o.set_item("updates", w.updates)?;
    o.set_item("hessians", w.hessians)?;
    Ok(())
}

#[pymethods]
impl PyReadGraph {
    /// `row_of` (one learned row per embedding row, e.g. its class) shares learned rows across
    /// tokens; `fixed` keeps the model's own value table as a fixed part of every read, so the
    /// learned rows are shared corrections.
    #[new]
    #[pyo3(signature = (model, seqs, row_of=None, fixed=false))]
    fn new(
        model: &PyBlockModel,
        seqs: Vec<Vec<usize>>,
        row_of: Option<Vec<usize>>,
        fixed: bool,
    ) -> PyResult<Self> {
        for s in &seqs {
            check_seq(&model.inner, s)?;
        }
        let k = row_of.as_ref().map(|r| r.iter().max().map_or(0, |x| x + 1));
        let ro = row_of.as_deref().zip(k);
        let inner =
            b::ReadGraph::build_mapped(&model.inner, &seqs, &b::Policy::Threshold, ro, fixed)
                .map_err(err)?;
        let classes = inner.colour_classes();
        Ok(PyReadGraph { inner, classes })
    }
    #[getter]
    fn n(&self) -> usize {
        self.inner.n
    }
    #[getter]
    fn rows(&self) -> usize {
        self.inner.rows
    }
    #[getter]
    fn d(&self) -> usize {
        self.inner.d
    }
    #[getter]
    fn nnz(&self) -> usize {
        self.inner.fwd_tok.len()
    }
    /// Consumer positions per value row.
    fn consumer_counts(&self) -> Vec<usize> {
        (0..self.inner.rows)
            .map(|j| self.inner.consumers(j).0.len())
            .collect()
    }
    /// Sizes of the colour classes (rows optimised together in a sweep).
    fn class_sizes(&self) -> Vec<usize> {
        self.classes.iter().map(Vec::len).collect()
    }

    /// F(V) in nats summed over positions (with lambda |V - V0|^2), and its gradient.
    fn objective<'py>(
        &self,
        py: Python<'py>,
        vals: PyReadonlyArray2<'py, f64>,
        v0: PyReadonlyArray2<'py, f64>,
        lam: f64,
    ) -> PyResult<(f64, Bound<'py, PyArray2<f64>>)> {
        let (v, a) = (
            table(&self.inner, &vals, "vals")?,
            table(&self.inner, &v0, "v0")?,
        );
        let g = &self.inner;
        let (f, grad, _) = py.detach(|| g.objective(v, a, lam));
        Ok((
            f,
            numpy::ndarray::Array2::from_shape_vec((g.rows, g.d), grad)
                .map_err(err)?
                .into_pyarray(py),
        ))
    }

    /// One graph-walk sweep over every read row (colour classes in turn, rows of a class in
    /// parallel). method "lbfgs" or "newton". Returns (new table, stats).
    /// `cache_mb` is a global budget for cached consumer logits across all threads (each row's
    /// limit is the budget divided by the thread count; rows beyond it recompute in chunks).
    #[pyo3(signature = (vals, v0, lam, method="lbfgs", tol=1e-6, max_steps=50, memory=8, cache_mb=1024.0))]
    #[allow(clippy::too_many_arguments)]
    fn sweep<'py>(
        &self,
        py: Python<'py>,
        vals: PyReadonlyArray2<'py, f64>,
        v0: PyReadonlyArray2<'py, f64>,
        lam: f64,
        method: &str,
        tol: f64,
        max_steps: usize,
        memory: usize,
        cache_mb: f64,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyDict>)> {
        let per_logits = (self.inner.v1 * 8) as f64;
        let max_cached =
            ((cache_mb * 1e6 / rayon::current_num_threads() as f64 / per_logits) as usize).max(1);
        let method = match method {
            "lbfgs" => b::Method::Lbfgs { memory },
            "newton" => b::Method::Newton,
            _ => return Err(PyValueError::new_err("method is \"lbfgs\" or \"newton\"")),
        };
        let mut v = table(&self.inner, &vals, "vals")?.to_vec();
        let a = table(&self.inner, &v0, "v0")?;
        let o = b::RowOpts {
            method,
            lambda: lam,
            tol,
            max_steps,
            max_cached,
        };
        let (g, cl) = (&self.inner, &self.classes);
        let st = py.detach(|| g.sweep(&mut v, a, &o, cl));
        let d = PyDict::new(py);
        d.set_item("rows", st.rows)?;
        d.set_item("decrease", st.decrease)?;
        d.set_item("steps", st.steps)?;
        d.set_item("evals", st.evals)?;
        d.set_item("converged", st.converged)?;
        d.set_item("stalled", st.stalled)?;
        d.set_item("dimension_errors", st.dimension_errors)?;
        d.set_item("indefinite", st.indefinite)?;
        d.set_item("max_steps", st.max_steps)?;
        d.set_item("max_grad_norm", st.max_grad_norm)?;
        d.set_item("max_cached_per_row", max_cached)?;
        work_dict(py, &st.work, &d)?;
        Ok((
            numpy::ndarray::Array2::from_shape_vec((g.rows, g.d), v)
                .map_err(err)?
                .into_pyarray(py),
            d,
        ))
    }

    /// The joint reference: L-BFGS over the whole table from `vals`. Returns (table, stats).
    #[pyo3(signature = (vals, v0, lam, tol=1e-6, max_steps=1000, memory=20))]
    #[allow(clippy::too_many_arguments)]
    fn joint_lbfgs<'py>(
        &self,
        py: Python<'py>,
        vals: PyReadonlyArray2<'py, f64>,
        v0: PyReadonlyArray2<'py, f64>,
        lam: f64,
        tol: f64,
        max_steps: usize,
        memory: usize,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyDict>)> {
        let mut v = table(&self.inner, &vals, "vals")?.to_vec();
        let a = table(&self.inner, &v0, "v0")?;
        let g = &self.inner;
        let mut w = b::Work::default();
        let r = py.detach(|| g.joint_lbfgs(&mut v, a, lam, tol, max_steps, memory, &mut w));
        let d = PyDict::new(py);
        d.set_item("decrease", r.decrease)?;
        d.set_item("steps", r.steps)?;
        d.set_item("evals", r.evals)?;
        d.set_item("grad_norm", r.grad_norm)?;
        d.set_item("status", format!("{:?}", r.status))?;
        work_dict(py, &w, &d)?;
        Ok((
            numpy::ndarray::Array2::from_shape_vec((g.rows, g.d), v)
                .map_err(err)?
                .into_pyarray(py),
            d,
        ))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyReadGraph>()?;
    Ok(())
}
