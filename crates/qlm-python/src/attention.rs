//! Bindings for the attention step's forward pass and parameter gradient
//! (`qlm_block::fit::attention`).
//!
//! ```python
//! cur = qlm.attn_queries(tok, offsets, start, end=None)   # END -> START resets with end=END
//! A = qlm.AttentionStep(EMB, EQ, tok, offsets, cur, edges=(1, 3, 7), values=None)
//! X = A.states(p)                  # n x 2d: [EMB[cur]; Σ α EMB[k]]
//! r = A.read(p)                    # n x dv: Σ α VAL[k] (dv = d and VAL = EMB without values)
//! dp = A.grad(p, g)                # summed over positions; g is n x dv
//! f, dp = A.loss_grad(p, W)        # mean NLL and its (mean) gradient, W (2d + 1) x V
//! f = A.loss(p, W)
//! ```
//!
//! `values` (rows x dv, the same token rows as EMB, finite) is a value table separate from the
//! addressing embedding: it changes `read` and `grad` only. `states` stays the embedding read;
//! `loss` and `loss_grad` (the embedding readout's objective) raise when `values` differs from
//! EMB.

use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_block::fit::attention as la;

fn verr(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn ids(a: &PyReadonlyArray1<'_, i64>, what: &str) -> PyResult<Vec<usize>> {
    let s = a
        .as_slice()
        .map_err(|_| verr(format!("{what} must be contiguous int64")))?;
    if s.iter().any(|&x| x < 0) {
        return Err(verr(format!("{what} has a negative entry")));
    }
    Ok(s.iter().map(|&x| x as usize).collect())
}

fn mat(a: &PyReadonlyArray2<'_, f64>, what: &str) -> PyResult<(Vec<f64>, usize)> {
    let cols = a.as_array().dim().1;
    let s = a
        .as_slice()
        .map_err(|_| verr(format!("{what} must be C-contiguous float64")))?;
    Ok((s.to_vec(), cols))
}

/// The query word of every position: START at each sequence's first position and, when `end`
/// is given, after every END inside a sequence (story chunks); otherwise the previous token.
#[pyfunction]
#[pyo3(signature = (tok, offsets, start, end=None))]
fn attn_queries<'py>(
    py: Python<'py>,
    tok: PyReadonlyArray1<'py, i64>,
    offsets: PyReadonlyArray1<'py, i64>,
    start: usize,
    end: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let seqs = la::Sequences {
        tok: ids(&tok, "tok")?,
        offsets: ids(&offsets, "offsets")?,
    };
    let (o, t) = (&seqs.offsets, &seqs.tok);
    if o.first() != Some(&0) || o.last() != Some(&t.len()) || o.windows(2).any(|w| w[1] < w[0]) {
        return Err(verr(
            "offsets must start at 0, be non-decreasing and end at len(tok)",
        ));
    }
    let cur = la::queries(&seqs, start, end);
    Ok(cur
        .into_iter()
        .map(|x| x as i64)
        .collect::<Vec<_>>()
        .into_pyarray(py))
}

/// The attention step's data: EMB (rows x d), EQ (rows x q1), sequences as flat `tok` with
/// `offsets` (S + 1), the query word per position `cur`, and the band edges. Parameters are
/// `p = [M (q1 x q1), bb (nb), qb (nb x q1)]` with nb = len(edges) + 1. `values` (optional,
/// rows x dv with the same rows as EMB, dv >= 1, finite) is the value table the read and the
/// gradient use in place of EMB: `read` is then n x dv and `grad` takes g as n x dv. `states`
/// is always [EMB[cur]; Σ α EMB[k]] (n x 2d); `loss` and `loss_grad` raise when `values`
/// differs from EMB. Every result is deterministic (fixed groups, independent of the thread
/// count).
#[pyclass(name = "AttentionStep", module = "qlm", skip_from_py_object)]
pub struct PyAttentionStep {
    inner: la::AttnStep,
}

impl PyAttentionStep {
    fn p<'a>(&self, p: &'a PyReadonlyArray1<'_, f64>) -> PyResult<&'a [f64]> {
        let s = p
            .as_slice()
            .map_err(|_| verr("p must be contiguous float64"))?;
        if s.len() != self.inner.n_params() {
            return Err(verr(format!(
                "p must have {} entries (M, bb, qb), got {}",
                self.inner.n_params(),
                s.len()
            )));
        }
        Ok(s)
    }

    fn w<'a>(&self, w: &'a PyReadonlyArray2<'_, f64>) -> PyResult<(&'a [f64], usize)> {
        if self.inner.values_differ() {
            return Err(verr(
                "loss and loss_grad are the embedding readout's objective; they refuse a value \
                 table that differs from EMB (compose read, the readout's credit and grad instead)",
            ));
        }
        let (r, v) = w.as_array().dim();
        if r != 2 * self.inner.d() + 1 {
            return Err(verr("W must be (2d + 1) x V"));
        }
        if self.inner.tokens().iter().any(|&t| t >= v) {
            return Err(verr("a target is out of the readout's range"));
        }
        let s = w
            .as_slice()
            .map_err(|_| verr("W must be C-contiguous float64"))?;
        Ok((s, v))
    }

    fn rows<'py>(
        &self,
        py: Python<'py>,
        data: Vec<f64>,
        cols: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(
            numpy::ndarray::Array2::from_shape_vec((self.inner.n(), cols), data)
                .map_err(verr)?
                .into_pyarray(py),
        )
    }
}

#[pymethods]
impl PyAttentionStep {
    #[new]
    #[pyo3(signature = (emb, eq, tok, offsets, cur, edges=vec![1, 3, 7], values=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        emb: PyReadonlyArray2<'_, f64>,
        eq: PyReadonlyArray2<'_, f64>,
        tok: PyReadonlyArray1<'_, i64>,
        offsets: PyReadonlyArray1<'_, i64>,
        cur: PyReadonlyArray1<'_, i64>,
        edges: Vec<usize>,
        values: Option<PyReadonlyArray2<'_, f64>>,
    ) -> PyResult<Self> {
        let (e, d) = mat(&emb, "EMB")?;
        let (q, q1) = mat(&eq, "EQ")?;
        let seqs = la::Sequences {
            tok: ids(&tok, "tok")?,
            offsets: ids(&offsets, "offsets")?,
        };
        let bands = la::Bands::new(edges).map_err(verr)?;
        let mut inner =
            la::AttnStep::new(e, d, q, q1, seqs, ids(&cur, "cur")?, bands).map_err(verr)?;
        if let Some(vals) = values {
            let rows = emb.as_array().dim().0;
            let (vr, dv) = vals.as_array().dim();
            if vr != rows || dv == 0 {
                return Err(verr(format!(
                    "values must be rows x dv with the same {rows} rows as EMB and dv >= 1, got {vr} x {dv}"
                )));
            }
            let (v, dv) = mat(&vals, "values")?;
            inner = inner.with_values(v, dv).map_err(verr)?;
        }
        Ok(PyAttentionStep { inner })
    }

    /// Positions (rows of states, read and g).
    #[getter]
    fn n(&self) -> usize {
        self.inner.n()
    }
    #[getter]
    fn d(&self) -> usize {
        self.inner.d()
    }
    /// Width of the read and of grad's g: the value table's width, else d.
    #[getter]
    fn dv(&self) -> usize {
        self.inner.dv()
    }
    /// Whether a value table was given.
    #[getter]
    fn has_values(&self) -> bool {
        self.inner.has_values()
    }
    #[getter]
    fn q1(&self) -> usize {
        self.inner.q1()
    }
    #[getter]
    fn n_params(&self) -> usize {
        self.inner.n_params()
    }
    #[getter]
    fn n_bands(&self) -> usize {
        self.inner.bands().count()
    }
    #[getter]
    fn edges(&self) -> Vec<usize> {
        self.inner.bands().edges().to_vec()
    }
    /// Scored (query, key) pairs per evaluation (never materialised).
    #[getter]
    fn pairs(&self) -> u64 {
        self.inner.pairs()
    }

    /// The reads Σ α VAL[k], n x dv (Σ α EMB[k], n x d, without a value table).
    fn read<'py>(
        &self,
        py: Python<'py>,
        p: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let ps = self.p(&p)?;
        let r = py.detach(|| self.inner.read(ps));
        self.rows(py, r, self.inner.dv())
    }

    /// Every position's attention weights α: (alpha, starts), alpha flattened in position order
    /// (position t of a sequence has t - 1 candidates, its earlier tokens in order) and starts
    /// each position's offset into it (n + 1 entries). The kernel the reads use.
    fn weights<'py>(
        &self,
        py: Python<'py>,
        p: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<u64>>)> {
        let ps = self.p(&p)?;
        let (al, starts) = py.detach(|| self.inner.weights_of(ps));
        let starts: Vec<u64> = starts.into_iter().map(|s| s as u64).collect();
        Ok((al.into_pyarray(py), starts.into_pyarray(py)))
    }

    /// The readout's states [EMB[cur]; Σ α EMB[k]], n x 2d (lcurve.py's `states`); always the
    /// embedding read, whether or not a value table was given.
    fn states<'py>(
        &self,
        py: Python<'py>,
        p: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let ps = self.p(&p)?;
        let x = py.detach(|| self.inner.states(ps));
        self.rows(py, x, 2 * self.inner.d())
    }

    /// The attention-parameter gradient from the readout's credit g (n x dv: the loss gradient
    /// with respect to each position's read), summed over positions (lcurve.py's `attn_grad`,
    /// with a = g · VAL[k] when a value table was given).
    fn grad<'py>(
        &self,
        py: Python<'py>,
        p: PyReadonlyArray1<'py, f64>,
        g: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let ps = self.p(&p)?;
        let (n, dv) = (self.inner.n(), self.inner.dv());
        let gd = g.as_array().dim();
        if gd != (n, dv) {
            return Err(verr(format!(
                "g must be n x dv = {n} x {dv}, got {} x {}",
                gd.0, gd.1
            )));
        }
        let gs = g
            .as_slice()
            .map_err(|_| verr("g must be C-contiguous float64"))?;
        Ok(py.detach(|| self.inner.grad(ps, gs)).into_pyarray(py))
    }

    /// Mean NLL (nats) of each position's token under the readout W, (2d + 1) x V.
    fn loss(
        &self,
        py: Python<'_>,
        p: PyReadonlyArray1<'_, f64>,
        w: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<f64> {
        let ps = self.p(&p)?;
        let (ws, v) = self.w(&w)?;
        Ok(py.detach(|| self.inner.loss(ps, ws, v)))
    }

    /// Mean NLL and its gradient with respect to p (mean over positions), lcurve.py's
    /// `loss_grad`: states, `linear_nll_grad_input`, then `grad`.
    fn loss_grad<'py>(
        &self,
        py: Python<'py>,
        p: PyReadonlyArray1<'py, f64>,
        w: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(f64, Bound<'py, PyArray1<f64>>)> {
        let ps = self.p(&p)?;
        let (ws, v) = self.w(&w)?;
        let (f, g) = py.detach(|| self.inner.loss_grad(ps, ws, v));
        Ok((f, g.into_pyarray(py)))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAttentionStep>()?;
    m.add_function(wrap_pyfunction!(attn_queries, m)?)?;
    Ok(())
}
