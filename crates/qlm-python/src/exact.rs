//! Bindings for the exact-context memory (qlm_block::exact) and the distribution mixtures
//! (qlm_block::mix): `ExactMemory`, `Gate`, `mix_log_linear`, `mix_linear`.

use crate::args::err;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_block as b;
use qlm_block::mix;
use std::sync::Arc;

#[allow(clippy::type_complexity)]
fn key_classes_of(
    k: Option<(Vec<Option<usize>>, Vec<PyReadonlyArray1<'_, i64>>)>,
) -> PyResult<Option<b::KeyClasses>> {
    let Some((offsets, tables)) = k else {
        return Ok(None);
    };
    let tables = (tables.iter())
        .map(|t| ids(t.as_slice().map_err(err)?, "key_classes"))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(Some(b::KeyClasses { offsets, tables }))
}

fn ids(v: &[i64], what: &str) -> PyResult<Vec<u32>> {
    v.iter()
        .map(|&t| {
            u32::try_from(t)
                .map_err(|_| PyValueError::new_err(format!("{what}: id {t} out of range")))
        })
        .collect()
}

fn f64s<'a>(a: &'a PyReadonlyArray1<'_, f64>, what: &str) -> PyResult<&'a [f64]> {
    a.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{what} must be contiguous float64")))
}

/// Exact-context count tables of orders 1..=order built from a token stream (int64 ids below
/// `vocab`; separators such as END are ordinary tokens), read as an interpolated Kneser-Ney
/// distribution with one discount; `floor` is added to every unigram count.
#[pyclass(name = "ExactMemory", module = "qlm", frozen, skip_from_py_object)]
pub struct PyExactMemory {
    /// Shared with the compositions that read it (`qlm.Composition`).
    pub(crate) inner: Arc<b::ExactMemory>,
}

#[pymethods]
impl PyExactMemory {
    #[new]
    /// `key_classes`: (offsets, tables) for class keys: `offsets[i]` is the index of the class table read at context
    /// offset i + 1 (1 = the token just before the predicted one) or None for the token itself; each table maps
    /// every token id to a class id (model data). None: every offset lexical.
    #[pyo3(signature = (tokens, vocab, *, order, discount, floor, key_classes=None))]
    fn new(
        py: Python<'_>,
        tokens: PyReadonlyArray1<'_, i64>,
        vocab: usize,
        order: usize,
        discount: f64,
        floor: f64,
        key_classes: Option<(Vec<Option<usize>>, Vec<PyReadonlyArray1<'_, i64>>)>,
    ) -> PyResult<Self> {
        let t = ids(tokens.as_slice().map_err(err)?, "tokens")?;
        let config = b::ExactConfig {
            order,
            discount,
            floor,
        };
        let classes = key_classes_of(key_classes)?;
        let inner = py
            .detach(|| b::ExactMemory::build_keyed(&t, vocab, config, classes))
            .map_err(err)?;
        Ok(PyExactMemory {
            inner: Arc::new(inner),
        })
    }

    /// A memory from its tables: a list, order 1 first, of (ctx uint64, next int64, count
    /// int64) arrays sorted by (ctx, next); keys pack `bits_for(vocab)` bits per token, oldest
    /// token most significant (the layout of `tables()` and of q-lm-arch v6/ngram5.py's npz).
    #[staticmethod]
    #[pyo3(signature = (vocab, tables, *, discount, floor, key_classes=None))]
    fn from_tables(
        vocab: usize,
        tables: Vec<(
            PyReadonlyArray1<'_, u64>,
            PyReadonlyArray1<'_, i64>,
            PyReadonlyArray1<'_, i64>,
        )>,
        discount: f64,
        floor: f64,
        key_classes: Option<(Vec<Option<usize>>, Vec<PyReadonlyArray1<'_, i64>>)>,
    ) -> PyResult<Self> {
        let classes = key_classes_of(key_classes)?;
        let mut orders = Vec::with_capacity(tables.len());
        for (c, n, k) in &tables {
            orders.push(b::OrderRows {
                ctx: c.as_slice().map_err(err)?.to_vec(),
                next: ids(n.as_slice().map_err(err)?, "next")?,
                count: ids(k.as_slice().map_err(err)?, "count")?,
            });
        }
        let config = b::ExactConfig {
            order: orders.len(),
            discount,
            floor,
        };
        Ok(PyExactMemory {
            inner: Arc::new(
                b::ExactMemory::from_tables_keyed(vocab, config, orders, classes).map_err(err)?,
            ),
        })
    }

    /// The class keys as (offsets, tables), or None when every offset is lexical.
    #[allow(clippy::type_complexity)]
    fn key_classes(&self) -> Option<(Vec<Option<usize>>, Vec<Vec<u32>>)> {
        self.inner
            .classes()
            .map(|k| (k.offsets.clone(), k.tables.clone()))
    }

    /// Bits per token in the context keys for a vocabulary of `vocab` ids.
    #[staticmethod]
    fn bits_for(vocab: usize) -> u32 {
        b::exact::key_bits(vocab)
    }

    /// The tables: a list, order 1 first, of (ctx uint64, next int64, count int64) arrays.
    fn tables<'py>(
        &self,
        py: Python<'py>,
    ) -> Vec<(
        Bound<'py, PyArray1<u64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
    )> {
        self.inner
            .tables()
            .iter()
            .map(|o| {
                (
                    o.ctx.clone().into_pyarray(py),
                    o.next
                        .iter()
                        .map(|&x| x as i64)
                        .collect::<Vec<_>>()
                        .into_pyarray(py),
                    o.count
                        .iter()
                        .map(|&x| x as i64)
                        .collect::<Vec<_>>()
                        .into_pyarray(py),
                )
            })
            .collect()
    }

    /// The next-token distribution after `history` (its last order - 1 tokens matter).
    fn dist<'py>(&self, py: Python<'py>, history: Vec<i64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let h = ids(&history, "history")?;
        Ok(self.inner.dist(&h).map_err(err)?.into_pyarray(py))
    }

    /// Per context length L = 1..order-1 the history covers: (L, types, total count).
    fn evidence(&self, history: Vec<i64>) -> PyResult<Vec<(usize, usize, u64)>> {
        let h = ids(&history, "history")?;
        Ok(self
            .inner
            .evidence(&h)
            .into_iter()
            .map(|e| (e.length, e.types, e.total))
            .collect())
    }

    /// `mix_log_linear(base_lp, self.dist(history), w, k_base, floor)` in one call.
    #[pyo3(signature = (base_lp, history, w, k_base=None, floor=1e-30))]
    fn mix_log_linear<'py>(
        &self,
        py: Python<'py>,
        base_lp: PyReadonlyArray1<'_, f64>,
        history: Vec<i64>,
        w: f64,
        k_base: Option<f64>,
        floor: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let h = ids(&history, "history")?;
        let p = self.inner.dist(&h).map_err(err)?;
        let out = mix::log_linear(
            f64s(&base_lp, "base_lp")?,
            &p,
            k_base.unwrap_or(1.0 - w),
            w,
            floor,
        )
        .map_err(err)?;
        Ok(out.into_pyarray(py))
    }

    fn unigram<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.unigram().to_vec().into_pyarray(py)
    }
    #[getter]
    fn vocab(&self) -> usize {
        self.inner.vocab()
    }
    #[getter]
    fn order(&self) -> usize {
        self.inner.config().order
    }
    #[getter]
    fn discount(&self) -> f64 {
        self.inner.config().discount
    }
    #[getter]
    fn floor(&self) -> f64 {
        self.inner.config().floor
    }
    #[getter]
    fn bits(&self) -> u32 {
        self.inner.bits()
    }
    /// Bytes of the tables and the unigram.
    #[getter]
    fn nbytes(&self) -> usize {
        self.inner.nbytes()
    }
    /// Rows per order, order 1 first.
    #[getter]
    fn rows(&self) -> Vec<usize> {
        self.inner.tables().iter().map(|o| o.len()).collect()
    }
}

/// A context-dependent mixture weight: lam = sigmoid(bias + sum_i coef_i x_i).
#[pyclass(name = "Gate", module = "qlm", frozen, skip_from_py_object)]
pub struct PyGate {
    inner: b::Gate,
}

#[pymethods]
impl PyGate {
    #[new]
    fn new(bias: f64, coef: Vec<f64>) -> Self {
        PyGate {
            inner: b::Gate { bias, coef },
        }
    }
    fn weight(&self, x: Vec<f64>) -> PyResult<f64> {
        self.inner.weight(&x).map_err(err)
    }
}

/// Log-linear (geometric) mixture: k_base * base_lp + w * log(max(other_p, floor)),
/// normalised; k_base defaults to 1 - w (weighted geometric mean).
#[pyfunction]
#[pyo3(signature = (base_lp, other_p, w, k_base=None, floor=1e-30))]
fn mix_log_linear<'py>(
    py: Python<'py>,
    base_lp: PyReadonlyArray1<'_, f64>,
    other_p: PyReadonlyArray1<'_, f64>,
    w: f64,
    k_base: Option<f64>,
    floor: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = mix::log_linear(
        f64s(&base_lp, "base_lp")?,
        f64s(&other_p, "other_p")?,
        k_base.unwrap_or(1.0 - w),
        w,
        floor,
    )
    .map_err(err)?;
    Ok(out.into_pyarray(py))
}

/// Linear mixture in the log domain: log((1 - lam) exp(base_lp) + lam max(other_p, floor)).
#[pyfunction]
#[pyo3(signature = (base_lp, other_p, lam, floor=1e-30))]
fn mix_linear<'py>(
    py: Python<'py>,
    base_lp: PyReadonlyArray1<'_, f64>,
    other_p: PyReadonlyArray1<'_, f64>,
    lam: f64,
    floor: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = mix::linear(
        f64s(&base_lp, "base_lp")?,
        f64s(&other_p, "other_p")?,
        lam,
        floor,
    )
    .map_err(err)?;
    Ok(out.into_pyarray(py))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyExactMemory>()?;
    m.add_class::<PyGate>()?;
    m.add_function(wrap_pyfunction!(mix_log_linear, m)?)?;
    m.add_function(wrap_pyfunction!(mix_linear, m)?)?;
    Ok(())
}
