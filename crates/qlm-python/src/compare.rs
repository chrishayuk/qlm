//! Bindings for the counted gate and the comparison primitives (qlm_block::counted_gate,
//! qlm_block::compare): `CountedGate`, `Comparison`, `AnswerTable`, `compare_equal`,
//! `compare_member`.

use crate::args::{err, slice2};
use crate::quantity::value;
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_alu::{Alu, Limits};
use qlm_block as b;
use qlm_block::compare::Item;
use std::collections::HashMap;

/// λ from hit/n counts with back-off to a coarser key: entries [(key components, n, hits)].
/// Key components are strings (the caller's encoding of its keys).
#[pyclass(name = "CountedGate", module = "qlm", frozen, skip_from_py_object)]
pub struct PyCountedGate {
    inner: b::CountedGate,
}

#[pymethods]
impl PyCountedGate {
    #[new]
    #[pyo3(signature = (entries, *, a, b, s, coarse_len, min_lam))]
    fn new(
        entries: Vec<(Vec<String>, f64, f64)>,
        a: f64,
        b: f64,
        s: f64,
        coarse_len: usize,
        min_lam: f64,
    ) -> PyResult<Self> {
        let p = b::GateParams {
            a,
            b,
            s,
            coarse_len,
            min_lam,
        };
        Ok(PyCountedGate {
            inner: b::CountedGate::from_counts(entries, p).map_err(err)?,
        })
    }
    fn lam(&self, key: Vec<String>) -> f64 {
        self.inner.lam(&key)
    }
    /// λ if the read applies (λ ≥ min_lam), else None.
    fn open(&self, key: Vec<String>) -> Option<f64> {
        self.inner.open(&key)
    }
    #[getter]
    fn nbytes(&self) -> usize {
        self.inner.nbytes()
    }
    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

/// A question's status against an entity's slot values: cosine over `embeddings` (rows) ≥ tau,
/// the most recent value of the word's kind decides; `content[t]`: t can be compared.
#[pyclass(name = "Comparison", module = "qlm", frozen, skip_from_py_object)]
pub struct PyComparison {
    inner: b::Comparison,
}

#[pymethods]
impl PyComparison {
    #[new]
    #[pyo3(signature = (embeddings, content, *, tau, normalize))]
    fn new(
        embeddings: PyReadonlyArray2<'_, f64>,
        content: PyReadonlyArray1<'_, bool>,
        tau: f64,
        normalize: bool,
    ) -> PyResult<Self> {
        let dim = embeddings.as_array().ncols();
        let rows = slice2(&embeddings, "embeddings")?.to_vec();
        let content = content.as_slice().map_err(err)?.to_vec();
        Ok(PyComparison {
            inner: b::Comparison::new(rows, dim, normalize, content, tau).map_err(err)?,
        })
    }
    /// "match", "mismatch", "unknown", or None (no entity with state among the question's
    /// tokens). `state`: {entity: [(value, time)]}.
    fn status(
        &self,
        question: Vec<u32>,
        state: HashMap<u32, Vec<(u32, u64)>>,
    ) -> Option<&'static str> {
        (self.inner)
            .status(
                &question,
                |t| state.contains_key(&t),
                |e| state.get(&e).cloned().unwrap_or_default(),
            )
            .map(|s| s.name())
    }
    fn cosine(&self, a: u32, b: u32) -> f64 {
        self.inner.cosine(a, b)
    }
}

/// P(answer | status): {status: {answer: count}}, smoothed by `smoothing` per answer.
#[pyclass(name = "AnswerTable", module = "qlm", frozen, skip_from_py_object)]
pub struct PyAnswerTable {
    inner: b::AnswerTable,
}

#[pymethods]
impl PyAnswerTable {
    #[new]
    #[pyo3(signature = (table, *, smoothing))]
    fn new(table: HashMap<String, HashMap<String, f64>>, smoothing: f64) -> PyResult<Self> {
        let mut t = HashMap::new();
        for (k, v) in table {
            let s = b::QuestionStatus::parse(&k)
                .ok_or_else(|| PyValueError::new_err(format!("unknown status {k:?}")))?;
            t.insert(s, v);
        }
        Ok(PyAnswerTable {
            inner: b::AnswerTable::new(t, smoothing).map_err(err)?,
        })
    }
    /// [(answer, p)] over the sorted answers, or None.
    fn distribution(&self, status: &str) -> PyResult<Option<Vec<(String, f64)>>> {
        let s = b::QuestionStatus::parse(status)
            .ok_or_else(|| PyValueError::new_err(format!("unknown status {status:?}")))?;
        Ok(self.inner.distribution(s))
    }
    #[getter]
    fn answers(&self) -> Vec<String> {
        self.inner.answers().to_vec()
    }
}

/// An item: an int is a token, a str a number's text.
fn item(o: &Bound<'_, PyAny>) -> PyResult<Item> {
    if let Ok(t) = o.extract::<u32>() {
        return Ok(Item::Token(t));
    }
    Ok(Item::Number(value(&o.extract::<String>()?)?))
}

fn exact() -> Alu {
    Alu::new(Limits::bounded(4096, 1 << 16))
}

/// Equality: numbers (text) exactly through the ALU's EQ, tokens (int) by identity.
#[pyfunction]
fn compare_equal(a: Bound<'_, PyAny>, b: Bound<'_, PyAny>) -> PyResult<bool> {
    b::compare::equal(&exact(), &item(&a)?, &item(&b)?).map_err(err)
}

/// Membership: x equals some item of its own kind.
#[pyfunction]
fn compare_member(x: Bound<'_, PyAny>, items: Vec<Bound<'_, PyAny>>) -> PyResult<bool> {
    let set: Vec<Item> = items.iter().map(item).collect::<PyResult<_>>()?;
    b::compare::member(&exact(), &item(&x)?, &set).map_err(err)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCountedGate>()?;
    m.add_class::<PyComparison>()?;
    m.add_class::<PyAnswerTable>()?;
    m.add_function(wrap_pyfunction!(compare_equal, m)?)?;
    m.add_function(wrap_pyfunction!(compare_member, m)?)?;
    Ok(())
}
