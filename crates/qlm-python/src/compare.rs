//! Bindings for the counted gate and the comparison primitives (qlm_block::counted_gate,
//! qlm_block::compare): `CountedGate`, `Comparison`, `AnswerTable`, `compare_equal`,
//! `compare_member`.

use crate::args::{err, slice2};
use crate::quantity::value;
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use qlm_alu::{Alu, Limits};
use qlm_block as b;
use qlm_block::compare::Item;
use std::collections::HashMap;

/// λ from hit/n counts with back-off to a coarser key. `vocab`: the base vocabulary in id
/// order (the start of the table's word pool; may be empty). `entries`: [(key words, n, hits)],
/// a key a list of up to `width` words, None for "no word"; a shorter key is padded.
#[pyclass(name = "CountedGate", module = "qlm", frozen, skip_from_py_object)]
pub struct PyCountedGate {
    pub(crate) inner: b::CountedGate,
}

fn refs(k: &[Option<String>]) -> Vec<Option<&str>> {
    k.iter().map(|x| x.as_deref()).collect()
}

#[pymethods]
impl PyCountedGate {
    #[new]
    #[pyo3(signature = (vocab, entries, *, a, b, s, width, coarse_len, min_lam))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        vocab: Vec<String>,
        entries: Vec<(Vec<Option<String>>, u64, u64)>,
        a: f64,
        b: f64,
        s: f64,
        width: usize,
        coarse_len: usize,
        min_lam: f64,
    ) -> PyResult<Self> {
        let p = b::GateParams {
            a,
            b,
            s,
            width,
            coarse_len,
            min_lam,
        };
        let it = entries.iter().map(|(k, n, h)| (refs(k), *n, *h));
        Ok(PyCountedGate {
            inner: b::CountedGate::from_counts(&vocab, it, p).map_err(err)?,
        })
    }
    /// λ of a key (a list of words, None for "no word").
    fn lam(&self, key: Vec<Option<String>>) -> PyResult<f64> {
        self.inner.lam(&refs(&key)).map_err(err)
    }
    /// λ of a key given as the table's symbol ids (see `symbol`).
    fn lam_ids(&self, ids: Vec<u32>) -> PyResult<f64> {
        self.inner.lam_ids(&ids).map_err(err)
    }
    /// λ if the read applies (λ ≥ min_lam), else None.
    fn open(&self, key: Vec<Option<String>>) -> PyResult<Option<f64>> {
        self.inner.open(&refs(&key)).map_err(err)
    }
    /// The symbol id of a word (None: "no word"), or None if the pool lacks it.
    #[pyo3(signature = (word))]
    fn symbol(&self, word: Option<String>) -> Option<u32> {
        self.inner.symbol(word.as_deref())
    }
    #[getter]
    fn nbytes(&self) -> usize {
        self.inner.nbytes()
    }
    #[getter]
    fn n_words(&self) -> usize {
        self.inner.n_words()
    }
    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

/// A question's status against an entity's slot values: cosine over `embeddings` (rows) ≥ tau,
/// the most recent value of the word's kind decides; `content[t]`: t can be compared.
#[pyclass(name = "Comparison", module = "qlm", frozen, skip_from_py_object)]
pub struct PyComparison {
    pub(crate) inner: b::Comparison,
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
    /// tokens). `state`: {entity: slots}, slots a dict {slot: (value, time)} (the research
    /// state's own form) or a list [(value, time)]. Read in place: only the question's tokens
    /// are looked up, and only the first entity's slots are read.
    fn status(
        &self,
        question: Vec<u32>,
        state: Bound<'_, PyDict>,
    ) -> PyResult<Option<&'static str>> {
        let error: std::cell::RefCell<Option<PyErr>> = std::cell::RefCell::new(None);
        let has = |t: u32| state.contains(t).unwrap_or(false);
        let values = |e: u32| -> Vec<(u32, u64)> {
            let read = || -> PyResult<Vec<(u32, u64)>> {
                let Some(sl) = state.get_item(e)? else {
                    return Ok(Vec::new());
                };
                let it = match sl.cast::<PyDict>() {
                    Ok(d) => d.values().into_any(),
                    Err(_) => sl,
                };
                it.try_iter()?.map(|x| x?.extract()).collect()
            };
            read().unwrap_or_else(|x| {
                *error.borrow_mut() = Some(x);
                Vec::new()
            })
        };
        let st = self.inner.status(&question, has, values);
        match error.into_inner() {
            Some(e) => Err(e),
            None => Ok(st.map(|s| s.name())),
        }
    }
    fn cosine(&self, a: u32, b: u32) -> f64 {
        self.inner.cosine(a, b)
    }
}

/// P(answer | status): {status: {answer: count}}, smoothed by `smoothing` per answer.
#[pyclass(name = "AnswerTable", module = "qlm", frozen, skip_from_py_object)]
pub struct PyAnswerTable {
    pub(crate) inner: b::AnswerTable,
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

/// Result bits of the comparison helpers' exact ALU.
const COMPARE_RESULT_BITS: u64 = 4096;
/// Work bits of the comparison helpers' exact ALU. Deliberately not the engine's: a model's reads take their ALU
/// limits from its checkpoint (`numeric_read.result_bits` / `work_bits`), while these research helpers compare two
/// given numbers once, so a generous fixed bound only guards against an unbounded input. (qlm-synth's 8192 is a test
/// fixture's limit, not a default.)
const COMPARE_WORK_BITS: u64 = 1 << 16;

fn exact() -> Alu {
    Alu::new(Limits::bounded(COMPARE_RESULT_BITS, COMPARE_WORK_BITS))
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
