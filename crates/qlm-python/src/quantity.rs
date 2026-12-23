//! Bindings for computation over quantity state (qlm_block::quantity): `QuantityLexicon`,
//! `QuantityState`, `quantity_frame`, `derive` (with a Python callable as the selection
//! policy), `Derivations`.
//!
//! Values cross as their canonical text (`12`, `-7/3`; qlm-alu's form) and, where a policy
//! needs one, as a float.

use crate::args::err;
use num_traits::ToPrimitive;
use pyo3::prelude::*;
use pyo3::types::PyList;
use qlm_alu::{Alu, AluOp, Limits, Value};
use qlm_block as b;
use qlm_block::quantity::Record;
use std::collections::HashMap;
use std::ops::Range;

pub(crate) fn value(s: &str) -> PyResult<Value> {
    Value::parse_bounded(s, 4096).map_err(err)
}

pub(crate) fn value_f64(v: &Value) -> f64 {
    v.as_rational().and_then(|r| r.to_f64()).unwrap_or(f64::NAN)
}

pub(crate) fn alu(result_bits: u64, work_bits: u64) -> Alu {
    Alu::new(Limits::bounded(result_bits, work_bits))
}

/// The caller's lexicons for reading quantities (values as text, e.g. "1/2").
#[pyclass(name = "QuantityLexicon", module = "qlm", frozen, skip_from_py_object)]
#[derive(Clone)]
pub struct PyQuantityLexicon {
    pub(crate) inner: b::QuantityLexicon,
}

#[pymethods]
impl PyQuantityLexicon {
    #[new]
    #[pyo3(signature = (*, number_words, max_chars, prefixes, scale_after, sentence_end, question_end, not_in_question, frame_labels, label_sep, frame_window))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        number_words: HashMap<String, String>,
        max_chars: usize,
        prefixes: Vec<String>,
        scale_after: HashMap<String, String>,
        sentence_end: Vec<String>,
        question_end: Vec<String>,
        not_in_question: Vec<String>,
        frame_labels: Vec<String>,
        label_sep: String,
        frame_window: usize,
    ) -> PyResult<Self> {
        let vals = |m: HashMap<String, String>| -> PyResult<HashMap<String, Value>> {
            m.into_iter().map(|(k, v)| Ok((k, value(&v)?))).collect()
        };
        Ok(PyQuantityLexicon {
            inner: b::QuantityLexicon {
                number_words: vals(number_words)?,
                max_chars,
                prefixes,
                scale_after: vals(scale_after)?,
                sentence_end: sentence_end.into_iter().collect(),
                question_end: question_end.into_iter().collect(),
                not_in_question: not_in_question.into_iter().collect(),
                frame_labels: frame_labels.into_iter().collect(),
                label_sep,
                frame_window,
            },
        })
    }
}

/// (start, end) of the current question frame of a word sequence.
#[pyfunction]
fn quantity_frame(words: Vec<String>, lexicon: &PyQuantityLexicon) -> (usize, usize) {
    let r = b::quantity::frame(&words, &lexicon.inner);
    (r.start, r.end)
}

/// The quantity state of a token sequence.
#[pyclass(name = "QuantityState", module = "qlm", frozen, skip_from_py_object)]
pub struct PyQuantityState {
    pub(crate) inner: b::QuantityState,
}

#[pymethods]
impl PyQuantityState {
    #[new]
    #[pyo3(signature = (tokens, lexicon, *, result_bits, work_bits))]
    fn new(
        tokens: Vec<String>,
        lexicon: &PyQuantityLexicon,
        result_bits: u64,
        work_bits: u64,
    ) -> PyResult<Self> {
        let inner =
            b::transitional::quantity_state(&tokens, &lexicon.inner, &alu(result_bits, work_bits))
                .map_err(err)?;
        Ok(PyQuantityState { inner })
    }
    /// [(value text, value float, sentence, position, written as a word)].
    #[getter]
    fn records(&self) -> Vec<(String, f64, usize, usize, bool)> {
        (self.inner.records.iter())
            .map(|r: &Record| {
                (
                    r.value.to_string(),
                    value_f64(&r.value),
                    r.sentence,
                    r.position,
                    r.word,
                )
            })
            .collect()
    }
    /// [(start, end)] token ranges.
    #[getter]
    fn sentences(&self) -> Vec<(usize, usize)> {
        self.inner
            .sentences
            .iter()
            .map(|r| (r.start, r.end))
            .collect()
    }
    #[getter]
    fn question(&self) -> Option<usize> {
        self.inner.question
    }
    #[getter]
    fn tokens(&self) -> Vec<String> {
        self.inner.tokens.clone()
    }
}

/// A Python callable as the selection policy: `policy(level, items)` -> one score per item;
/// items are (op name or None, operands, value text, value float, used records, last sentence),
/// an operand ("r", record index) or ("d", derivation index).
pub(crate) struct PyPolicy<'py> {
    f: Bound<'py, PyAny>,
    pub(crate) error: Option<PyErr>,
}

impl<'py> PyPolicy<'py> {
    pub(crate) fn new(f: Bound<'py, PyAny>) -> Self {
        PyPolicy { f, error: None }
    }
}

fn operand(o: &b::Operand) -> (&'static str, usize) {
    match *o {
        b::Operand::Record(i) => ("r", i),
        b::Operand::Derived(j) => ("d", j),
    }
}

impl b::DerivationPolicy for PyPolicy<'_> {
    fn identity(&self) -> b::PolicyIdentity {
        b::PolicyIdentity::Caller
    }
    fn score(
        &mut self,
        _: &b::QuantityState,
        items: &[b::Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, b::PolicyError> {
        let py = self.f.py();
        let level = items[new.start].level;
        let run = || -> PyResult<Vec<f64>> {
            let list = derivation_list(py, items, new.clone())?;
            self.f.call1((level, list))?.extract()
        };
        run().map_err(|e| {
            let message = e.to_string();
            self.error = Some(e);
            b::PolicyError::Caller { message }
        })
    }
}

/// The new items of a level as a policy's Python callable receives them: (op name or None,
/// [("r" | "d", index)], value text, value as float, used records, last sentence).
pub(crate) fn derivation_list<'py>(
    py: Python<'py>,
    items: &[b::Derivation],
    new: Range<usize>,
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for d in &items[new] {
        let ops: Vec<(&str, usize)> = d.operands.iter().map(operand).collect();
        let t = (
            d.op.as_ref().map(|o| o.name()),
            ops,
            d.value.to_string(),
            value_f64(&d.value),
            d.used.clone(),
            d.last_sentence,
        );
        list.append(t)?;
    }
    Ok(list)
}

fn ops(names: Vec<String>) -> PyResult<Vec<AluOp>> {
    names
        .iter()
        .map(|s| s.parse::<AluOp>().map_err(err))
        .collect()
}

/// Every derivation of a state (enumerated and executed by the engine, scored by `policy`).
/// `capabilities`: acquired capabilities (`qlm.capabilities.Capability`) offered after the ALU
/// operations, in order (none by default: ALU only). `max_expansions` and `max_work`: the search's applications and ALU
/// work, stated by the caller (no default); the call fails when either is reached.
#[pyfunction]
#[pyo3(signature = (state, policy, *, ops, depth, beam, max_abs, bound_from, result_bits, work_bits, max_expansions, max_work, capabilities=Vec::new()))]
#[allow(clippy::too_many_arguments)]
fn derive(
    state: &PyQuantityState,
    policy: Bound<'_, PyAny>,
    ops: Vec<String>,
    depth: usize,
    beam: usize,
    max_abs: Option<String>,
    bound_from: usize,
    result_bits: u64,
    work_bits: u64,
    max_expansions: u64,
    max_work: u64,
    capabilities: Vec<PyRef<'_, crate::quantity_graph::PyCapability>>,
) -> PyResult<PyDerivations> {
    let cfg = derive_config(
        ops,
        depth,
        beam,
        max_abs,
        bound_from,
        max_expansions,
        max_work,
        &capabilities,
    )?;
    let mut p = PyPolicy::new(policy);
    match b::derive(&state.inner, &mut p, &cfg, &alu(result_bits, work_bits)) {
        Ok(d) => Ok(PyDerivations { inner: d }),
        Err(e) => Err(p.error.take().unwrap_or_else(|| err(e))),
    }
}

/// The search configuration of [`derive`] and `derive_on_graph`, every bound the caller's.
#[allow(clippy::too_many_arguments)]
pub(crate) fn derive_config(
    ops: Vec<String>,
    depth: usize,
    beam: usize,
    max_abs: Option<String>,
    bound_from: usize,
    max_expansions: u64,
    max_work: u64,
    capabilities: &[PyRef<'_, crate::quantity_graph::PyCapability>],
) -> PyResult<b::DeriveConfig> {
    Ok(b::DeriveConfig {
        ops: self::ops(ops)?,
        depth,
        beam,
        max_abs: max_abs.as_deref().map(value).transpose()?,
        bound_from,
        capabilities: capabilities.iter().map(|c| c.inner.clone()).collect(),
        max_expansions,
        max_work,
    })
}

/// Derivations, scores and probabilities.
#[pyclass(name = "Derivations", module = "qlm", frozen, skip_from_py_object)]
pub struct PyDerivations {
    pub(crate) inner: b::Derivations,
}

#[pymethods]
impl PyDerivations {
    /// [(level, op name or None, operands, value text)].
    #[getter]
    fn items(&self) -> Vec<(usize, Option<String>, Vec<(&'static str, usize)>, String)> {
        (self.inner.items.iter())
            .map(|d| {
                (
                    d.level,
                    d.op.as_ref().map(|o| o.name()),
                    d.operands.iter().map(operand).collect(),
                    d.value.to_string(),
                )
            })
            .collect()
    }
    #[getter]
    fn scores(&self) -> Vec<f64> {
        self.inner.scores.clone()
    }
    #[getter]
    fn probs(&self) -> Vec<f64> {
        self.inner.probs.clone()
    }
    #[getter]
    fn refused(&self) -> usize {
        self.inner.refused
    }
    /// The content id (hex) of the search that made them.
    #[getter]
    fn search_id(&self) -> String {
        self.inner.search.to_string()
    }
    /// The content id (hex) of the policy that scored them, when it is model data (a read_policy section); None
    /// otherwise, and policy_kind says why.
    #[getter]
    fn policy_id(&self) -> Option<String> {
        self.inner.policy.content_id().map(|i| i.to_string())
    }
    /// Which policy scored them: "section" (model data), "caller" (untracked) or "not_recorded" (read back from the
    /// graph, which does not record the policy).
    #[getter]
    fn policy_kind(&self) -> &'static str {
        self.inner.policy.kind()
    }
    /// P(value): [(value text, value float, p)] in order of first derivation.
    fn values(&self) -> Vec<(String, f64, f64)> {
        (self.inner.values().iter())
            .map(|(v, p)| (v.to_string(), value_f64(v), *p))
            .collect()
    }
    /// The said values: [(text, p)] under the expression rule (|v| ≤ max_abs, at most
    /// `max_places` decimal places; 0: integers only), renormalised.
    #[pyo3(signature = (*, max_abs, max_places))]
    fn said(&self, max_abs: &str, max_places: usize) -> PyResult<Vec<(String, f64)>> {
        let e = b::Expression {
            max_abs: value(max_abs)?,
            max_places,
        };
        e.check().map_err(err)?;
        Ok(e.distribution(&self.inner.values()))
    }
    fn __len__(&self) -> usize {
        self.inner.items.len()
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyQuantityLexicon>()?;
    m.add_class::<PyQuantityState>()?;
    m.add_class::<PyDerivations>()?;
    m.add_function(wrap_pyfunction!(quantity_frame, m)?)?;
    m.add_function(wrap_pyfunction!(derive, m)?)?;
    Ok(())
}
