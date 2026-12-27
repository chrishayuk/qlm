//! Story execution for Python: `BlockModel.story_session`.

use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};
use qlm_block as b;
use std::sync::Arc;

fn story_err(e: b::story::StoryError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// A story's admission policy from Python: `{"memory": RULES}`, a missing or
/// None reader admitting everything; RULES maps provenance modes to "all" or a count (the most
/// recent sentences of that mode), and a mode not named is not admitted.
pub(crate) fn admission(o: Option<&Bound<'_, PyDict>>) -> PyResult<Option<b::StoryAdmission>> {
    use qlm_wgraph::{Admission, Admit};
    let Some(o) = o else { return Ok(None) };
    let mut out = b::StoryAdmission::default();
    for (reader, rules) in o.iter() {
        let reader: String = reader.extract()?;
        let slot = match reader.as_str() {
            "memory" => &mut out.memory,
            r => {
                return Err(PyValueError::new_err(format!(
                    "unknown reader {r:?} (memory)"
                )))
            }
        };
        if rules.is_none() {
            continue;
        }
        let mut list = Vec::new();
        for (mode, admit) in rules.cast::<PyDict>()?.iter() {
            let mode = crate::graph_state::mode(&mode.extract::<String>()?)?;
            let admit = match (admit.extract::<usize>(), admit.extract::<String>()) {
                // a Python bool is also an int: True would read as "the last one"
                (Ok(n), _) if !admit.is_instance_of::<PyBool>() => Admit::Last(n),
                (_, Ok(s)) if s == "all" => Admit::All,
                _ => return Err(PyValueError::new_err("a rule is \"all\" or a count")),
            };
            list.push((mode, admit));
        }
        *slot = Some(Admission::new(list).map_err(PyValueError::new_err)?);
    }
    Ok(Some(out))
}

pub(crate) fn limits(max_tokens: usize) -> b::StoryLimits {
    b::StoryLimits { max_tokens }
}

/// A story run one token at a time (`qlm_block::StorySession`): sentences restart the block at
/// START after END; each sentence has the block's own distribution. Created by
/// `BlockModel.story_session(max_tokens, policy)`.
#[pyclass(name = "StorySession", module = "qlm", unsendable)]
pub struct PyStorySession {
    inner: b::StorySession<Arc<b::Model>>,
}

impl PyStorySession {
    pub(crate) fn new(
        m: Arc<b::Model>,
        policy: b::Policy,
        max_tokens: usize,
        path: b::ReadPath,
        admission: Option<b::StoryAdmission>,
    ) -> PyResult<Self> {
        let inner = b::StorySession::on_path(m, policy, limits(max_tokens), path)
            .map_err(PyValueError::new_err)?;
        Ok(PyStorySession {
            inner: match admission {
                None => inner,
                Some(a) => inner.with_admission(a),
            },
        })
    }
}

#[pymethods]
impl PyStorySession {
    /// What produced this session's results, for a run's record: {"model_id", "derivation" (None: the
    /// checkpoint as it is), "engine_revision", "admission" (the policy, or "off")}.
    fn record(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::to_py_json(py, &self.inner.record())
    }

    /// Append a token (END closes the sentence); returns its log-probability (nats). `origin`:
    /// what produced it, a provenance mode ("observed" for given text, "statistical" for sampled
    /// text, ...), recorded on its Token node; required under an admission policy.
    #[pyo3(signature = (tok, origin=None))]
    fn push(&mut self, tok: usize, origin: Option<&str>) -> PyResult<f64> {
        match origin.map(crate::graph_state::mode).transpose()? {
            None => self.inner.push(tok),
            Some(m) => self.inner.push_from(tok, m),
        }
        .map_err(story_err)
    }

    /// Append a token without scoring it (a prompt); `origin` as for `push`.
    #[pyo3(signature = (tok, origin=None))]
    fn push_unscored(&mut self, tok: usize, origin: Option<&str>) -> PyResult<()> {
        match origin.map(crate::graph_state::mode).transpose()? {
            None => self.inner.push_unscored(tok),
            Some(m) => self.inner.push_unscored_from(tok, m),
        }
        .map_err(story_err)
    }

    /// The next token's log-probabilities over words and END.
    fn next_log_probs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.next_log_probs().into_pyarray(py)
    }

    /// The block's own next-token logits.
    fn base_logits<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.base_logits().into_pyarray(py)
    }

    /// The readout input at the next position: the vector the readout multiplies to give
    /// ``base_logits()`` (the block state). Call it before
    /// each ``push`` to collect a sentence's states.
    fn readout_input<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.readout_input().into_pyarray(py)
    }

    /// The next position's reads and the addressing behind them; the session is unchanged.
    /// `addressing[name]`: the eligible candidates' `index` (position in the sentence, -1 for
    /// START; for `story` the candidate's rank), `token`, unnormalised `score`, working-graph
    /// `node` and its `provenance` (None where the graph records none: a token given no `origin`).
    /// `reads[name]`: the route (`index`, `weight`) through `addressing[addressed_by]`, the
    /// `retrieved` values before projection and the `contribution` to columns d .. 2d. `base`,
    /// `combined` (every read added) and `x` (`readout_input()`) are the states.
    fn inspect<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::features::inspected(py, &self.inner)
    }

    /// The next token by inverse-CDF sampling with a uniform draw u in [0, 1).
    fn sample(&self, u: f64) -> PyResult<usize> {
        if !(0.0..1.0).contains(&u) {
            return Err(PyValueError::new_err("u must be in [0, 1)"));
        }
        Ok(self.inner.sample(u))
    }

    /// Begin a new story.
    fn reset(&mut self) -> PyResult<()> {
        self.inner.reset().map_err(story_err)
    }

    /// Summed log-probability of the appended tokens; None if any was unscored.
    #[getter]
    fn total_logp(&self) -> Option<f64> {
        self.inner.total_logp()
    }

    /// Per appended token, its log-probability, or None where appended unscored.
    fn history(&self) -> Vec<Option<f64>> {
        self.inner.history().to_vec()
    }

    /// Completed sentences.
    #[getter]
    fn sentences(&self) -> usize {
        self.inner.state().sentences()
    }

    /// Tokens appended since the story began (END included).
    #[getter]
    fn tokens(&self) -> usize {
        self.inner.state().tokens()
    }

    /// The current sentence so far.
    #[getter]
    fn current(&self) -> Vec<usize> {
        self.inner.state().current().to_vec()
    }

    /// The whole story's counts: (word, count over completed sentences, last sentence), in
    /// first-occurrence order. Under an admission policy its `memory` reader may see fewer.
    fn story_counts(&self) -> Vec<(usize, u32, usize)> {
        let st = self.inner.state();
        st.story_words()
            .iter()
            .map(|&w| (w, st.count(w), st.last_sentence(w).unwrap()))
            .collect()
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStorySession>()?;
    Ok(())
}
