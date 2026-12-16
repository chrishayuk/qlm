//! Story execution for Python: `BlockModel.story_session`, `BlockModel.score_stories`,
//! `BlockModel.story()`, and `qlm.story_section` (the checkpoint section, written by the engine's
//! own writer so Python and Rust share one format).

use crate::args::err;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};
use qlm_block as b;
use qlm_block::story::SparseRows;
use rayon::prelude::*;
use std::sync::Arc;

fn story_err(e: b::story::StoryError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// A story's admission policy from Python: `{"story_read": RULES, "memory": RULES}`, a missing or
/// None reader admitting everything; RULES maps provenance modes to "all" or a count (the most
/// recent sentences of that mode), and a mode not named is not admitted.
pub(crate) fn admission(o: Option<&Bound<'_, PyDict>>) -> PyResult<Option<b::StoryAdmission>> {
    use qlm_wgraph::{Admission, Admit};
    let Some(o) = o else { return Ok(None) };
    let mut out = b::StoryAdmission::default();
    for (reader, rules) in o.iter() {
        let reader: String = reader.extract()?;
        let slot = match reader.as_str() {
            "story_read" => &mut out.story_read,
            "memory" => &mut out.memory,
            r => {
                return Err(PyValueError::new_err(format!(
                    "unknown reader {r:?} (story_read, memory)"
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

/// The model's story memory: params, status, classes, table sizes; None without one.
pub(crate) fn info<'py>(py: Python<'py>, m: &b::Model) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(s) = &m.story else { return Ok(None) };
    let o = PyDict::new(py);
    let p = PyDict::new(py);
    p.set_item("cache_content", s.params.cache_content)?;
    p.set_item("cache_stop", s.params.cache_stop)?;
    p.set_item("trigger", s.params.trigger)?;
    p.set_item("signed", s.params.signed)?;
    p.set_item("in_sentence", s.params.in_sentence)?;
    o.set_item("params", p)?;
    o.set_item("status", &s.status)?;
    o.set_item("classes", s.classes.count())?;
    o.set_item("trigger_nnz", s.trigger.nnz())?;
    o.set_item("signed_nnz", s.signed.nnz())?;
    o.set_item("stopwords", s.stop.iter().filter(|&&x| x).count())?;
    Ok(Some(o))
}

/// Per story, every token's log-probability (nats), by the full path (each sentence run whole),
/// stories in parallel. A story is a list of sentences, each a list of token ids ending in END.
pub(crate) fn score<'py>(
    py: Python<'py>,
    m: &b::Model,
    stories: &[Vec<Vec<usize>>],
    policy: &b::Policy,
    max_tokens: usize,
) -> PyResult<Vec<Bound<'py, PyArray1<f64>>>> {
    let out: Vec<Result<Vec<f64>, b::story::StoryError>> = py.detach(|| {
        stories
            .par_iter()
            .map(|s| b::score_story(m, s, policy, limits(max_tokens)))
            .collect()
    });
    out.into_iter()
        .map(|r| r.map(|v| v.into_pyarray(py)).map_err(story_err))
        .collect()
}

/// A story run one token at a time (`qlm_block::StorySession`): sentences restart the block at
/// START after END; story memory corrects every prediction. Created by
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

    /// The next token's log-probabilities over words and END, story corrections applied.
    fn next_log_probs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.next_log_probs().into_pyarray(py)
    }

    /// The story corrections applied to caller-supplied sentence logits (research sentence models).
    fn log_probs_from<'py>(
        &self,
        py: Python<'py>,
        z: Vec<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.inner
            .log_probs_from(z)
            .map(|lp| lp.into_pyarray(py))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// The block's own next-token logits, before the story corrections.
    fn base_logits<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.base_logits().into_pyarray(py)
    }

    /// The readout input at the next position: the vector the readout multiplies to give
    /// ``base_logits()`` (block state, story read added, interaction block applied). Call it before
    /// each ``push`` to collect a sentence's states.
    fn readout_input<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.readout_input().into_pyarray(py)
    }

    /// The model's readout terms over named rows at the next position, in list order: per term {"row": the row the
    /// readout multiplies (read from the position's node, `readout.term{i}`), "contribution": what it adds to the
    /// logits after its filters}. `base_logits()` is the block's readout plus the contributions, added in order.
    /// Empty without readout terms.
    fn readout_terms<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        (self.inner.readout_terms().into_iter())
            .map(|t| {
                let d = PyDict::new(py);
                d.set_item("row", t.row.into_pyarray(py))?;
                d.set_item("contribution", t.contribution.into_pyarray(py))?;
                Ok(d)
            })
            .collect()
    }

    /// The readout terms' rows at the next position, as the readout reads them from the position's node (list
    /// order); None without readout terms.
    fn readout_rows<'py>(&self, py: Python<'py>) -> Option<Vec<Bound<'py, PyArray1<f64>>>> {
        (self.inner.readout_rows())
            .map(|rows| rows.into_iter().map(|r| r.into_pyarray(py)).collect())
    }

    /// An intervention: replaces the readout terms' rows at the next position on its node (`rows[i]`: term i's),
    /// so the readout and every read of the node see them until the next token; the next position is computed
    /// afresh from the story. Refused (ValueError, nothing changed): a model without readout terms, a count or a
    /// width that is not the terms', a value that is not finite.
    fn set_readout_rows(&mut self, rows: Vec<PyReadonlyArray1<'_, f64>>) -> PyResult<()> {
        let rows: Vec<Vec<f64>> = rows.iter().map(|r| r.as_array().to_vec()).collect();
        self.inner.set_readout_rows(&rows).map_err(story_err)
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
    /// first-occurrence order. Under an admission policy the story memory may see fewer.
    fn story_counts(&self) -> Vec<(usize, u32, usize)> {
        let st = self.inner.state();
        st.story_words()
            .iter()
            .map(|&w| (w, st.count(w), st.last_sentence(w).unwrap()))
            .collect()
    }
}

fn csr(
    v1: usize,
    name: &str,
    t: (
        PyReadonlyArray1<'_, i64>,
        PyReadonlyArray1<'_, i64>,
        PyReadonlyArray1<'_, f64>,
    ),
) -> PyResult<SparseRows> {
    let nonneg = |a: &PyReadonlyArray1<'_, i64>, what: &str| -> PyResult<Vec<usize>> {
        a.as_array()
            .iter()
            .map(|&x| {
                usize::try_from(x)
                    .map_err(|_| PyValueError::new_err(format!("{name} {what}: {x} is negative")))
            })
            .collect()
    };
    let indptr = nonneg(&t.0, "indptr")?;
    let indices = nonneg(&t.1, "indices")?
        .into_iter()
        .map(|c| u32::try_from(c).map_err(|_| PyValueError::new_err(format!("{name}: column {c}"))))
        .collect::<PyResult<Vec<u32>>>()?;
    SparseRows::new(v1, v1, indptr, indices, t.2.as_array().to_vec())
        .map_err(|e| PyValueError::new_err(format!("{name} table: {e}")))
}

/// The checkpoint section of a story memory, validated by the engine and written in its format:
/// returns (config.story dict, {array name: 1-d float64 array}). `params`: a dict of the five
/// coefficients (cache_content, cache_stop, trigger, signed, in_sentence); `stop` (V1 bools),
/// `classes` (V1 ids below `n_classes`); `trigger` and `signed` as CSR (indptr, indices, data) of
/// V1 x V1 tables. The caller adds the arrays and the section to a checkpoint and lists
/// "story/1" in config.requires.
#[pyfunction]
#[pyo3(signature = (params, stop, classes, n_classes, trigger, signed, status))]
#[allow(clippy::too_many_arguments)]
pub fn story_section<'py>(
    py: Python<'py>,
    params: &Bound<'py, PyDict>,
    stop: Vec<bool>,
    classes: Vec<u32>,
    n_classes: usize,
    trigger: (
        PyReadonlyArray1<'py, i64>,
        PyReadonlyArray1<'py, i64>,
        PyReadonlyArray1<'py, f64>,
    ),
    signed: (
        PyReadonlyArray1<'py, i64>,
        PyReadonlyArray1<'py, i64>,
        PyReadonlyArray1<'py, f64>,
    ),
    status: String,
) -> PyResult<(Py<PyAny>, Bound<'py, PyDict>)> {
    let get = |k: &str| -> PyResult<f64> {
        params
            .get_item(k)?
            .ok_or_else(|| PyValueError::new_err(format!("params lacks {k}")))?
            .extract()
    };
    if params.len() != 5 {
        return Err(PyValueError::new_err(
            "params holds exactly cache_content, cache_stop, trigger, signed, in_sentence",
        ));
    }
    let p = b::StoryParams {
        cache_content: get("cache_content")?,
        cache_stop: get("cache_stop")?,
        trigger: get("trigger")?,
        signed: get("signed")?,
        in_sentence: get("in_sentence")?,
    };
    let v1 = stop.len();
    let cl = b::Classes::new(classes, n_classes).map_err(PyValueError::new_err)?;
    let mem = b::StoryMemory::new(
        p,
        stop,
        cl,
        csr(v1, "trigger", trigger)?,
        csr(v1, "signed", signed)?,
        status,
    )
    .map_err(PyValueError::new_err)?;
    let (sec, arrays) = mem.to_checkpoint();
    let out = PyDict::new(py);
    for (k, a) in arrays {
        out.set_item(k, a.data.into_pyarray(py))?;
    }
    Ok((crate::to_py_json(py, &sec).map_err(err)?, out))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStorySession>()?;
    m.add_function(wrap_pyfunction!(story_section, m)?)?;
    Ok(())
}
