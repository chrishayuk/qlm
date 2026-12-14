//! Bindings for the embedding-native block (`qlm-block`) and checkpoints (`qlm-format`):
//! `BlockModel`, `checkpoint_manifest`.

use crate::args::{
    check_seq, err, parse_iv, parse_policies, parse_policy, slice2, sweep_columns, SweepRow,
};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use qlm_block as b;
use rayon::prelude::*;
use std::sync::Arc;

/// An FBLOCK model loaded from an immutable checkpoint (verified on load).
#[pyclass(name = "BlockModel", module = "qlm", skip_from_py_object)]
pub struct PyBlockModel {
    pub(crate) inner: Arc<b::Model>,
    manifest: serde_json::Value,
}

impl PyBlockModel {
    pub(crate) fn of(m: b::Model, manifest: serde_json::Value) -> Self {
        PyBlockModel {
            inner: Arc::new(m),
            manifest,
        }
    }

    /// This model with parts replaced, under its own id.
    fn derived(&self, m: b::Model) -> PyResult<Self> {
        Ok(PyBlockModel {
            inner: Arc::new(m.derived_from(&self.inner)),
            manifest: self.manifest.clone(),
        })
    }
}

#[pymethods]
impl PyBlockModel {
    /// The checkpoint's model. A checkpoint with composition sections is refused (this model
    /// does not run them; `qlm.load(path).session()` does) unless `base_only=True` asks for its
    /// base model alone.
    #[new]
    #[pyo3(signature = (path, sparse=false, base_only=false))]
    fn new(path: &str, sparse: bool, base_only: bool) -> PyResult<Self> {
        let ck = qlm_format::Checkpoint::open(path).map_err(err)?;
        let mut inner = if base_only {
            b::Model::from_checkpoint_base_only(&ck)
        } else {
            b::Model::from_checkpoint(&ck)
        }
        .map_err(|e| {
            let hint = if e.to_string().contains(b::model::COMPOSED_REFUSED) {
                "; in Python, qlm.load(path).session() runs the composition and \
                 qlm.BlockModel(path, base_only=True) the base model alone"
            } else {
                ""
            };
            PyValueError::new_err(format!("{e}{hint}"))
        })?;
        if sparse {
            inner = inner.with_sparse_embeddings();
        }
        Ok(PyBlockModel {
            inner: Arc::new(inner),
            manifest: ck.manifest,
        })
    }

    /// The checkpoint's id, or a changed model's own (`derivation`).
    #[getter]
    fn id(&self) -> String {
        self.inner.id.clone()
    }
    /// For a model with replaced parts, {"parent": the checkpoint's id, "change": {part: hash}},
    /// whose canonical JSON's sha256 is `id`; None for a model as its checkpoint gives it.
    #[getter]
    fn derivation(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        (self.inner.derivation.as_ref())
            .map(|d| crate::to_py_json(py, &d.to_json()))
            .transpose()
    }
    #[getter]
    fn arm(&self) -> String {
        self.inner.arm.name().to_string()
    }
    #[getter]
    fn d(&self) -> usize {
        self.inner.d()
    }
    #[getter]
    fn v(&self) -> usize {
        self.inner.v
    }
    #[getter]
    fn width(&self) -> usize {
        self.inner.width()
    }
    #[getter]
    fn manifest(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::to_py_json(py, &self.manifest)
    }

    /// The value table reads take their vectors from (the embedding unless replaced), rows x d.
    fn value_table<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let t = self.inner.value_table();
        let data: Vec<f64> = (0..t.rows()).flat_map(|k| t.row(k)).collect();
        Ok(
            numpy::ndarray::Array2::from_shape_vec((t.rows(), t.d()), data)
                .map_err(err)?
                .into_pyarray(py),
        )
    }

    /// The readout weights W, (D + 1) x V1 (the last row the bias).
    fn readout<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let r = &self.inner.readout;
        Ok(
            numpy::ndarray::Array2::from_shape_vec((r.din + 1, r.v1), r.w.clone())
                .map_err(err)?
                .into_pyarray(py),
        )
    }

    /// The same model with another value table (rows x d, the embedding's shape). Addressing
    /// still uses the embedding, so routes are unchanged.
    fn with_values(&self, vals: PyReadonlyArray2<'_, f64>) -> PyResult<Self> {
        let (r, d) = vals.as_array().dim();
        if (r, d) != (self.inner.embed.rows(), self.inner.d()) {
            return Err(PyValueError::new_err(
                "a value table has the embedding's shape",
            ));
        }
        let data = slice2(&vals, "values")?.to_vec();
        if data.iter().any(|x| !x.is_finite()) {
            return Err(PyValueError::new_err("values must be finite"));
        }
        let values = b::Embeddings::dense(d, data);
        self.derived((*self.inner).clone().with_values(values))
    }

    /// The same model with another attention configuration (the checkpoint form, as a dict:
    /// selection "all" | "positive" | "top_k" | "positive_top_k" with k; weighting "damped" |
    /// "unit_sum" | "softmax" (temp, a string or number) | "uniform"; self, start, window).
    fn with_attention(&self, py: Python<'_>, config: &Bound<'_, PyAny>) -> PyResult<Self> {
        let json = py
            .import("json")?
            .call_method1("dumps", (config,))?
            .extract::<String>()?;
        let mut v: serde_json::Value = serde_json::from_str(&json).map_err(err)?;
        if let Some(t) = v.get("temp").and_then(|t| t.as_f64()) {
            v["temp"] = serde_json::Value::String(format!("{t:?}"));
        }
        let cfg = b::AttentionConfig::from_json(&v).map_err(err)?;
        let mut inner = (*self.inner).clone();
        inner.attention = cfg;
        self.derived(inner)
    }

    /// The fitted relevance as (M (q1 x q1), bb (4,)): the original interface.
    fn relevance<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<f64>)> {
        let r = &self.inner.relevance;
        let q1 = self.inner.address.q1;
        Ok((
            numpy::ndarray::Array2::from_shape_vec((q1, q1), r.m.clone())
                .map_err(err)?
                .into_pyarray(py),
            r.bb.to_vec(),
        ))
    }

    /// The query-dependent band offsets qb (4 x q1, flat, row-major), or None.
    fn relevance_qb(&self) -> Option<Vec<f64>> {
        self.inner.relevance.qb.clone()
    }

    /// The same model with another relevance (M q1 x q1, bb of 4 band biases, optional qb of
    /// 4 x q1 query-dependent band offsets): s = q M k + bb[band] + q · qb[band].
    #[pyo3(signature = (m, bb, qb=None))]
    fn with_relevance(
        &self,
        m: PyReadonlyArray2<'_, f64>,
        bb: Vec<f64>,
        qb: Option<PyReadonlyArray2<'_, f64>>,
    ) -> PyResult<Self> {
        let q1 = self.inner.address.q1;
        if m.as_array().dim() != (q1, q1) || bb.len() != 4 {
            return Err(PyValueError::new_err(format!(
                "M must be {q1} x {q1} and bb 4 values"
            )));
        }
        let mv = slice2(&m, "M")?.to_vec();
        let qv = match &qb {
            Some(a) => {
                if a.as_array().dim() != (4, q1) {
                    return Err(PyValueError::new_err(format!("qb must be 4 x {q1}")));
                }
                Some(slice2(a, "qb")?.to_vec())
            }
            None => None,
        };
        if mv
            .iter()
            .chain(&bb)
            .chain(qv.iter().flatten())
            .any(|x| !x.is_finite())
        {
            return Err(PyValueError::new_err("relevance must be finite"));
        }
        let mut inner = (*self.inner).clone();
        inner.relevance = b::Relevance {
            m: mv,
            bb: [bb[0], bb[1], bb[2], bb[3]],
            qb: qv,
        };
        self.derived(inner)
    }

    /// The attention configuration (the checkpoint form).
    fn attention_config(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::to_py_json(py, &self.inner.attention.to_json())
    }

    /// Per position: every candidate's (node, score), the route, read mass, entropy (bits) and
    /// effective reads, under the fitted policy (START's node is -1).
    fn attention<'py>(&self, py: Python<'py>, seq: Vec<usize>) -> PyResult<Bound<'py, PyList>> {
        check_seq(&self.inner, &seq)?;
        let node = |n: usize| if n == b::START_NODE { -1 } else { n as i64 };
        let out = PyList::empty(py);
        for t in 0..seq.len() {
            let d = self.inner.attention_at(&seq, t);
            let o = PyDict::new(py);
            o.set_item(
                "candidates",
                d.candidates
                    .iter()
                    .map(|&(n, s)| (node(n), s))
                    .collect::<Vec<_>>(),
            )?;
            o.set_item(
                "route",
                d.route
                    .iter()
                    .map(|s| (node(s.node), s.weight))
                    .collect::<Vec<_>>(),
            )?;
            o.set_item("mass", d.mass)?;
            o.set_item("entropy_bits", d.entropy_bits)?;
            o.set_item("effective_reads", d.effective_reads)?;
            out.append(o)?;
        }
        Ok(out)
    }

    /// Diagnostics shorthand onto the attention configuration (kept for the existing experiment
    /// scripts): `top` (-1: every candidate), `window` (-1: the whole prefix), `weighting`
    /// "damped" | "unit" | "softmax" (with `temp`) | "uniform", `read_self`, `read_start`.
    /// Damped and unit-sum select the positive top k; softmax and uniform the top k of any sign.
    #[pyo3(signature = (top=None, window=None, weighting=None, temp=1.0, read_self=None, read_start=None))]
    #[allow(clippy::too_many_arguments)]
    fn with_reads(
        &self,
        top: Option<i64>,
        window: Option<i64>,
        weighting: Option<&str>,
        temp: f64,
        read_self: Option<bool>,
        read_start: Option<bool>,
    ) -> PyResult<Self> {
        let mut a = self.inner.attention;
        let mut k = match a.selection {
            b::Selection::All | b::Selection::Positive => usize::MAX,
            b::Selection::TopK(k) | b::Selection::PositiveTopK(k) => k,
        };
        if let Some(t) = top {
            k = match t {
                t if t < 0 => usize::MAX,
                0 => return Err(PyValueError::new_err("top >= 1 or -1")),
                t => t as usize,
            };
        }
        if let Some(w) = weighting {
            a.weighting = match w {
                "damped" => b::Weighting::Damped,
                "unit" => b::Weighting::UnitSum,
                "softmax" => b::Weighting::Softmax { temp },
                "uniform" => b::Weighting::Uniform,
                _ => {
                    return Err(PyValueError::new_err(
                        "weighting is damped, unit, softmax or uniform",
                    ))
                }
            };
        }
        let positive = matches!(a.weighting, b::Weighting::Damped | b::Weighting::UnitSum);
        a.selection = match (positive, k == usize::MAX) {
            (true, true) => b::Selection::Positive,
            (true, false) => b::Selection::PositiveTopK(k),
            (false, true) => b::Selection::All,
            (false, false) => b::Selection::TopK(k),
        };
        if let Some(w) = window {
            a.candidates.window = match w {
                w if w < 0 => None,
                0 => return Err(PyValueError::new_err("window >= 1 or -1")),
                w => Some(w as usize),
            };
        }
        if let Some(x) = read_self {
            a.candidates.self_node = x;
        }
        if let Some(x) = read_start {
            a.candidates.start = x;
        }
        a.validate().map_err(err)?;
        let mut inner = (*self.inner).clone();
        inner.attention = a;
        self.derived(inner)
    }

    /// The read budget and window as (top, window), -1 for unlimited.
    fn reads(&self) -> (i64, i64) {
        let a = &self.inner.attention;
        let t = match a.selection {
            b::Selection::All | b::Selection::Positive => -1,
            b::Selection::TopK(k) | b::Selection::PositiveTopK(k) => k as i64,
        };
        (t, a.candidates.window.map(|w| w as i64).unwrap_or(-1))
    }

    /// The read mechanism beyond one head: {"context", "heads": [{"values", "context"}],
    /// "first_pass_width"} (see qlm_block::heads).
    fn heads<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::heads::heads(py, &self.inner)
    }

    /// The same model with the primary contextual value map (first-pass width x d) replaced,
    /// or removed (None).
    #[pyo3(signature = (u=None))]
    fn with_context(&self, u: Option<PyReadonlyArray2<'_, f64>>) -> PyResult<Self> {
        self.derived(crate::heads::with_context(&self.inner, u)?)
    }

    /// The same model with further head i's value table and/or context map replaced.
    #[pyo3(signature = (i, values=None, context=None))]
    fn with_head(
        &self,
        i: usize,
        values: Option<PyReadonlyArray2<'_, f64>>,
        context: Option<PyReadonlyArray2<'_, f64>>,
    ) -> PyResult<Self> {
        self.derived(crate::heads::with_head(&self.inner, i, values, context)?)
    }

    /// Gradients of every read parameter (value tables, context maps) from read credit g
    /// (positions x d, sentences concatenated), under the threshold policy.
    fn read_grads<'py>(
        &self,
        py: Python<'py>,
        seqs: Vec<Vec<usize>>,
        g: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        crate::heads::read_grads(py, &self.inner, seqs, g)
    }

    /// Compile a read plan for sentences (threshold policy): routes, head routes and first-pass
    /// states computed once, for fits of value tables, context maps and the readout.
    fn read_plan(
        &self,
        py: Python<'_>,
        seqs: Vec<Vec<usize>>,
    ) -> PyResult<crate::heads::PyReadPlan> {
        crate::heads::read_plan(py, &self.inner, seqs)
    }

    /// The same model with an interaction block applied to every finished state before the
    /// readout (qlm.Interaction over the model's state width), or without one (None).
    #[pyo3(signature = (block=None))]
    fn with_interaction(
        &self,
        block: Option<PyRef<'_, crate::interact::PyInteraction>>,
    ) -> PyResult<Self> {
        self.derived(crate::interact::with_interaction(&self.inner, block)?)
    }

    /// The same model with a story read (qlm.StoryRead): in story execution every position also
    /// reads the story's recent sentences into the read columns; None removes it.
    #[pyo3(signature = (read=None))]
    fn with_story_read(
        &self,
        read: Option<PyRef<'_, crate::story_read::PyStoryRead>>,
    ) -> PyResult<Self> {
        self.derived(crate::story_read::with_story_read(&self.inner, read)?)
    }

    /// The same model with readout terms over named rows (qlm_block::readout::rows), added to the logits in
    /// story execution, or without them (None): {"before": token, "tables": {name: rows x width float64},
    /// "terms": [{"parts": [(table, offset), ...], "w": width x V1 float64}]}. A part reads the table's row for
    /// the story's token `offset` back (1: the last); before the story's first token, the row for `before`.
    /// A term with `"target_filter": "unseen_in_story"` adds its logits only at outcomes not yet in the story (any
    /// origin, the opening and END included; engine requirement 34).
    #[pyo3(signature = (rows=None))]
    fn with_readout_rows(&self, rows: Option<&Bound<'_, pyo3::types::PyDict>>) -> PyResult<Self> {
        let rows = rows
            .map(|d| crate::readout::readout_rows(d, self.inner.v1()))
            .transpose()?;
        let m = (*self.inner)
            .clone()
            .with_readout_rows(rows)
            .map_err(PyValueError::new_err)?;
        self.derived(m)
    }

    /// Every position's first-pass state (positions x first-pass width; threshold policy): the
    /// story read's queries.
    fn first_pass_states<'py>(
        &self,
        py: Python<'py>,
        seqs: Vec<Vec<usize>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        crate::story_read::first_pass_states(py, &self.inner, seqs)
    }

    /// The same model with another readout W ((D + 1) x V1, the current shape).
    fn with_readout(&self, w: PyReadonlyArray2<'_, f64>) -> PyResult<Self> {
        let r = &self.inner.readout;
        if w.as_array().dim() != (r.din + 1, r.v1) {
            return Err(PyValueError::new_err(
                "the readout keeps its shape, (D + 1) x V1",
            ));
        }
        let data = slice2(&w, "W")?.to_vec();
        if data.iter().any(|x| !x.is_finite()) {
            return Err(PyValueError::new_err("W must be finite"));
        }
        let mut inner = (*self.inner).clone();
        inner.readout.w = data;
        self.derived(inner)
    }

    /// States (N x D, the readout's input) and targets for sentences under a policy (default the
    /// threshold rule; one policy, or a list with one per sentence), in sentence and position order.
    #[pyo3(signature = (seqs, policy=None))]
    fn states<'py>(
        &self,
        py: Python<'py>,
        seqs: Vec<Vec<usize>>,
        policy: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<usize>)> {
        for s in &seqs {
            check_seq(&self.inner, s)?;
        }
        let pols = parse_policies(policy, self.inner.address.q1, seqs.len())?;
        let m = &self.inner;
        let dd = m.width();
        let xs: Vec<Vec<f64>> = py.detach(|| {
            seqs.par_iter()
                .zip(&pols)
                .map(|(s, p)| m.execute(s, p, b::Mode::Inspect).provenance.unwrap().x)
                .collect()
        });
        let n: usize = seqs.iter().map(Vec::len).sum();
        let data: Vec<f64> = xs.into_iter().flatten().collect();
        assert_eq!(data.len(), n * dd);
        let y = seqs.into_iter().flatten().collect();
        Ok((
            numpy::ndarray::Array2::from_shape_vec((n, dd), data)
                .map_err(err)?
                .into_pyarray(py),
            y,
        ))
    }

    /// The role blocks, in state order (dicts: kind, dim, states, p, mu, scl, and table or the
    /// HMM's pi, a, e as the kind has them). Empty for a model without role blocks.
    fn roles<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        crate::state::roles(py, &self.inner)
    }

    /// Per role block, its inputs u (K role probabilities, before projection) at every position
    /// of `seq` (len(seq) x K): the occurrence posterior, the static table row, or the attended
    /// table read through the position's route under `policy`.
    #[pyo3(signature = (seq, policy=None))]
    fn role_inputs<'py>(
        &self,
        py: Python<'py>,
        seq: Vec<usize>,
        policy: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyList>> {
        check_seq(&self.inner, &seq)?;
        let pol = parse_policy(policy, self.inner.address.q1)?;
        crate::state::role_inputs(py, &self.inner, &seq, &pol)
    }

    /// The role columns g = (u P - mu) * scl of every block, at every position of `seq`
    /// (len(seq) x the role width): the states' last columns.
    #[pyo3(signature = (seq, policy=None))]
    fn role_features<'py>(
        &self,
        py: Python<'py>,
        seq: Vec<usize>,
        policy: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        check_seq(&self.inner, &seq)?;
        let pol = parse_policy(policy, self.inner.address.q1)?;
        crate::state::role_features(py, &self.inner, &seq, &pol)
    }

    /// An incremental session over one sentence (`qlm.Session`), under the threshold rule or a
    /// matched policy (explicit routes cover a whole sentence and cannot be used).
    /// `read_path`: `"array"` addresses the attention over the token array (the parity
    /// reference); `"graph"` writes every token as a Token node of a working graph holding at most
    /// `max_tokens` tokens (required) and addresses the attention over those nodes. Both give the
    /// same routes and logits.
    #[pyo3(signature = (policy=None, read_path="array", max_tokens=None))]
    fn session(
        &self,
        policy: Option<&Bound<'_, PyAny>>,
        read_path: &str,
        max_tokens: Option<usize>,
    ) -> PyResult<crate::state::PySession> {
        let pol = parse_policy(policy, self.inner.address.q1)?;
        let path = crate::args::parse_read_path(read_path, max_tokens)?;
        crate::state::PySession::new(self.inner.clone(), pol, path)
    }

    /// The story memory (dict: params, status, classes, table sizes), or None for a
    /// sentence-level model.
    fn story<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        crate::story::info(py, &self.inner)
    }

    /// The same model with other story-memory coefficients (keyword arguments among
    /// cache_content, cache_stop, trigger, signed, in_sentence, and opening: the sentence-opening
    /// operator's weight, where 0 removes the operator; the others are kept), for calibration. The tables and the sentence model are
    /// unchanged; the model has its own `id`.
    #[pyo3(signature = (**kw))]
    fn with_story_params(&self, kw: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let Some(story) = self.inner.story.as_ref() else {
            return Err(PyValueError::new_err("this checkpoint has no story memory"));
        };
        let mut p = story.params;
        let mut opening = story.opening.clone();
        if let Some(kw) = kw {
            for (k, v) in kw.iter() {
                let k: String = k.extract()?;
                let v: f64 = v.extract()?;
                match k.as_str() {
                    "cache_content" => p.cache_content = v,
                    "cache_stop" => p.cache_stop = v,
                    "trigger" => p.trigger = v,
                    "signed" => p.signed = v,
                    "in_sentence" => p.in_sentence = v,
                    "opening" if v == 0.0 => opening = None,
                    "opening" => match opening.as_mut() {
                        Some(o) => o.weight = v,
                        None => {
                            return Err(PyValueError::new_err(
                                "this checkpoint has no sentence-opening operator to weight",
                            ))
                        }
                    },
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "unknown story coefficient {k:?}"
                        )))
                    }
                }
            }
        }
        let mut inner = (*self.inner).clone();
        let story = (story.with_params(p))
            .and_then(|s| s.with_opening(opening))
            .map_err(PyValueError::new_err)?;
        inner.story = Some(story);
        self.derived(inner)
    }

    /// A story run one token at a time (`qlm.StorySession`), at most `max_tokens` tokens (END
    /// included), under the threshold rule or a matched policy. Without story memory each
    /// sentence has the block's own distribution. `read_path`: `"graph"` (the default) addresses
    /// the attention over Token nodes of the story's working graph (bounded by `max_tokens`);
    /// `"array"` over the token array (the parity reference). Both give the same predictions.
    /// `admission` (default none: every reader sees every sentence) says which completed sentences
    /// the story read and the story memory see, by origin, as if the others were not in the story:
    /// `{"story_read": {"observed": "all", "statistical": 1}, "memory": {"observed": "all"}}` lets the
    /// read see the given text and the last generated sentence, the memory only the given text. A
    /// mode not named is not admitted; a reader not named admits everything. Every push then names
    /// its `origin`.
    #[pyo3(signature = (max_tokens, policy=None, read_path="graph", admission=None))]
    fn story_session(
        &self,
        max_tokens: usize,
        policy: Option<&Bound<'_, PyAny>>,
        read_path: &str,
        admission: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<crate::story::PyStorySession> {
        let pol = parse_policy(policy, self.inner.address.q1)?;
        let path = match read_path {
            "graph" => b::ReadPath::Graph { max_tokens },
            other => crate::args::parse_read_path(other, None)?,
        };
        let admission = crate::story::admission(admission)?;
        crate::story::PyStorySession::new(self.inner.clone(), pol, max_tokens, path, admission)
    }

    /// Every position's state and its separate reads, streamed: an iterator of dicts of arrays.
    /// `stories`: any iterable of flat token-id lists (END closes each sentence), taken lazily.
    /// Each batch holds whole stories, in order, in at most `max_rows` rows; a longer story is an
    /// error. An error ends the stream, after the good stories before it have been returned.
    /// `threads` run the stories of a batch; the result does not depend on it.
    ///
    /// A row is the position before one token. `x` (n x D) is the readout input, equal to
    /// `StorySession.readout_input()`; `base` (n x D) the state with empty read columns;
    /// `reads[name]` (n x d) what each read adds to columns d .. 2d; `interaction` (n x D; only with
    /// a block) what the block adds last. base + reads + interaction = x up to rounding. Names:
    /// `primary`, `primary.context`, `head0`, `head0.context`, ..., `story`, those the model has.
    /// Also `token` (the one predicted), `current` (the one before it; START = V + 1), `story`,
    /// `sentence` (in the story), `position` (in the sentence: it restarts at 0). Computed in float64, stored as `dtype`. Story memory acts on the
    /// distribution, not on these states.
    #[pyo3(signature = (stories, max_rows, threads, dtype="float32", policy=None))]
    fn story_features(
        &self,
        stories: &Bound<'_, PyAny>,
        max_rows: usize,
        threads: usize,
        dtype: &str,
        policy: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<crate::features::PyStoryFeatures> {
        let pol = parse_policy(policy, self.inner.address.q1)?;
        let m = self.inner.clone();
        crate::features::PyStoryFeatures::new(m, stories, max_rows, threads, dtype, pol)
    }

    /// Per story (a list of sentences, each token ids ending in END), every token's
    /// log-probability (nats) with story memory, by the full path; stories in parallel.
    #[pyo3(signature = (stories, max_tokens, policy=None))]
    fn score_stories<'py>(
        &self,
        py: Python<'py>,
        stories: Vec<Vec<Vec<usize>>>,
        max_tokens: usize,
        policy: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Vec<Bound<'py, PyArray1<f64>>>> {
        let pol = parse_policy(policy, self.inner.address.q1)?;
        if matches!(pol, b::Policy::Explicit(_)) {
            return Err(PyValueError::new_err(
                "explicit routes cover one sentence; stories need a threshold or matched policy",
            ));
        }
        crate::story::score(py, &self.inner, &stories, &pol, max_tokens)
    }

    /// Run one sentence (token ids, END last): routes, reads, memory activations, states,
    /// logits and the target log-probabilities.
    #[pyo3(signature = (seq, policy=None))]
    fn run<'py>(
        &self,
        py: Python<'py>,
        seq: Vec<usize>,
        policy: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        check_seq(&self.inner, &seq)?;
        let pol = parse_policy(policy, self.inner.address.q1)?;
        let tr = py.detach(|| self.inner.run(&seq, &pol));
        let l = seq.len();
        let o = PyDict::new(py);
        let routes = PyList::empty(py);
        for r in &tr.routes {
            // a START slot (not a node of the sentence) is reported as node -1
            routes.append(
                r.iter()
                    .map(|s| {
                        (
                            if s.node == b::START_NODE {
                                -1
                            } else {
                                s.node as i64
                            },
                            s.weight,
                        )
                    })
                    .collect::<Vec<_>>(),
            )?;
        }
        o.set_item("routes", routes)?;
        o.set_item(
            "states",
            numpy::ndarray::Array2::from_shape_vec((l, self.inner.width()), tr.x.clone())
                .map_err(err)?
                .into_pyarray(py),
        )?;
        o.set_item(
            "logits",
            numpy::ndarray::Array2::from_shape_vec((l, self.inner.v1()), tr.z.clone())
                .map_err(err)?
                .into_pyarray(py),
        )?;
        o.set_item("logp", tr.logp.clone().into_pyarray(py))?;
        if self.inner.memory.is_some() {
            let keys: Vec<Vec<usize>> = tr
                .act
                .iter()
                .map(|a| a.as_ref().unwrap().keys.clone())
                .collect();
            let ws: Vec<Vec<f64>> = tr
                .act
                .iter()
                .map(|a| a.as_ref().unwrap().weights.clone())
                .collect();
            o.set_item("memory_keys", keys)?;
            o.set_item("memory_weights", ws)?;
        }
        Ok(o)
    }

    /// Summed statistics over sentences (parallel, deterministic): nats, n, bits, covered, reads, mass.
    /// `policy` is one policy, or a list with one per sentence.
    #[pyo3(signature = (seqs, policy=None))]
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        seqs: Vec<Vec<usize>>,
        policy: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        for s in &seqs {
            check_seq(&self.inner, s)?;
        }
        let pols = parse_policies(policy, self.inner.address.q1, seqs.len())?;
        let m = &self.inner;
        let e = py.detach(|| {
            let per: Vec<b::Eval> = seqs
                .par_iter()
                .zip(&pols)
                .map(|(s, p)| b::Eval::of(&m.run(s, p)))
                .collect();
            let mut e = b::Eval::default();
            per.iter().for_each(|x| e.add(x));
            e
        });
        let o = PyDict::new(py);
        o.set_item("nats", e.nats)?;
        o.set_item("n", e.n)?;
        o.set_item("bits", e.bits())?;
        o.set_item("covered", e.covered)?;
        o.set_item("reads", e.reads)?;
        o.set_item("mass", e.mass)?;
        Ok(o)
    }

    /// For every sentence, position and read slot: the target log-probability with each
    /// alternative occupant in that slot (every earlier node not in another slot, the
    /// occupant included). Flat arrays: sent, pos, slot, weight, occupant, node, logp, base
    /// (base = the recorded log-probability). Parallel over sentences; in sentence order.
    /// `policy` is one policy, or a list with one per sentence.
    #[pyo3(signature = (seqs, policy=None))]
    fn slot_sweep<'py>(
        &self,
        py: Python<'py>,
        seqs: Vec<Vec<usize>>,
        policy: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        for s in &seqs {
            check_seq(&self.inner, s)?;
        }
        let pols = parse_policies(policy, self.inner.address.q1, seqs.len())?;
        let m = &self.inner;
        type Row = SweepRow;
        let rows: Vec<Vec<Row>> = py.detach(|| {
            seqs.par_iter()
                .enumerate()
                .map(|(si, s)| {
                    let tr = m.run(s, &pols[si]);
                    let mut out = Vec::new();
                    for t in 0..s.len() {
                        for (k, sl) in tr.routes[t].iter().enumerate() {
                            let (nodes, lps) = m.slot_alternatives(&tr, t, k);
                            for (j, lp) in nodes.into_iter().zip(lps) {
                                out.push((si, t, k, sl.weight, sl.node, j, lp, tr.logp[t]));
                            }
                        }
                    }
                    out
                })
                .collect()
        });
        let flat: Vec<Row> = rows.into_iter().flatten().collect();
        sweep_columns(py, &flat)
    }

    // Python keeps the name `replay`; in Rust this is `Model::intervene`.
    /// Run a sentence, apply interventions, recompute only what they invalidate. Returns
    /// base and new target log-probabilities, the gain (nats), the positions recomputed and
    /// recomputations by stage.
    #[pyo3(signature = (seq, interventions, policy=None))]
    fn replay<'py>(
        &self,
        py: Python<'py>,
        seq: Vec<usize>,
        interventions: &Bound<'py, PyList>,
        policy: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        check_seq(&self.inner, &seq)?;
        let pol = parse_policy(policy, self.inner.address.q1)?;
        let ivs: Vec<b::Intervention> = interventions
            .iter()
            .map(|o| parse_iv(&o))
            .collect::<PyResult<_>>()?;
        let tr = self.inner.run(&seq, &pol);
        for iv in &ivs {
            match iv {
                b::Intervention::ReplaceSlot { pos, slot, node } => {
                    if *pos >= seq.len()
                        || *slot >= tr.routes[*pos].len()
                        || *node + 1 >= (*pos).max(1)
                    {
                        return Err(PyValueError::new_err(format!("no slot {slot} at position {pos}, or node {node} is not an earlier node")));
                    }
                }
                b::Intervention::SetSlotWeight { pos, slot, .. }
                    if *pos >= seq.len() || *slot >= tr.routes[*pos].len() =>
                {
                    return Err(PyValueError::new_err(format!(
                        "no slot {slot} at position {pos}"
                    )));
                }
                _ => {}
            }
        }
        let rp = py.detach(|| self.inner.intervene(&tr, &ivs));
        let o = PyDict::new(py);
        o.set_item("base", tr.logp.clone().into_pyarray(py))?;
        o.set_item("logp", rp.logp.clone().into_pyarray(py))?;
        o.set_item("gain", rp.gain(&tr))?;
        o.set_item("positions", rp.positions.clone())?;
        let rc = PyDict::new(py);
        for (name, s) in [
            ("read", b::Stage::Read),
            ("transform", b::Stage::Transform),
            ("decode", b::Stage::Decode),
        ] {
            rc.set_item(name, rp.recomputed[s as usize])?;
        }
        o.set_item("recomputed", rc)?;
        Ok(o)
    }
}

/// Open and verify a checkpoint; returns its manifest (raises if anything fails verification).
#[pyfunction]
pub fn checkpoint_manifest(py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
    let ck = qlm_format::Checkpoint::open(path).map_err(err)?;
    crate::to_py_json(py, &ck.manifest)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBlockModel>()?;
    m.add_function(wrap_pyfunction!(checkpoint_manifest, m)?)?;
    Ok(())
}
