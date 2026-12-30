//! Bindings for the embedding-native block (`qlm-block`): `BlockModel`.

use crate::args::{check_seq, err, parse_iv, parse_policies, parse_policy};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use qlm_block as b;
use rayon::prelude::*;
use std::sync::Arc;

/// A base model: the one a saved model holds (`SavedModel.base`).
#[pyclass(name = "BlockModel", module = "qlm", skip_from_py_object)]
pub struct PyBlockModel {
    pub(crate) inner: Arc<b::Model>,
}

#[pymethods]
impl PyBlockModel {
    /// The saved revision's name.
    #[getter]
    fn id(&self) -> String {
        self.inner.id.clone()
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
        let pols = parse_policies(policy, self.inner.address.q1, &seqs)?;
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

    /// An incremental session over one sentence (`qlm.block.Session`), under the threshold rule or a
    /// matched policy (explicit routes cover a whole sentence and cannot be used).
    /// The caller supplies `max_tokens` for the sentence's Token nodes.
    #[pyo3(signature = (max_tokens, policy=None))]
    fn session(
        &self,
        max_tokens: usize,
        policy: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<crate::state::PySession> {
        let pol = parse_policy(policy, self.inner.address.q1)?;
        crate::state::PySession::new(self.inner.clone(), pol, max_tokens)
    }

    /// A story run one token at a time (`qlm.block.StorySession`), at most `max_tokens` tokens (END
    /// included), under the threshold rule or a matched policy. Each sentence has the block's own
    /// distribution. Reads address the Token nodes of the story's working graph under the caller's
    /// `max_tokens`.
    #[pyo3(signature = (max_tokens, policy=None))]
    fn story_session(
        &self,
        max_tokens: usize,
        policy: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<crate::story::PyStorySession> {
        let pol = parse_policy(policy, self.inner.address.q1)?;
        crate::story::PyStorySession::new(self.inner.clone(), pol, max_tokens)
    }

    /// Every position's state and its separate reads, streamed: an iterator of dicts of arrays.
    /// `stories`: any iterable of flat token-id lists (END closes each sentence), taken lazily.
    /// Each batch holds whole stories, in order, in at most `max_rows` rows; a longer story is an
    /// error. An error ends the stream, after the good stories before it have been returned.
    /// `threads` run the stories of a batch; the result does not depend on it.
    ///
    /// A row is the position before one token. `x` (n x D) is the readout input, equal to
    /// `StorySession.readout_input()`; `base` (n x D) the state with empty read columns;
    /// `reads[name]` (n x d) what each read adds to columns d .. 2d. base + reads = x up to rounding. Names:
    /// `primary`, `primary.context`, `head0`, `head0.context`, ..., `story`, those the model has.
    /// Also `token` (the one predicted), `current` (the one before it; START = V + 1), `story`,
    /// `sentence` (in the story), `position` (in the sentence: it restarts at 0). Computed in float64, stored as `dtype`.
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
        let tr = py.detach(|| self.inner.try_run(&seq, &pol)).map_err(err)?;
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
        let pols = parse_policies(policy, self.inner.address.q1, &seqs)?;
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
        pol.validate_positions(seq.len()).map_err(err)?;
        let ivs: Vec<b::Intervention> = interventions
            .iter()
            .map(|o| parse_iv(&o))
            .collect::<PyResult<_>>()?;
        for iv in &ivs {
            iv.validate_route(seq.len()).map_err(err)?;
        }
        let tr = self.inner.try_run(&seq, &pol).map_err(err)?;
        tr.validate_route_edits(&ivs).map_err(err)?;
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

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBlockModel>()?;
    Ok(())
}
