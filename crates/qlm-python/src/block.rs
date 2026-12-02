//! Bindings for the embedding-native block (`qlm-block`), checkpoints (`qlm-format`) and the
//! linear-softmax objective (`qlm_block::readout::linear`).

use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use qlm_block as b;
use qlm_block::readout::linear;
use rayon::prelude::*;

fn slice2<'a>(a: &'a PyReadonlyArray2<'_, f64>, what: &str) -> PyResult<&'a [f64]> {
    a.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{what} must be C-contiguous float64")))
}

fn err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// None or "threshold"; ("matched", M, bb); or ("explicit", [[(node, weight), ...] per position]).
fn parse_policy(p: Option<&Bound<'_, PyAny>>, q1: usize) -> PyResult<b::Policy> {
    let Some(p) = p else {
        return Ok(b::Policy::Threshold);
    };
    if p.is_none() {
        return Ok(b::Policy::Threshold);
    }
    if let Ok(s) = p.extract::<String>() {
        return match s.as_str() {
            "threshold" => Ok(b::Policy::Threshold),
            x => Err(PyValueError::new_err(format!("unknown policy {x:?}"))),
        };
    }
    let t = p.cast::<PyTuple>().map_err(|_| {
        PyValueError::new_err(
            "policy: None, 'threshold', ('matched', M, bb) or ('explicit', routes)",
        )
    })?;
    let kind: String = t.get_item(0)?.extract()?;
    match kind.as_str() {
        "matched" => {
            let m: PyReadonlyArray2<'_, f64> = t.get_item(1)?.extract()?;
            let bb: PyReadonlyArray1<'_, f64> = t.get_item(2)?.extract()?;
            let ms = slice2(&m, "M")?.to_vec();
            let bv = bb.as_slice().map_err(err)?;
            if ms.len() != q1 * q1 || bv.len() != 4 {
                return Err(PyValueError::new_err(format!(
                    "M must be {q1}x{q1} and bb 4 long"
                )));
            }
            Ok(b::Policy::Matched(b::Relevance {
                m: ms,
                bb: [bv[0], bv[1], bv[2], bv[3]],
                qb: None,
            }))
        }
        "explicit" => {
            let r: Vec<Vec<(usize, f64)>> = t.get_item(1)?.extract()?;
            Ok(b::Policy::Explicit(
                r.into_iter()
                    .map(|x| {
                        x.into_iter()
                            .map(|(node, weight)| b::Slot { node, weight })
                            .collect()
                    })
                    .collect(),
            ))
        }
        x => Err(PyValueError::new_err(format!("unknown policy {x:?}"))),
    }
}

/// One policy for every sequence, or a list with one per sequence.
fn parse_policies(p: Option<&Bound<'_, PyAny>>, q1: usize, n: usize) -> PyResult<Vec<b::Policy>> {
    if let Some(l) = p.and_then(|p| p.cast::<PyList>().ok()) {
        if l.len() != n {
            return Err(PyValueError::new_err(format!(
                "{} policies for {n} sequences",
                l.len()
            )));
        }
        return l.iter().map(|x| parse_policy(Some(&x), q1)).collect();
    }
    let one = parse_policy(p, q1)?;
    Ok(vec![one; n])
}

fn parse_iv(o: &Bound<'_, PyAny>) -> PyResult<b::Intervention> {
    let t = o
        .cast::<PyTuple>()
        .map_err(|_| PyValueError::new_err("an intervention is a tuple"))?;
    let kind: String = t.get_item(0)?.extract()?;
    Ok(match kind.as_str() {
        "slot" => b::Intervention::ReplaceSlot { pos: t.get_item(1)?.extract()?, slot: t.get_item(2)?.extract()?, node: t.get_item(3)?.extract()? },
        "weight" => b::Intervention::SetSlotWeight { pos: t.get_item(1)?.extract()?, slot: t.get_item(2)?.extract()?, weight: t.get_item(3)?.extract()? },
        "route" => {
            let r: Vec<(usize, f64)> = t.get_item(2)?.extract()?;
            b::Intervention::SetRoute { pos: t.get_item(1)?.extract()?, route: r.into_iter().map(|(node, weight)| b::Slot { node, weight }).collect() }
        }
        "memory_value" => b::Intervention::MemoryValue { key: t.get_item(1)?.extract()?, value: t.get_item(2)?.extract()? },
        "memory_key" => b::Intervention::MemoryKey { key: t.get_item(1)?.extract()?, value: t.get_item(2)?.extract()? },
        "decoder_column" => b::Intervention::DecoderColumn { class: t.get_item(1)?.extract()?, column: t.get_item(2)?.extract()? },
        x => return Err(PyValueError::new_err(format!("unknown intervention {x:?} (slot, weight, route, memory_value, memory_key, decoder_column)"))),
    })
}

fn check_seq(m: &b::Model, seq: &[usize]) -> PyResult<()> {
    if let Some(&t) = seq.iter().find(|&&t| t > m.v) {
        return Err(PyValueError::new_err(format!(
            "token {t} out of range (words 0..{}, END {})",
            m.v, m.v
        )));
    }
    Ok(())
}

/// An FBLOCK model loaded from an immutable checkpoint (verified on load).
#[pyclass(name = "BlockModel", module = "qlm", skip_from_py_object)]
pub struct PyBlockModel {
    inner: b::Model,
    manifest: serde_json::Value,
}

#[pymethods]
impl PyBlockModel {
    #[new]
    #[pyo3(signature = (path, sparse=false))]
    fn new(path: &str, sparse: bool) -> PyResult<Self> {
        let ck = qlm_format::Checkpoint::open(path).map_err(err)?;
        let mut inner = b::Model::from_checkpoint(&ck).map_err(err)?;
        if sparse {
            inner = inner.with_sparse_embeddings();
        }
        Ok(PyBlockModel {
            inner,
            manifest: ck.manifest,
        })
    }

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
        Ok(PyBlockModel {
            inner: self
                .inner
                .clone()
                .with_values(b::Embeddings::dense(d, data)),
            manifest: self.manifest.clone(),
        })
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
        let mut inner = self.inner.clone();
        inner.attention = cfg;
        Ok(PyBlockModel {
            inner,
            manifest: self.manifest.clone(),
        })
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
        let mut inner = self.inner.clone();
        inner.relevance = b::Relevance {
            m: mv,
            bb: [bb[0], bb[1], bb[2], bb[3]],
            qb: qv,
        };
        Ok(PyBlockModel {
            inner,
            manifest: self.manifest.clone(),
        })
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
        let mut inner = self.inner.clone();
        inner.attention = a;
        Ok(PyBlockModel {
            inner,
            manifest: self.manifest.clone(),
        })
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
        let mut inner = self.inner.clone();
        inner.readout.w = data;
        Ok(PyBlockModel {
            inner,
            manifest: self.manifest.clone(),
        })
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
        type Row = (usize, usize, usize, f64, usize, usize, f64, f64);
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
        let o = PyDict::new(py);
        o.set_item(
            "sent",
            flat.iter()
                .map(|r| r.0 as i64)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        o.set_item(
            "pos",
            flat.iter()
                .map(|r| r.1 as i64)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        o.set_item(
            "slot",
            flat.iter()
                .map(|r| r.2 as i64)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        o.set_item(
            "weight",
            flat.iter()
                .map(|r| r.3)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        o.set_item(
            "occupant",
            flat.iter()
                .map(|r| r.4 as i64)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        o.set_item(
            "node",
            flat.iter()
                .map(|r| r.5 as i64)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        o.set_item(
            "logp",
            flat.iter()
                .map(|r| r.6)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        o.set_item(
            "base",
            flat.iter()
                .map(|r| r.7)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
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

/// The soft-tied readout objective over grouped classes (see
/// qlm_block::readout::linear::grouped_tied_nll_grad): theta (D + 1) x G in (optionally
/// sqrt(mult)-rescaled) coordinates, mult G multiplicities, lam_rows D per-row penalties, lam_b
/// the bias penalty, prior D x G (or None for none), beta the prior's scale. y targets in 0..G.
/// Returns (objective, gradient with respect to theta, derivative with respect to beta).
#[pyfunction]
#[pyo3(signature = (x, y, theta, mult, lam_rows, lam_b, prior, beta, rescale))]
#[allow(clippy::too_many_arguments)]
pub fn linear_grouped_tied_nll_grad<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, i64>,
    theta: PyReadonlyArray2<'py, f64>,
    mult: PyReadonlyArray1<'py, f64>,
    lam_rows: PyReadonlyArray1<'py, f64>,
    lam_b: f64,
    prior: Option<PyReadonlyArray2<'py, f64>>,
    beta: f64,
    rescale: bool,
) -> PyResult<(f64, Bound<'py, PyArray2<f64>>, f64)> {
    let (n, dd) = x.as_array().dim();
    let (wr, v) = theta.as_array().dim();
    if wr != dd + 1
        || y.as_array().len() != n
        || mult.as_array().len() != v
        || lam_rows.as_array().len() != dd
    {
        return Err(PyValueError::new_err(
            "shapes: X N x D, y N, theta (D + 1) x G, mult G, lam_rows D",
        ));
    }
    if let Some(p) = &prior {
        if p.as_array().dim() != (dd, v) {
            return Err(PyValueError::new_err("shapes: prior D x G"));
        }
    }
    let lr: Vec<f64> = lam_rows.as_array().iter().cloned().collect();
    if !(lam_b >= 0.0 && lr.iter().all(|&l| l >= 0.0)) {
        return Err(PyValueError::new_err("penalties must be non-negative"));
    }
    if !beta.is_finite() {
        return Err(PyValueError::new_err("beta must be finite"));
    }
    let xs = slice2(&x, "X")?;
    let ts = slice2(&theta, "theta")?;
    let ps: &[f64] = match &prior {
        Some(p) => slice2(p, "prior")?,
        None => &[],
    };
    let ms: Vec<f64> = mult.as_array().iter().cloned().collect();
    if ms.iter().any(|&m| m.is_nan() || m < 1.0) {
        return Err(PyValueError::new_err("multiplicities must be >= 1"));
    }
    let ys: Vec<usize> = y
        .as_slice()
        .map_err(err)?
        .iter()
        .map(|&t| t as usize)
        .collect();
    if ys.iter().any(|&t| t >= v) {
        return Err(PyValueError::new_err("a target is out of range"));
    }
    let (f, g, gb) = py.detach(|| {
        linear::grouped_tied_nll_grad(xs, &ys, dd, ts, v, &ms, &lr, lam_b, ps, beta, rescale)
    });
    Ok((
        f,
        numpy::ndarray::Array2::from_shape_vec((dd + 1, v), g)
            .map_err(err)?
            .into_pyarray(py),
        gb,
    ))
}

/// The penalised readout objective over grouped classes (see qlm_block::readout::linear::grouped_nll_grad_l2):
/// theta (D + 1) x G in (optionally sqrt(mult)-rescaled) coordinates, mult G multiplicities,
/// y targets in 0..G. Returns the objective and its gradient with respect to theta.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn linear_grouped_nll_grad_l2<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, i64>,
    theta: PyReadonlyArray2<'py, f64>,
    mult: PyReadonlyArray1<'py, f64>,
    lam_w: f64,
    lam_b: f64,
    rescale: bool,
) -> PyResult<(f64, Bound<'py, PyArray2<f64>>)> {
    let (n, dd) = x.as_array().dim();
    let (wr, v) = theta.as_array().dim();
    if wr != dd + 1 || y.as_array().len() != n || mult.as_array().len() != v {
        return Err(PyValueError::new_err(
            "shapes: X N x D, y N, theta (D + 1) x G, mult G",
        ));
    }
    if !(lam_w >= 0.0 && lam_b >= 0.0) {
        return Err(PyValueError::new_err("penalties must be non-negative"));
    }
    let xs = slice2(&x, "X")?;
    let ts = slice2(&theta, "theta")?;
    let ms: Vec<f64> = mult.as_array().iter().cloned().collect();
    if ms.iter().any(|&m| m.is_nan() || m < 1.0) {
        return Err(PyValueError::new_err("multiplicities must be >= 1"));
    }
    let ys: Vec<usize> = y
        .as_slice()
        .map_err(err)?
        .iter()
        .map(|&t| t as usize)
        .collect();
    if ys.iter().any(|&t| t >= v) {
        return Err(PyValueError::new_err("a target is out of range"));
    }
    let (f, g) =
        py.detach(|| linear::grouped_nll_grad_l2(xs, &ys, dd, ts, v, &ms, lam_w, lam_b, rescale));
    Ok((
        f,
        numpy::ndarray::Array2::from_shape_vec((dd + 1, v), g)
            .map_err(err)?
            .into_pyarray(py),
    ))
}

/// The L2-penalised readout objective: mean NLL (nats) + lam_w/2 ||W[:D]||^2 + lam_b/2 ||W[D]||^2,
/// and its gradient, (D + 1) x V.
#[pyfunction]
pub fn linear_nll_grad_l2<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, i64>,
    w: PyReadonlyArray2<'py, f64>,
    lam_w: f64,
    lam_b: f64,
) -> PyResult<(f64, Bound<'py, PyArray2<f64>>)> {
    let (n, dd) = x.as_array().dim();
    let (wr, v) = w.as_array().dim();
    if wr != dd + 1 || y.as_array().len() != n {
        return Err(PyValueError::new_err("shapes: X N x D, y N, W (D + 1) x V"));
    }
    if !(lam_w >= 0.0 && lam_b >= 0.0) {
        return Err(PyValueError::new_err("penalties must be non-negative"));
    }
    let xs = slice2(&x, "X")?;
    let ws = slice2(&w, "W")?;
    let ys: Vec<usize> = y
        .as_slice()
        .map_err(err)?
        .iter()
        .map(|&t| t as usize)
        .collect();
    if ys.iter().any(|&t| t >= v) {
        return Err(PyValueError::new_err("a target is out of range"));
    }
    let (f, g) = py.detach(|| linear::nll_grad_l2(xs, &ys, dd, ws, v, lam_w, lam_b));
    Ok((
        f,
        numpy::ndarray::Array2::from_shape_vec((dd + 1, v), g)
            .map_err(err)?
            .into_pyarray(py),
    ))
}

/// Mean negative log-likelihood (nats) and gradient of the linear-softmax readout
/// softmax(X W[:-1] + W[-1]); X is N x D, y N targets, W (D + 1) x V. Deterministic.
#[pyfunction]
pub fn linear_nll_grad<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, i64>,
    w: PyReadonlyArray2<'py, f64>,
) -> PyResult<(f64, Bound<'py, PyArray2<f64>>)> {
    let (n, dd) = x.as_array().dim();
    let (wr, v) = w.as_array().dim();
    if wr != dd + 1 || y.as_array().len() != n {
        return Err(PyValueError::new_err("shapes: X N x D, y N, W (D + 1) x V"));
    }
    let xs = slice2(&x, "X")?;
    let ws = slice2(&w, "W")?;
    let ys: Vec<usize> = y
        .as_slice()
        .map_err(err)?
        .iter()
        .map(|&t| t as usize)
        .collect();
    if ys.iter().any(|&t| t >= v) {
        return Err(PyValueError::new_err("a target is out of range"));
    }
    let (f, g) = py.detach(|| linear::nll_grad(xs, &ys, dd, ws, v));
    Ok((
        f,
        numpy::ndarray::Array2::from_shape_vec((dd + 1, v), g)
            .map_err(err)?
            .into_pyarray(py),
    ))
}

/// Mean negative log-likelihood (nats) of the linear-softmax readout and its gradient with
/// respect to the input columns c0..c1 of X (N x (c1 - c0)), the readout W fixed. Deterministic.
#[pyfunction]
pub fn linear_nll_grad_input<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, i64>,
    w: PyReadonlyArray2<'py, f64>,
    c0: usize,
    c1: usize,
) -> PyResult<(f64, Bound<'py, PyArray2<f64>>)> {
    let (n, dd) = x.as_array().dim();
    let (wr, v) = w.as_array().dim();
    if wr != dd + 1 || y.as_array().len() != n {
        return Err(PyValueError::new_err("shapes: X N x D, y N, W (D + 1) x V"));
    }
    if c0 > c1 || c1 > dd {
        return Err(PyValueError::new_err("columns: need c0 <= c1 <= D"));
    }
    let xs = slice2(&x, "X")?;
    let ws = slice2(&w, "W")?;
    let ys: Vec<usize> = y
        .as_slice()
        .map_err(err)?
        .iter()
        .map(|&t| t as usize)
        .collect();
    if ys.iter().any(|&t| t >= v) {
        return Err(PyValueError::new_err("a target is out of range"));
    }
    let (f, g) = py.detach(|| linear::nll_grad_input(xs, &ys, dd, ws, v, c0, c1));
    Ok((
        f,
        numpy::ndarray::Array2::from_shape_vec((n, c1 - c0), g)
            .map_err(err)?
            .into_pyarray(py),
    ))
}

/// Mean negative log-likelihood (nats) of the linear-softmax readout, without the gradient.
#[pyfunction]
pub fn linear_nll<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, i64>,
    w: PyReadonlyArray2<'py, f64>,
) -> PyResult<f64> {
    let (n, dd) = x.as_array().dim();
    let (wr, v) = w.as_array().dim();
    if wr != dd + 1 || y.as_array().len() != n {
        return Err(PyValueError::new_err("shapes: X N x D, y N, W (D + 1) x V"));
    }
    let xs = slice2(&x, "X")?;
    let ws = slice2(&w, "W")?;
    let ys: Vec<usize> = y
        .as_slice()
        .map_err(err)?
        .iter()
        .map(|&t| t as usize)
        .collect();
    if ys.iter().any(|&t| t >= v) {
        return Err(PyValueError::new_err("a target is out of range"));
    }
    Ok(py.detach(|| linear::nll(xs, &ys, dd, ws, v)))
}

/// Open and verify a checkpoint; returns its manifest (raises if anything fails verification).
#[pyfunction]
pub fn checkpoint_manifest(py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
    let ck = qlm_format::Checkpoint::open(path).map_err(err)?;
    crate::to_py_json(py, &ck.manifest)
}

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
    m.add_class::<PyBlockModel>()?;
    m.add_class::<PyReadGraph>()?;
    m.add_function(wrap_pyfunction!(linear_nll_grad, m)?)?;
    m.add_function(wrap_pyfunction!(linear_nll_grad_l2, m)?)?;
    m.add_function(wrap_pyfunction!(linear_grouped_nll_grad_l2, m)?)?;
    m.add_function(wrap_pyfunction!(linear_grouped_tied_nll_grad, m)?)?;
    m.add_function(wrap_pyfunction!(linear_nll, m)?)?;
    m.add_function(wrap_pyfunction!(linear_nll_grad_input, m)?)?;
    m.add_function(wrap_pyfunction!(checkpoint_manifest, m)?)?;
    Ok(())
}
