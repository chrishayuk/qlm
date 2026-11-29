//! Bindings for the embedding-native block (`qlm-block`), checkpoints (`qlm-format`) and the
//! linear-softmax objective (`qlm-decode::linear`).

use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use qlm_block as b;
use qlm_decode::linear;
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
            routes.append(r.iter().map(|s| (s.node, s.weight)).collect::<Vec<_>>())?;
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
        let rp = py.detach(|| self.inner.replay(&tr, &ivs));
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

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBlockModel>()?;
    m.add_function(wrap_pyfunction!(linear_nll_grad, m)?)?;
    m.add_function(wrap_pyfunction!(linear_nll, m)?)?;
    m.add_function(wrap_pyfunction!(checkpoint_manifest, m)?)?;
    Ok(())
}
