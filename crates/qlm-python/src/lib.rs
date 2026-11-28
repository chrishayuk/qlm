//! Python bindings for the Q-LM engine: `import qlm`.
//!
//! The working graph and lift counting, with the same semantics as the Python
//! reference (`q-lm/v4/wgraph.py`, with `TIE = "node"`).

use indexmap::IndexMap;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use qlm_decode as qd;
use qlm_graph as g;
use qlm_metrics as qm;
use qlm_train::hmm;

fn parse_ops(ops: Vec<Vec<String>>) -> PyResult<Vec<g::Op>> {
    ops.into_iter()
        .map(|o| {
            let v = match o.get(2).map(String::as_str) {
                None | Some("w") => g::ValueKind::Word,
                Some("succ") => g::ValueKind::Successor,
                Some("c") => g::ValueKind::Class,
                Some(x) => {
                    return Err(PyValueError::new_err(format!(
                        "unknown value kind {x:?} (w or succ)"
                    )))
                }
            };
            if o.len() < 2 || o.len() > 3 {
                return Err(PyValueError::new_err("an op is (q, k) or (q, k, v)"));
            }
            Ok(g::Op::new(&o[0], &o[1], v))
        })
        .collect()
}

fn parse_predict(p: &str) -> PyResult<g::Predict> {
    match p {
        "final" => Ok(g::Predict::Final),
        "all" => Ok(g::Predict::All),
        "id" => Ok(g::Predict::Identity),
        x => Err(PyValueError::new_err(format!(
            "unknown predict {x:?} (final, all or id)"
        ))),
    }
}

/// A learned lift table: {(query value, key value): lift}, in insertion order.
#[pyclass(name = "LiftTable", module = "qlm", skip_from_py_object)]
#[derive(Clone)]
struct PyLiftTable {
    inner: g::LiftTable,
}

#[pymethods]
impl PyLiftTable {
    #[new]
    #[pyo3(signature = (table=None))]
    fn new(table: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut map = IndexMap::new();
        if let Some(t) = table {
            for (k, v) in t.iter() {
                let (a, b): (i64, i64) = k.extract()?;
                map.insert((a, b), v.extract::<f64>()?);
            }
        }
        Ok(PyLiftTable {
            inner: g::LiftTable { map },
        })
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (&(a, b), &l) in &self.inner.map {
            d.set_item(PyTuple::new(py, [a, b])?, l)?;
        }
        Ok(d)
    }

    fn get(&self, q: i64, k: i64) -> Option<f64> {
        self.inner.get(q, k)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

/// The working graph of one story prefix.
///
/// ops: [(q, k)] or [(q, k, v)] with v "w" or "succ"; lifts: one LiftTable per op;
/// cls: the class of each token id (tokens beyond it have class -1); end: the end token;
/// predict: "final", "all" or "id"; p_uni: the unigram over tokens (needed for dist).
#[pyclass(name = "Graph", module = "qlm", unsendable)]
struct PyGraph {
    inner: g::Graph,
    p_uni: std::sync::Arc<Vec<f64>>,
}

#[pymethods]
impl PyGraph {
    #[new]
    #[pyo3(signature = (ops, lifts, cls, end, frozen=false, predict="final", p_uni=None))]
    fn new(
        ops: Vec<Vec<String>>,
        lifts: Vec<PyRef<'_, PyLiftTable>>,
        cls: Vec<i64>,
        end: i64,
        frozen: bool,
        predict: &str,
        p_uni: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        let ops = parse_ops(ops)?;
        if ops.len() != lifts.len() {
            return Err(PyValueError::new_err("one lift table per op"));
        }
        let lifts = lifts.iter().map(|l| l.inner.clone()).collect();
        Ok(PyGraph {
            inner: g::Graph::new(&ops, lifts, cls, end, frozen, parse_predict(predict)?),
            p_uni: std::sync::Arc::new(p_uni.unwrap_or_default()),
        })
    }

    fn add(&mut self, tok: i64) {
        self.inner.add(tok);
    }

    /// Apply every pass at the current position; the last pass's addressed nodes [(node, score)].
    fn run(&mut self) -> Vec<(usize, f64)> {
        self.inner.run()
    }

    /// The next-token distribution: ({token: probability}, rest), rest the unigram weight.
    fn dist(&mut self) -> PyResult<(IndexMap<i64, f64>, f64)> {
        if self.p_uni.is_empty() {
            return Err(PyValueError::new_err(
                "construct the graph with p_uni to use dist",
            ));
        }
        let d = self.inner.dist(&self.p_uni);
        Ok((d.explicit, d.rest))
    }

    /// Probability of every token of a story (a flat token list, sentence ends included),
    /// predicting each from the graph built so far; the graph grows as it goes.
    fn story_probs(&mut self, py: Python<'_>, toks: Vec<i64>) -> PyResult<Vec<f64>> {
        if self.p_uni.is_empty() {
            return Err(PyValueError::new_err(
                "construct the graph with p_uni to use story_probs",
            ));
        }
        let (inner, p_uni) = (&mut self.inner, &self.p_uni);
        Ok(py.detach(|| inner.story_probs(&toks, p_uni)))
    }

    fn features(&self, n: usize, t: &str) -> IndexMap<i64, f64> {
        self.inner.features(n, t)
    }

    fn discarded(&self, n: usize, t: &str) -> f64 {
        self.inner.discarded(n, t)
    }

    fn successor(&self, n: usize) -> Option<i64> {
        self.inner.successor(n)
    }

    /// The Trace level: when true, every pass records what it did (take_trace()).
    #[getter]
    fn get_tracing(&self) -> bool {
        self.inner.tracing
    }
    #[setter]
    fn set_tracing(&mut self, on: bool) {
        self.inner.tracing = on;
    }

    /// The passes recorded since the last call, as dicts (native trace semantics).
    fn take_trace<'py>(&mut self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut out = Vec::new();
        for p in self.inner.take_trace() {
            let d = PyDict::new(py);
            d.set_item("node", p.node)?;
            d.set_item("pass", p.pass)?;
            d.set_item("q", p.q)?;
            d.set_item("k", p.k)?;
            d.set_item(
                "v",
                match p.v {
                    g::ValueKind::Word => "w",
                    g::ValueKind::Successor => "succ",
                    g::ValueKind::Class => "c",
                },
            )?;
            d.set_item("query", p.query)?;
            d.set_item("matches", p.matches)?;
            d.set_item("total", p.total)?;
            d.set_item("strength", p.strength)?;
            d.set_item("read", p.read)?;
            d.set_item("written", p.written)?;
            d.set_item("revised", p.revised)?;
            out.push(d);
        }
        Ok(out)
    }

    /// The token (word) of node n.
    fn token(&self, n: usize) -> Option<i64> {
        self.inner.token(n)
    }

    #[getter]
    fn lookups(&self) -> u64 {
        self.inner.lookups
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

/// A working-graph program: ops, their lift tables, token classes and the prediction rule,
/// shared read-only by every story's graph.
#[pyclass(name = "Program", module = "qlm", skip_from_py_object)]
struct PyProgram {
    inner: std::sync::Arc<g::Program>,
    p_uni: std::sync::Arc<Vec<f64>>,
}

#[pymethods]
impl PyProgram {
    #[new]
    /// max_addr: the result budget for addressed nodes per operation (default 64).
    #[pyo3(signature = (ops, lifts, cls, end, frozen=false, predict="final", p_uni=None, max_addr=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        ops: Vec<Vec<String>>,
        lifts: Vec<PyRef<'_, PyLiftTable>>,
        cls: Vec<i64>,
        end: i64,
        frozen: bool,
        predict: &str,
        p_uni: Option<Vec<f64>>,
        max_addr: Option<usize>,
    ) -> PyResult<Self> {
        let ops = parse_ops(ops)?;
        if ops.len() != lifts.len() {
            return Err(PyValueError::new_err("one lift table per op"));
        }
        let lifts = lifts.iter().map(|l| l.inner.clone()).collect();
        let mut prog = g::Program::new(&ops, lifts, cls, end, frozen, parse_predict(predict)?);
        if let Some(m) = max_addr {
            prog = prog.with_budgets(qlm_core::Budgets {
                max_addr: m,
                ..qlm_core::Budgets::default()
            });
        }
        Ok(PyProgram {
            inner: prog,
            p_uni: std::sync::Arc::new(p_uni.unwrap_or_default()),
        })
    }

    /// A fresh working graph sharing this program's tables (and its unigram, if given).
    fn graph(&self) -> PyGraph {
        PyGraph {
            inner: g::Graph::from_program(std::sync::Arc::clone(&self.inner)),
            p_uni: std::sync::Arc::clone(&self.p_uni),
        }
    }

    /// Token probabilities for many stories (flat token lists), in parallel; identical to
    /// running each story's graph sequentially.
    #[pyo3(signature = (stories, p_uni=None))]
    fn story_probs(
        &self,
        py: Python<'_>,
        stories: Vec<Vec<i64>>,
        p_uni: Option<Vec<f64>>,
    ) -> PyResult<Vec<Vec<f64>>> {
        let prog = std::sync::Arc::clone(&self.inner);
        let p_uni = match p_uni {
            Some(p) => std::sync::Arc::new(p),
            None if !self.p_uni.is_empty() => std::sync::Arc::clone(&self.p_uni),
            None => return Err(PyValueError::new_err("give p_uni here or to Program")),
        };
        Ok(py.detach(|| g::story_probs_many(&prog, &stories, &p_uni)))
    }
}

/// The lift table for a new pass (q, k) after ops, counted on stories (lists of sentences,
/// each a token list without the end token). As wgraph.count_lift.
#[pyfunction]
#[pyo3(signature = (stories, ops, lifts, q, k, cls, end, frozen=false, parallel=false))]
#[allow(clippy::too_many_arguments)]
fn count_lift(
    py: Python<'_>,
    stories: Vec<Vec<Vec<i64>>>,
    ops: Vec<Vec<String>>,
    lifts: Vec<PyRef<'_, PyLiftTable>>,
    q: &str,
    k: &str,
    cls: Vec<i64>,
    end: i64,
    frozen: bool,
    parallel: bool,
) -> PyResult<PyLiftTable> {
    let ops = parse_ops(ops)?;
    let lifts: Vec<g::LiftTable> = lifts.iter().map(|l| l.inner.clone()).collect();
    let (q, k) = (q.to_string(), k.to_string());
    // parallel: deterministic, the reference's key order, sums grouped by story (last-bit
    // differences from the sequential reference); sequential: bit-identical to the reference.
    let inner = py.detach(|| {
        if parallel {
            g::count_lift_parallel(&stories, &ops, &lifts, &q, &k, &cls, end, frozen)
        } else {
            g::count_lift(&stories, &ops, &lifts, &q, &k, &cls, end, frozen)
        }
    });
    Ok(PyLiftTable { inner })
}

/// A discrete HMM of contextual roles (QLM-BLOCK-001 S1): pi (K), A (K x K), E (K x V1).
/// Same semantics as q-lm/v5/hmm.py; parity to 1e-12 relative (numpy sums in BLAS order).
#[pyclass(name = "Hmm", module = "qlm")]
struct PyHmm {
    inner: hmm::Hmm,
}

#[pymethods]
impl PyHmm {
    #[new]
    fn new(
        pi: PyReadonlyArray1<'_, f64>,
        a: PyReadonlyArray2<'_, f64>,
        e: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Self> {
        let (pi, a, e) = (pi.as_array(), a.as_array(), e.as_array());
        let (k, v1) = (e.shape()[0], e.shape()[1]);
        if pi.len() != k || a.shape() != [k, k] {
            return Err(PyValueError::new_err("shapes: pi (K), A (K, K), E (K, V1)"));
        }
        Ok(PyHmm {
            inner: hmm::Hmm::new(
                k,
                v1,
                pi.to_vec(),
                a.iter().copied().collect(),
                e.iter().copied().collect(),
            ),
        })
    }

    /// Role posteriors after each token (T x K) and each token's probability.
    fn forward<'py>(
        &self,
        py: Python<'py>,
        ids: Vec<usize>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<f64>)> {
        let f = self.inner.forward(&ids);
        let k = self.inner.k;
        let flat: Vec<f64> = f.posteriors.into_iter().flatten().collect();
        let arr = numpy::ndarray::Array2::from_shape_vec((ids.len(), k), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((arr.into_pyarray(py), f.probs))
    }

    /// P(next | sentence prefix) over all V1 tokens.
    fn full_dist<'py>(&self, py: Python<'py>, prefix: Vec<usize>) -> Bound<'py, PyArray1<f64>> {
        self.inner.full_dist(&prefix).into_pyarray(py)
    }

    fn log_likelihood(&self, py: Python<'_>, sents: Vec<Vec<usize>>) -> f64 {
        let h = &self.inner;
        py.detach(|| h.log_likelihood(&sents))
    }

    /// `iters` Baum-Welch iterations, parallel over sentence chunks; returns each iteration's
    /// training log-likelihood (natural log, before its update).
    #[pyo3(signature = (sents, iters, chunk=64))]
    fn baum_welch(
        &mut self,
        py: Python<'_>,
        sents: Vec<Vec<usize>>,
        iters: usize,
        chunk: usize,
    ) -> Vec<f64> {
        let h = &mut self.inner;
        py.detach(|| {
            (0..iters)
                .map(|_| h.baum_welch_step(&sents, chunk))
                .collect()
        })
    }

    #[getter]
    fn pi<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.pi.clone().into_pyarray(py)
    }
    #[getter]
    fn a<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let k = self.inner.k;
        Ok(
            numpy::ndarray::Array2::from_shape_vec((k, k), self.inner.a.clone())
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
        )
    }
    #[getter]
    fn e<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (k, v1) = (self.inner.k, self.inner.v1);
        Ok(
            numpy::ndarray::Array2::from_shape_vec((k, v1), self.inner.e.clone())
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
        )
    }
}

fn to_py_json(py: Python<'_>, v: &serde_json::Value) -> PyResult<Py<PyAny>> {
    let json = py.import("json")?;
    Ok(json
        .call_method1("loads", (serde_json::to_string(v).expect("serialisable"),))?
        .unbind())
}

fn from_py_json(py: Python<'_>, o: &Bound<'_, PyAny>) -> PyResult<serde_json::Value> {
    let s: String = py.import("json")?.call_method1("dumps", (o,))?.extract()?;
    serde_json::from_str(&s).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Mergeable metrics with the standard capability breakdown (qlm-metrics): sums only, so
/// shards and workers merge exactly.
#[pyclass(name = "Metrics", module = "qlm", skip_from_py_object)]
#[derive(Clone)]
struct PyMetrics {
    inner: qm::Metrics,
}

#[pymethods]
impl PyMetrics {
    #[new]
    fn new() -> Self {
        PyMetrics {
            inner: qm::Metrics::new(),
        }
    }

    /// Add tokens: bits, sentence positions, target frequency ranks (-1 unseen), END flags,
    /// seen-earlier flags, and optionally a reference model's bits on the same tokens.
    #[pyo3(signature = (bits, positions, ranks, is_end, seen_before, ref_bits=None))]
    fn add_tokens(
        &mut self,
        bits: Vec<f64>,
        positions: Vec<usize>,
        ranks: Vec<i64>,
        is_end: Vec<bool>,
        seen_before: Vec<bool>,
        ref_bits: Option<Vec<f64>>,
    ) -> PyResult<()> {
        let n = bits.len();
        if [
            positions.len(),
            ranks.len(),
            is_end.len(),
            seen_before.len(),
        ]
        .iter()
        .any(|&l| l != n)
            || ref_bits.as_ref().is_some_and(|r| r.len() != n)
        {
            return Err(PyValueError::new_err(
                "all token arrays must have the same length",
            ));
        }
        for i in 0..n {
            self.inner.add_token(&qm::TokenObs {
                bits: bits[i],
                ref_bits: ref_bits.as_ref().map(|r| r[i]),
                position: positions[i],
                rank: (ranks[i] >= 0).then_some(ranks[i] as usize),
                is_end: is_end[i],
                seen_before: seen_before[i],
            });
        }
        Ok(())
    }

    /// Add role posteriors (T x K): utilisation and entropy of contextual roles. model: the
    /// snapshot the states belong to (e.g. its file hash); merges check it.
    #[pyo3(signature = (post, model=""))]
    fn add_roles(&mut self, post: PyReadonlyArray2<'_, f64>, model: &str) -> PyResult<()> {
        let a = post.as_array();
        let k = a.shape()[1];
        let r = self
            .inner
            .roles
            .get_or_insert_with(|| qm::RoleStats::for_model(k, model));
        if r.model != model || r.mass.len() != k {
            return Err(PyValueError::new_err(
                "role posteriors from a different model or state count",
            ));
        }
        for row in a.rows() {
            r.add_posterior(&row.to_vec());
        }
        Ok(())
    }

    fn op(&mut self, name: &str, calls: u64, seconds: f64, items: u64) {
        self.inner.op(name, calls, (seconds * 1e9) as u64, items);
    }

    fn merge(&mut self, other: &PyMetrics) -> PyResult<()> {
        self.inner
            .merge(&other.inner)
            .map_err(PyValueError::new_err)
    }

    fn report(&self, title: &str) -> String {
        self.inner.report(title)
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        to_py_json(py, &self.inner.to_json())
    }
}

/// A run directory watchable from outside while the run is going: events.jsonl (appended,
/// flushed per event) and status.json (replaced atomically).
#[pyclass(name = "Run", module = "qlm", unsendable)]
struct PyRun {
    inner: qm::RunDir,
}

#[pymethods]
impl PyRun {
    #[new]
    fn new(py: Python<'_>, dir: &str, info: &Bound<'_, PyAny>) -> PyResult<Self> {
        let info = from_py_json(py, info)?;
        Ok(PyRun {
            inner: qm::RunDir::create(dir, &info)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        })
    }

    fn event(&mut self, py: Python<'_>, kind: &str, fields: &Bound<'_, PyAny>) -> PyResult<()> {
        let v = from_py_json(py, fields)?;
        self.inner
            .event(kind, v)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Write a status snapshot; with metrics, its standard breakdown is included.
    #[pyo3(signature = (fields, metrics=None))]
    fn status(
        &mut self,
        py: Python<'_>,
        fields: &Bound<'_, PyAny>,
        metrics: Option<&PyMetrics>,
    ) -> PyResult<()> {
        let mut v = from_py_json(py, fields)?;
        if let (Some(m), serde_json::Value::Object(o)) = (metrics, &mut v) {
            o.insert("metrics".into(), m.inner.to_json());
            o.insert(
                "report".into(),
                serde_json::Value::String(m.inner.report("")),
            );
        }
        self.inner
            .status(&v)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Refresh the heartbeat (call at least every heartbeat_every seconds).
    fn heartbeat(&mut self) -> PyResult<()> {
        self.inner
            .heartbeat()
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// True once RUN_DIR/cancel exists.
    fn cancelled(&self) -> bool {
        self.inner.cancelled()
    }

    /// End the run: "completed", "failed" or "cancelled". Releases the writer lock.
    #[pyo3(signature = (state="completed", fields=None))]
    fn finish(
        &mut self,
        py: Python<'_>,
        state: &str,
        fields: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let st: &'static str = match state {
            "completed" => "completed",
            "failed" => "failed",
            "cancelled" => "cancelled",
            x => return Err(PyValueError::new_err(format!("unknown state {x:?}"))),
        };
        let v = match fields {
            Some(f) => from_py_json(py, f)?,
            None => serde_json::json!({}),
        };
        self.inner
            .finish(st, v)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[getter]
    fn run_id(&self) -> String {
        self.inner.run_id.clone()
    }
}

/// SHA-256 of a file (corpus and split identities for run records).
#[pyfunction]
fn file_sha256(path: &str) -> PyResult<String> {
    qm::file_sha256(path).map_err(|e| PyValueError::new_err(e.to_string()))
}

type FeatTuple<'py> = (
    f64,
    i64,
    i64,
    Option<PyReadonlyArray1<'py, f64>>,
    Option<PyReadonlyArray1<'py, f64>>,
    Option<PyReadonlyArray1<'py, i64>>,
    Option<PyReadonlyArray1<'py, f64>>,
);

fn to_feature(t: FeatTuple<'_>) -> qd::Feature {
    let (cst, base, map, table, dense, oi, ov) = t;
    let mut overrides: Vec<(u32, f64)> = match (oi, ov) {
        (Some(i), Some(v)) => i
            .as_array()
            .iter()
            .zip(v.as_array().iter())
            .map(|(&a, &b)| (a as u32, b))
            .collect(),
        _ => Vec::new(),
    };
    overrides.sort_by_key(|o| o.0);
    qd::Feature {
        cst,
        base: (base >= 0).then_some(base as u32),
        map: (map >= 0).then_some(map as u32),
        table: table.map(|t| t.as_array().to_vec()).unwrap_or_default(),
        dense: dense.map(|d| d.as_array().to_vec()),
        overrides,
    }
}

/// A signed log-linear decoder over structured evidence features (qlm-decode).
///
/// A feature is (cst, base_id, map_id, table, dense, override_tokens, override_values); use -1
/// and None for absent parts. Its value for token y is dense[y] if given, else the override if
/// y has one, else cst + base[y] + table[map[y]].
#[pyclass(name = "Decoder", module = "qlm", unsendable)]
struct PyDecoder {
    inner: qd::Dataset,
}

#[pymethods]
impl PyDecoder {
    #[new]
    fn new(v1: usize) -> Self {
        PyDecoder {
            inner: qd::Dataset {
                v1,
                reg: qd::Registry::default(),
                positions: Vec::new(),
            },
        }
    }

    fn register_base(&mut self, v: PyReadonlyArray1<'_, f64>) -> usize {
        self.inner.reg.bases.push(v.as_array().to_vec());
        self.inner.reg.bases.len() - 1
    }

    fn register_map(&mut self, m: PyReadonlyArray1<'_, i64>) -> usize {
        self.inner
            .reg
            .maps
            .push(m.as_array().iter().map(|&x| x as u32).collect());
        self.inner.reg.maps.len() - 1
    }

    fn add_position(&mut self, y: usize, bucket: usize, feats: Vec<FeatTuple<'_>>) {
        let feats = feats.into_iter().map(to_feature).collect();
        self.inner.positions.push(qd::Position {
            feats,
            y: y as u32,
            bucket,
        });
    }

    /// (positions, log-likelihood (natural), gradient, Hessian) for weights w, over one bucket or all.
    #[pyo3(signature = (w, bucket=None, chunk=64))]
    fn stats<'py>(
        &self,
        py: Python<'py>,
        w: Vec<f64>,
        bucket: Option<usize>,
        chunk: usize,
    ) -> PyResult<(
        usize,
        f64,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray2<f64>>,
    )> {
        let d = &self.inner;
        let st = py.detach(|| d.stats(&w, bucket, chunk));
        let j = w.len();
        let h = numpy::ndarray::Array2::from_shape_vec((j, j), st.hess)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((st.n, st.ll, st.grad.into_pyarray(py), h.into_pyarray(py)))
    }

    /// Fit one bucket by damped Newton from w0; returns (weights, iteration log as dicts).
    #[pyo3(signature = (bucket, w0, max_iters=25, tol=1e-7, grad_tol=0.0, l2=0.0, chunk=64, nonneg=false, kkt_tol=1e-6))]
    #[allow(clippy::too_many_arguments)]
    fn fit_bucket<'py>(
        &self,
        py: Python<'py>,
        bucket: usize,
        w0: Vec<f64>,
        max_iters: usize,
        tol: f64,
        grad_tol: f64,
        l2: f64,
        chunk: usize,
        nonneg: bool,
        kkt_tol: f64,
    ) -> PyResult<(Vec<f64>, Vec<Bound<'py, PyDict>>)> {
        let d = &self.inner;
        let opt = qd::FitOptions {
            max_iters,
            tol,
            grad_tol,
            l2,
            chunk,
            nonneg,
            kkt_tol,
        };
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let (w, log) = py.detach(|| d.fit_bucket(bucket, &w0, &opt, &cancel, |_| {}));
        let mut out = Vec::new();
        for r in log {
            let dct = PyDict::new(py);
            dct.set_item("bucket", r.bucket)?;
            dct.set_item("iteration", r.iteration)?;
            dct.set_item("ll_per_position", r.ll_per_position)?;
            dct.set_item("grad_norm", r.grad_norm)?;
            dct.set_item("kkt", r.kkt)?;
            dct.set_item("step", r.step)?;
            out.push(dct);
        }
        Ok((w, out))
    }

    /// The next-token distribution for one position's features under weights w.
    fn distribution<'py>(
        &self,
        py: Python<'py>,
        feats: Vec<FeatTuple<'_>>,
        w: Vec<f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        let f: Vec<qd::Feature> = feats.into_iter().map(to_feature).collect();
        qd::Dataset::distribution(&self.inner.reg, self.inner.v1, &f, &w).into_pyarray(py)
    }

    #[getter]
    fn positions(&self) -> usize {
        self.inner.positions.len()
    }

    #[getter]
    fn bytes(&self) -> usize {
        self.inner.bytes()
    }
}

#[pymodule]
fn qlm(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLiftTable>()?;
    m.add_class::<PyGraph>()?;
    m.add_class::<PyProgram>()?;
    m.add_class::<PyHmm>()?;
    m.add_class::<PyMetrics>()?;
    m.add_class::<PyDecoder>()?;
    m.add_class::<PyRun>()?;
    m.add_function(wrap_pyfunction!(file_sha256, m)?)?;
    m.add_function(wrap_pyfunction!(count_lift, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
