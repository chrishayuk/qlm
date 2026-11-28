//! Python bindings for the Q-LM engine: `import qlm`.
//!
//! The working graph and lift counting, with the same semantics as the Python
//! reference (`q-lm/v4/wgraph.py`, with `TIE = "node"`).

use indexmap::IndexMap;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use qlm_graph as g;
use qlm_train::hmm;

fn parse_ops(ops: Vec<Vec<String>>) -> PyResult<Vec<g::Op>> {
    ops.into_iter()
        .map(|o| {
            let v = match o.get(2).map(String::as_str) {
                None | Some("w") => g::ValueKind::Word,
                Some("succ") => g::ValueKind::Successor,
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
    #[pyo3(signature = (ops, lifts, cls, end, frozen=false, predict="final", p_uni=None))]
    #[allow(clippy::too_many_arguments)]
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
        Ok(PyProgram {
            inner: g::Program::new(&ops, lifts, cls, end, frozen, parse_predict(predict)?),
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

#[pymodule]
fn qlm(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLiftTable>()?;
    m.add_class::<PyGraph>()?;
    m.add_class::<PyProgram>()?;
    m.add_class::<PyHmm>()?;
    m.add_function(wrap_pyfunction!(count_lift, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
