//! Bindings for the slot memory (qlm_block::slots): `SlotTables` (the learned read's statistics,
//! as data) and `SlotSession` (the memory along a document, composed with a model's
//! distribution).

use crate::args::err;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use qlm_block as b;
use std::collections::{BTreeMap, HashMap};

type Counts = HashMap<i64, f64>;

fn tok(t: i64, what: &str) -> PyResult<u32> {
    u32::try_from(t).map_err(|_| PyValueError::new_err(format!("{what}: id {t} out of range")))
}

fn toks(v: &[i64], what: &str) -> PyResult<Vec<u32>> {
    v.iter().map(|&t| tok(t, what)).collect()
}

fn counts(c: Counts, what: &str) -> PyResult<BTreeMap<u32, f64>> {
    c.into_iter().map(|(t, n)| Ok((tok(t, what)?, n))).collect()
}

/// The learned read's tables. Keys are tuples of `context` token ids (-1 before the start):
/// n, hit (counts per key), lam (fitted λ per key, overriding (hit + a) / (n + a + b)),
/// classes ({(key, condition or None): {class: count}}), post ({key: {token: count}}).
#[pyclass(name = "SlotTables", module = "qlm", frozen, skip_from_py_object)]
pub struct PySlotTables {
    pub(crate) inner: b::ReadTables,
}

#[pymethods]
impl PySlotTables {
    #[new]
    #[pyo3(signature = (context, n, hit, classes, post, *, a, b, n_classes, post_k, beta, lam=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        context: usize,
        n: HashMap<Vec<i64>, f64>,
        hit: HashMap<Vec<i64>, f64>,
        classes: HashMap<(Vec<i64>, Option<i64>), Counts>,
        post: HashMap<Vec<i64>, Counts>,
        a: f64,
        b: f64,
        n_classes: usize,
        post_k: f64,
        beta: f64,
        lam: Option<HashMap<Vec<i64>, f64>>,
    ) -> PyResult<Self> {
        let mut cl = HashMap::with_capacity(classes.len());
        for ((k, q), c) in classes {
            let q = q.map(|q| tok(q, "condition")).transpose()?;
            cl.insert((k, q), counts(c, "class")?);
        }
        let mut po = HashMap::with_capacity(post.len());
        for (k, c) in post {
            po.insert(k, counts(c, "post")?);
        }
        let inner = b::ReadTables {
            context,
            n,
            hit,
            lam: lam.unwrap_or_default(),
            a,
            b,
            classes: cl,
            n_classes,
            post: po,
            post_k,
            beta,
        };
        inner.check().map_err(err)?;
        Ok(PySlotTables { inner })
    }

    /// λ at a key.
    fn lam(&self, key: Vec<i64>) -> f64 {
        self.inner.lam(&key)
    }
    /// Approximate bytes of the tables' entries.
    #[getter]
    fn nbytes(&self) -> usize {
        self.inner.nbytes()
    }

    /// The tables as the constructor takes them, keys as tuples: (n, hit, lam, classes, post).
    #[allow(clippy::type_complexity)]
    fn tables<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        Bound<'py, PyDict>,
        Bound<'py, PyDict>,
        Bound<'py, PyDict>,
        Bound<'py, PyDict>,
        Bound<'py, PyDict>,
    )> {
        let t = &self.inner;
        let key = |k: &Vec<i64>| PyTuple::new(py, k);
        let plain = |m: &HashMap<Vec<i64>, f64>| -> PyResult<Bound<'py, PyDict>> {
            let d = PyDict::new(py);
            for (k, v) in m {
                d.set_item(key(k)?, v)?;
            }
            Ok(d)
        };
        let classes = PyDict::new(py);
        for ((k, c), m) in &t.classes {
            classes.set_item(
                PyTuple::new(py, [key(k)?.into_any(), c.into_pyobject(py)?.into_any()])?,
                m.clone(),
            )?;
        }
        let post = PyDict::new(py);
        for (k, m) in &t.post {
            post.set_item(key(k)?, m.clone())?;
        }
        Ok((plain(&t.n)?, plain(&t.hit)?, plain(&t.lam)?, classes, post))
    }
}

/// A document's slot memory, token by token. The caller supplies, as data, each token's slot
/// class, which tokens are values and which are addressable keys; per token, the current
/// span's focus; per span end, the subject, whether it writes and the focus it carries.
#[pyclass(name = "SlotSession", module = "qlm", unsendable)]
pub struct PySlotSession {
    pub(crate) inner: b::SlotSession,
}

#[pymethods]
impl PySlotSession {
    #[new]
    #[pyo3(signature = (slot_of, value, addressable, end, max_tokens, *, recency, rho, carry, consume, max_versions, identity, tables=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        slot_of: PyReadonlyArray1<'_, i64>,
        value: PyReadonlyArray1<'_, bool>,
        addressable: PyReadonlyArray1<'_, bool>,
        end: i64,
        max_tokens: usize,
        recency: f64,
        rho: f64,
        carry: bool,
        consume: bool,
        max_versions: u32,
        identity: &Bound<'_, PyAny>,
        tables: Option<PyRef<'_, PySlotTables>>,
    ) -> PyResult<Self> {
        let identity = identity_policy(identity)?;
        let cfg = b::SlotConfig {
            slot_of: toks(slot_of.as_slice().map_err(err)?, "slot_of")?,
            value: value.as_slice().map_err(err)?.to_vec(),
            addressable: addressable.as_slice().map_err(err)?.to_vec(),
            recency,
            rho,
            carry,
            consume,
        };
        let t = tables.map(|t| t.inner.clone());
        Ok(PySlotSession {
            inner: b::SlotSession::new(
                cfg,
                t,
                tok(end, "end")?,
                max_tokens,
                (max_versions, identity),
            )
            .map_err(err)?,
        })
    }

    /// The learned read of lp (needs tables).
    #[pyo3(signature = (lp, focus, cond=None))]
    fn next_log_probs<'py>(
        &self,
        py: Python<'py>,
        lp: PyReadonlyArray1<'_, f64>,
        focus: Vec<i64>,
        cond: Option<i64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let c = cond.map(|q| tok(q, "cond")).transpose()?;
        let out = self
            .inner
            .next_log_probs(lp.as_slice().map_err(err)?, &toks(&focus, "focus")?, c)
            .map_err(err)?;
        Ok(out.into_pyarray(py))
    }

    /// The fixed-strength read: lp + gamma * weight, renormalised.
    fn boost<'py>(
        &self,
        py: Python<'py>,
        lp: PyReadonlyArray1<'_, f64>,
        focus: Vec<i64>,
        gamma: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let out = self
            .inner
            .boost(lp.as_slice().map_err(err)?, &toks(&focus, "focus")?, gamma)
            .map_err(err)?;
        Ok(out.into_pyarray(py))
    }

    /// [(value, weight)] read by the focus (after carry and consumption).
    fn weights(&self, focus: Vec<i64>) -> PyResult<Vec<(u32, f64)>> {
        Ok(self.inner.weights(&toks(&focus, "focus")?))
    }

    fn push(&mut self, tok_: i64, focus: Vec<i64>) -> PyResult<()> {
        let t = tok(tok_, "token")?;
        self.inner.push(t, &toks(&focus, "focus")?).map_err(err)
    }

    #[pyo3(signature = (subject, write, carry_focus))]
    fn commit(&mut self, subject: Option<i64>, write: bool, carry_focus: Vec<i64>) -> PyResult<()> {
        let s = subject.map(|s| tok(s, "subject")).transpose()?;
        self.inner
            .commit(s, write, &toks(&carry_focus, "carry_focus")?)
            .map_err(err)
    }

    /// {key: {slot: (value, time)}}.
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, slots) in self.inner.memory().entries().map_err(err)? {
            let s = PyDict::new(py);
            for (c, f) in slots {
                s.set_item(c, (f.value, f.time))?;
            }
            d.set_item(k, s)?;
        }
        Ok(d)
    }

    #[getter]
    fn time(&self) -> u64 {
        self.inner.memory().time()
    }
    #[getter]
    fn read_key(&self) -> Option<Vec<i64>> {
        self.inner.read_key().cloned()
    }
    #[getter]
    fn awaiting_commit(&self) -> bool {
        self.inner.awaiting_commit()
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySlotTables>()?;
    m.add_class::<PySlotSession>()?;
    Ok(())
}

/// An identity policy (C3) from its Python form: a dict with the checkpoint form's keys
/// (`lexical`, `introduced`, `introduced_beside`, `max_candidates`, `max_assignments`), read through the one JSON parser.
pub(crate) fn identity_policy(v: &Bound<'_, PyAny>) -> PyResult<b::compose::IdentityPolicy> {
    let json = v.py().import("json")?.call_method1("dumps", (v,))?;
    let value: serde_json::Value = serde_json::from_str(json.extract::<&str>()?).map_err(err)?;
    b::compose::identity_from_json(&value).map_err(err)
}
