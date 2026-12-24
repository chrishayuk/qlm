//! Immutable slot parameters and learned tables for section writers.
use crate::args::err;
use numpy::PyReadonlyArray1;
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
            gate: b::slots::Columns {
                n,
                hit,
                lam: lam.unwrap_or_default(),
            },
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

/// Slot parameters for a checkpoint. Session limits and identity rules
/// come from the composition, never from the parameter writer.
#[pyclass(name = "SlotData", module = "qlm", frozen)]
pub struct PySlotData {
    pub(crate) config: b::SlotConfig,
    pub(crate) end: u32,
    pub(crate) tables: Option<b::ReadTables>,
}

#[pymethods]
impl PySlotData {
    #[new]
    #[pyo3(signature = (slot_of, value, addressable, end, *, recency, rho, carry, consume, tables=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        slot_of: PyReadonlyArray1<'_, i64>,
        value: PyReadonlyArray1<'_, bool>,
        addressable: PyReadonlyArray1<'_, bool>,
        end: i64,
        recency: f64,
        rho: f64,
        carry: bool,
        consume: bool,
        tables: Option<PyRef<'_, PySlotTables>>,
    ) -> PyResult<Self> {
        let config = b::SlotConfig {
            slot_of: toks(slot_of.as_slice().map_err(err)?, "slot_of")?,
            value: value.as_slice().map_err(err)?.to_vec(),
            addressable: addressable.as_slice().map_err(err)?.to_vec(),
            recency,
            rho,
            carry,
            consume,
        };
        config.check().map_err(err)?;
        let end = tok(end, "end")?;
        if end as usize >= config.slot_of.len() {
            return Err(err("end token outside the vocabulary"));
        }
        let tables = tables.map(|t| t.inner.clone());
        if let Some(t) = &tables {
            t.check().map_err(err)?;
        }
        Ok(Self {
            config,
            end,
            tables,
        })
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySlotTables>()?;
    m.add_class::<PySlotData>()?;
    Ok(())
}
