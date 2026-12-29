//! Conversions between the working graph's typed state (`qlm_block::state`) and Python, and the shared node identity
//! (`NodeRef`).
//!
//! Names cross as text: node kinds (`"quantity"`, `"result"`, ...), modes (`"observed"`, ...) and attribute or relation
//! types. Exact values cross as Python values: `bool`, `int` (any size), `fractions.Fraction` and `NodeRef`.

use num_traits::ToPrimitive;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyInt};
use qlm_alu::{NodeId as RefId, Value};
use qlm_block::state as g;

/// The longest decimal text of a Python number given to an edit or a lookup (an int's or a Fraction's). Wider than a
/// checkpoint reader's `MAX_DIGITS` (4096) on purpose: research scripts pass large exact values, and this only
/// guards against an unbounded parse.
const PY_VALUE_MAX_DIGITS: usize = 1 << 16;

const KINDS: [(&str, g::NodeKind); 12] = [
    ("token", g::NodeKind::Token),
    ("sentence", g::NodeKind::Sentence),
    ("entity", g::NodeKind::Entity),
    ("quantity", g::NodeKind::Quantity),
    ("collection", g::NodeKind::Collection),
    ("event", g::NodeKind::Event),
    ("result", g::NodeKind::Result),
    ("goal", g::NodeKind::Goal),
    ("capability", g::NodeKind::Capability),
    ("support", g::NodeKind::Support),
    ("form", g::NodeKind::Form),
    ("clause", g::NodeKind::Clause),
];

pub(crate) fn kind(s: &str) -> PyResult<g::NodeKind> {
    (KINDS.iter().find(|k| k.0 == s).map(|k| k.1)).ok_or_else(|| {
        let names: Vec<&str> = KINDS.iter().map(|k| k.0).collect();
        PyValueError::new_err(format!("unknown node kind {s:?} ({})", names.join(", ")))
    })
}

pub(crate) fn kind_name(k: g::NodeKind) -> &'static str {
    KINDS
        .iter()
        .find(|x| x.1 == k)
        .map(|x| x.0)
        .expect("every kind is named")
}

pub(crate) fn mode(s: &str) -> PyResult<g::Mode> {
    g::Mode::from_name(s).ok_or_else(|| {
        let names: Vec<&str> = g::Mode::ALL.iter().map(|m| m.name()).collect();
        PyValueError::new_err(format!("unknown mode {s:?} ({})", names.join(", ")))
    })
}

pub(crate) fn mode_name(m: g::Mode) -> &'static str {
    m.name()
}

pub(crate) fn model_ref_text(m: g::ModelRef) -> String {
    m.0.iter().map(|b| format!("{b:02x}")).collect()
}

/// A graph node as the computation crates see it (`Value::Ref`): the shared identity that
/// `Graph.node_ref` gives and `Graph.resolve` reads back.
#[pyclass(
    name = "NodeRef",
    module = "qlm",
    frozen,
    eq,
    hash,
    skip_from_py_object
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PyNodeRef {
    pub(crate) inner: RefId,
}

#[pymethods]
impl PyNodeRef {
    #[new]
    fn new(raw: u64) -> Self {
        PyNodeRef { inner: RefId(raw) }
    }
    /// The reference's raw number.
    #[getter]
    fn raw(&self) -> u64 {
        self.inner.0
    }
    fn __repr__(&self) -> String {
        format!("NodeRef({})", self.inner.0)
    }
}

/// A Python value as an exact value: bool, int, fractions.Fraction or NodeRef.
pub(crate) fn exact(v: &Bound<'_, PyAny>) -> PyResult<Value> {
    if let Ok(b) = v.cast::<PyBool>() {
        return Ok(Value::Bool(b.is_true()));
    }
    if let Ok(r) = v.cast::<PyNodeRef>() {
        return Ok(Value::Ref(r.get().inner));
    }
    let fraction = v.py().import("fractions")?.getattr("Fraction")?;
    if v.is_instance_of::<PyInt>() || v.is_instance(&fraction)? {
        let s: String = v.str()?.extract()?;
        return Value::parse_bounded(&s, PY_VALUE_MAX_DIGITS)
            .map_err(|e| PyValueError::new_err(e.to_string()));
    }
    Err(PyTypeError::new_err(format!(
        "an exact value is a bool, int, fractions.Fraction or NodeRef, not {}",
        v.get_type().name()?
    )))
}

/// An exact value as a Python value (an undetermined value is refused).
pub(crate) fn to_py(py: Python<'_>, v: &Value) -> PyResult<Py<PyAny>> {
    Ok(match v {
        Value::Bool(b) => PyBool::new(py, *b).to_owned().into_any().unbind(),
        Value::Int(i) => match i.to_i64() {
            Some(x) => x.into_pyobject(py)?.into_any().unbind(),
            None => py
                .import("builtins")?
                .getattr("int")?
                .call1((i.to_string(),))?
                .unbind(),
        },
        Value::Rat(_) => py
            .import("fractions")?
            .getattr("Fraction")?
            .call1((v.to_string(),))?
            .unbind(),
        Value::Ref(r) => Py::new(py, PyNodeRef { inner: *r })?.into_any(),
        Value::Unknown(_) => {
            return Err(PyValueError::new_err(format!(
                "an undetermined value ({v}) has no Python form"
            )))
        }
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyNodeRef>()?;
    Ok(())
}
