//! Bindings for the working graph's typed state (`qlm_block::state`): nodes of any kind, exact
//! attributes, typed edges, provenance, budgets and the shared node identity (`NodeRef`).
//!
//! Names cross as text: node kinds (`"quantity"`, `"result"`, ...), modes (`"observed"`, ...) and
//! attribute / relation types (any name; interned in the graph on first write, so reads of a name never
//! written find nothing). Exact values cross as Python values: `bool`, `int` (any size),
//! `fractions.Fraction` and `NodeRef`. A refused write raises `StateError` (a `ValueError`) naming
//! the reason; nothing is clamped or guessed. The `Graph` methods themselves are in `graph.rs` (one
//! `#[pymethods]` block per class); the conversions they use are here.

use crate::graph::PyGraph;
use num_traits::ToPrimitive;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyInt};
use qlm_alu::{NodeId as RefId, Value};
use qlm_block::state as g;
use qlm_block::state::TypeId;

/// The longest decimal text of a Python number written to the graph (an int's or a Fraction's). Wider than a
/// checkpoint reader's `MAX_DIGITS` (4096) on purpose: research scripts write large exact values directly, and this only
/// guards against an unbounded parse.
const PY_VALUE_MAX_DIGITS: usize = 1 << 16;

pyo3::create_exception!(
    qlm,
    StateError,
    PyValueError,
    "A typed-state operation the working graph refused (no budgets set, a budget reached, no such node, a weight that is not finite)."
);

pub(crate) fn state_err(e: g::StateError) -> PyErr {
    StateError::new_err(match e {
        g::StateError::NoBudgets => {
            "no state budgets: call set_state_budgets before any typed write".to_string()
        }
        g::StateError::Budget(b) => format!("budget: {b}"),
        g::StateError::NoNode(n) => format!("no node {n}"),
        g::StateError::OccurrenceNotPrepared => "occurrence relation needs preparation".to_string(),
        g::StateError::Weight => "a weight or value that is not finite".to_string(),
        g::StateError::Malformed(m) => format!("malformed: {m}"),
    })
}

/// A write list the write contract refused (nothing of it was written), as the typed-state exception.
pub(crate) fn write_err(e: qlm_block::cycle::WriteRefusal) -> PyErr {
    match e {
        qlm_block::cycle::WriteRefusal::State(e) => state_err(e),
        e => StateError::new_err(e.to_string()),
    }
}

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

/// A model-graph object's identity from its 64 hex digits (a capability id's text).
pub(crate) fn model_ref(s: &str) -> PyResult<g::ModelRef> {
    let id: qlm_program::capability::Id = s.parse().map_err(|e| {
        PyValueError::new_err(format!("not a model reference (64 hex digits): {e:?}"))
    })?;
    Ok(g::ModelRef(id.bytes()))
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

/// A namespace can be almost full even before the first engine-defined name.
/// One journal entry at most per distinct id. Keep the declaration atomic.
pub(crate) fn declare<T>(
    graph: &mut g::Graph,
    f: impl FnOnce(&mut g::TypedWrite<'_>) -> Result<T, g::StateError>,
) -> PyResult<T> {
    graph
        .try_typed(
            u64::from(TypeId::MAX) + 1,
            &mut g::WriteWork::default(),
            |mut writer| f(&mut writer),
        )
        .map_err(state_err)
}

impl PyGraph {
    /// The id of a type name, interning it (writes). Refused when the name is new and every id is taken.
    pub(crate) fn tid(&mut self, name: &str) -> PyResult<TypeId> {
        let id = self.inner.types.try_id(name);
        id.ok_or_else(|| state_err(g::StateError::Budget("type names")))
    }
    /// The id of a type name if it was ever used (reads: an unknown name holds nothing).
    pub(crate) fn known(&self, name: &str) -> Option<TypeId> {
        self.inner.types.get(name)
    }
}

pub(crate) fn provenance(mode: &str, op: &str, by: Option<&str>) -> PyResult<g::Provenance> {
    Ok(g::Provenance {
        mode: self::mode(mode)?,
        by: by.map(model_ref).transpose()?,
        op: op.to_string(),
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyNodeRef>()?;
    m.add("StateError", m.py().get_type::<StateError>())?;
    Ok(())
}
