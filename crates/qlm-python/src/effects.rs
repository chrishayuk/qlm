//! Bindings for effects: `qlm_program::effect` (`Effect`: the contract, content id, JSON, evaluation),
//! `qlm_block::effects` (`apply_effect`, `observe`, `current_state`, `versions` over a `Graph`) and
//! `qlm_synth::effect` (`acquire_effect`, through the one JSON request path, `run_request` with `effect`).
//!
//! Nothing is evaluated here: every program runs through `qlm_program::exec` inside the engine. Every bound is
//! an argument (region budgets, versions per entity, ALU limits, store size, work); none has a default. A
//! refusal raises `EffectRefusal` (a `ValueError`) whose `kind` names it; `apply_effect` leaves the graph
//! unchanged when it refuses.
//!
//! Terms cross in the JSON form of acquisition results (`qlm_synth::effect::json`): `"n"`, `"r<i>"` (role
//! `i`) or `[OP, TERM, TERM]`.

use crate::graph::PyGraph;
use crate::graph_state::{provenance, state_err};
use crate::{from_py_json, to_py_json};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use qlm_alu::{Alu, BigInt, Limits};
use qlm_block::effects::{self as fx, EffectCapability, EffectTypes};
use qlm_block::state::NodeId;
use qlm_block::state::StateBudgets;
use qlm_program::capability::Library;
use qlm_program::effect::{self as pe, json as ej, Effect, Update, MAX_ROLES};
use qlm_program::exec::Work;
use qlm_program::graph::StepBound;
use qlm_synth::effect::json::term_from_json;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// How deeply a term given from Python may nest (a parse guard; effect terms are small).
const MAX_TERM_DEPTH: usize = 64;

pyo3::create_exception!(
    qlm,
    EffectRefusal,
    PyValueError,
    "An effect that was not applied or evaluated: `kind` names why (bindings, unread, no_number, negative, \
     not_integer, range, versions, budget, malformed, failed, state), `role` the role concerned (None: the query or \
     none), `read` the state an unread role had (absent, unknown). A refused application wrote nothing."
);

fn refusal(kind: &str, role: Option<usize>, read: Option<&str>, detail: String) -> PyErr {
    let err = EffectRefusal::new_err(format!("{kind}: {detail}"));
    Python::attach(|py| {
        let v = err.value(py);
        let set = || -> PyResult<()> {
            v.setattr("kind", kind)?;
            v.setattr("role", role)?;
            v.setattr("read", read)?;
            Ok(())
        };
        set().map(|()| err.clone_ref(py)).unwrap_or_else(|e| e)
    })
}

fn state_name(s: fx::State) -> &'static str {
    match s {
        fx::State::Absent => "absent",
        fx::State::Unknown => "unknown",
        fx::State::Value(_) => "value",
    }
}

fn apply_refusal(r: fx::Refusal) -> PyErr {
    match r {
        fx::Refusal::Bindings(m) => refusal("bindings", None, None, m.to_string()),
        fx::Refusal::Unread { role, read } => refusal(
            "unread",
            Some(role),
            Some(state_name(read)),
            format!("role {role} read, and its state is {}", state_name(read)),
        ),
        fx::Refusal::Negative { role } => {
            refusal("negative", role, None, "a count below zero".into())
        }
        fx::Refusal::NotInteger { role } => {
            refusal("not_integer", role, None, "not an integer".into())
        }
        fx::Refusal::Range { role } => {
            refusal("range", role, None, "an integer beyond 64 bits".into())
        }
        fx::Refusal::Versions { role } => {
            refusal("versions", Some(role), None, "max_versions reached".into())
        }
        fx::Refusal::Budget(e) => refusal("budget", None, None, format!("{e:?}")),
        fx::Refusal::Effect(e) => evaluate_refusal(e),
        fx::Refusal::State(e) => refusal("state", None, None, state_err(e).to_string()),
        fx::Refusal::Write(e) => refusal("write", None, None, e.to_string()),
        fx::Refusal::Mode(m) => refusal(
            "mode",
            None,
            None,
            format!("an effect is not labelled {:?}", m.name()),
        ),
        fx::Refusal::Identity => refusal(
            "identity",
            None,
            None,
            "an id that is not the effect's content id".into(),
        ),
    }
}

fn evaluate_refusal(r: pe::Refusal) -> PyErr {
    match r {
        pe::Refusal::Malformed(e) => refusal("malformed", None, None, format!("{e:?}")),
        pe::Refusal::Unread { role } => refusal(
            "unread",
            Some(role),
            None,
            format!("role {role} has no value"),
        ),
        pe::Refusal::NoNumber => refusal("no_number", None, None, "the event has no number".into()),
        pe::Refusal::Negative { role } => {
            refusal("negative", role, None, "a count below zero".into())
        }
        pe::Refusal::NotInteger { role } => {
            refusal("not_integer", role, None, "not an integer".into())
        }
        pe::Refusal::Budget(e) => refusal("budget", None, None, format!("{e:?}")),
        pe::Refusal::Failed(e) => refusal("failed", None, None, format!("{e:?}")),
    }
}

fn steps_of(steps: &Bound<'_, PyDict>) -> PyResult<StepBound> {
    let get = |k: &str| -> PyResult<u64> {
        steps
            .get_item(k)?
            .ok_or_else(|| PyValueError::new_err(format!("`steps` needs `{k}`")))?
            .extract()
    };
    if steps.len() != 3 {
        return Err(PyValueError::new_err("`steps` is {base, per_unit, max}"));
    }
    Ok(StepBound {
        base: get("base")?,
        per_unit: get("per_unit")?,
        max: get("max")?,
    })
}

fn alu(result_bits: u64, work_bits: u64) -> PyResult<Alu> {
    let limits = Limits::bounded(result_bits, work_bits);
    qlm_synth::task::check_limits(limits)
        .map_err(|e| PyValueError::new_err(format!("`result_bits`, `work_bits`: {e:?}")))?;
    Ok(Alu::new(limits))
}

/// An effect: per role `keep`, `unknown` or a program over `(n, role values...)`, or a read-only query
/// (`qlm_program::effect`). Its programs are capabilities; `id` is its content identity.
///
/// `origin` is how this object was obtained: "acquired" for the effect `acquire_effect` returns, "supplied" for
/// one built by `from_terms` or loaded by `from_json`. A document cannot prove that its effect was acquired, so a
/// loaded effect is always "supplied", whatever the document says. Only an "acquired" effect may be applied with
/// `mode="acquired"`. Equality and hashing are by content identity alone.
#[pyclass(name = "Effect", module = "qlm", frozen, skip_from_py_object)]
pub(crate) struct PyEffect {
    pub(crate) effect: Effect,
    id: String,
    pub(crate) acquired: bool,
}

impl PyEffect {
    fn new(effect: Effect, acquired: bool) -> PyResult<Self> {
        let id = (effect.id())
            .map_err(|e| PyValueError::new_err(format!("effect: {e:?}")))?
            .to_string();
        Ok(PyEffect {
            effect,
            id,
            acquired,
        })
    }
}

#[pymethods]
impl PyEffect {
    /// The effect of `arity` roles with `updates` (per role "keep", "unknown" or a TERM), or a query (`query`:
    /// a TERM; then `updates` is None and every role is kept). Each TERM compiles to a program in the term
    /// stage's layout with step allowance `steps` ({base, per_unit, max}).
    #[staticmethod]
    #[pyo3(signature = (arity, updates=None, query=None, *, steps))]
    fn from_terms(
        py: Python<'_>,
        arity: usize,
        updates: Option<Vec<Bound<'_, PyAny>>>,
        query: Option<Bound<'_, PyAny>>,
        steps: &Bound<'_, PyDict>,
    ) -> PyResult<Self> {
        let steps = steps_of(steps)?;
        let compile = |t: &Bound<'_, PyAny>| -> PyResult<_> {
            let term = term_from_json(&from_py_json(py, t)?, MAX_TERM_DEPTH)
                .map_err(PyValueError::new_err)?;
            (term.compile(arity, steps)).map_err(|e| PyValueError::new_err(format!("term: {e:?}")))
        };
        let effect = match (updates, query) {
            (None, Some(q)) => Effect {
                arity,
                updates: vec![Update::Keep; arity],
                query: Some(compile(&q)?),
            },
            (Some(us), None) => Effect {
                arity,
                updates: (us.iter())
                    .map(|u| match u.extract::<String>().ok().as_deref() {
                        Some("keep") => Ok(Update::Keep),
                        Some("unknown") => Ok(Update::Unknown),
                        _ => compile(u).map(Update::Set),
                    })
                    .collect::<PyResult<_>>()?,
                query: None,
            },
            _ => return Err(PyValueError::new_err("give `updates` or `query`, not both")),
        };
        Self::new(effect, false)
    }

    /// The effect a document describes: `{"effect": EFFECT, "capabilities": {ID: ...}}` (what `to_json` writes,
    /// and what `acquire_effect`'s JSON holds). Other keys are ignored; the effect is checked whole.
    #[staticmethod]
    fn from_json(py: Python<'_>, document: &Bound<'_, PyAny>) -> PyResult<Self> {
        let v = from_py_json(py, document)?;
        let e = v
            .get("effect")
            .ok_or_else(|| PyValueError::new_err("a document with `effect`"))?;
        let library = qlm_synth::json::capabilities(&v).map_err(PyValueError::new_err)?;
        Self::new(
            ej::effect_from_json(e, &library).map_err(PyValueError::new_err)?,
            false,
        )
    }

    /// `{"effect": EFFECT, "capabilities": {ID: ...}}`: the effect, its programs by capability id.
    fn to_json(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let mut library = Library::new();
        let err = |e| PyValueError::new_err(format!("{e:?}"));
        self.effect.insert_into(&mut library).map_err(err)?;
        let doc = serde_json::json!({
            "effect": ej::effect_json(&self.effect).map_err(err)?,
            "capabilities": qlm_synth::json::capabilities_json(&library).map_err(PyValueError::new_err)?,
        });
        to_py_json(py, &doc)
    }

    /// The content identity (64 hex digits).
    #[getter]
    fn id(&self) -> &str {
        &self.id
    }

    /// "acquired" (returned by `acquire_effect`) or "supplied" (built by `from_terms` or loaded by `from_json`).
    #[getter]
    fn origin(&self) -> &'static str {
        if self.acquired {
            "acquired"
        } else {
            "supplied"
        }
    }

    #[getter]
    fn arity(&self) -> usize {
        self.effect.arity
    }

    /// "update" or "query".
    #[getter]
    fn kind(&self) -> &'static str {
        if self.effect.query.is_some() {
            "query"
        } else {
            "update"
        }
    }

    /// The outcome on one snapshot (`Effect::evaluate_on`): `n` (None: the event has no number) and each role's
    /// value (None: absent or unknown). Returns `{"update": [per role "keep" | "unknown" | int]}` or
    /// `{"answer": int}`; raises `EffectRefusal`.
    #[pyo3(signature = (n, roles, *, result_bits, work_bits, store_bits, work))]
    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &self,
        py: Python<'_>,
        n: Option<i64>,
        roles: Vec<Option<i64>>,
        result_bits: u64,
        work_bits: u64,
        store_bits: u64,
        work: u64,
    ) -> PyResult<Py<PyAny>> {
        let roles: Vec<Option<BigInt>> = roles.into_iter().map(|r| r.map(BigInt::from)).collect();
        let n = n.map(BigInt::from);
        let out = self
            .effect
            .evaluate_on(
                n.as_ref(),
                &roles,
                &alu(result_bits, work_bits)?,
                store_bits,
                &mut Work::new(work),
            )
            .map_err(evaluate_refusal)?;
        let d = PyDict::new(py);
        match out {
            pe::Outcome::Answer(v) => d.set_item("answer", v)?,
            pe::Outcome::Update(ws) => {
                let l = PyList::empty(py);
                for w in ws {
                    match w {
                        pe::Written::Keep => l.append("keep")?,
                        pe::Written::Unknown => l.append("unknown")?,
                        pe::Written::Value(v) => l.append(v)?,
                    }
                }
                d.set_item("update", l)?;
            }
        }
        Ok(d.into_any().unbind())
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<PyEffect>()
            .is_ok_and(|o| o.get().id == self.id)
    }

    fn __hash__(&self) -> u64 {
        u64::from_str_radix(&self.id[..16], 16).unwrap_or(0)
    }

    fn __repr__(&self) -> String {
        format!(
            "Effect({}, arity={}, id={}…)",
            self.kind(),
            self.effect.arity,
            &self.id[..12]
        )
    }
}

/// One entity's state as read: `kind` is "absent" (nothing was ever said), "unknown" (a state with no value)
/// or "value" (then `value` is the count). Never conflated: absent and unknown are not zero.
#[pyclass(
    name = "EntityState",
    module = "qlm",
    frozen,
    eq,
    hash,
    skip_from_py_object
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PyEntityState {
    inner: fx::State,
}

#[pymethods]
impl PyEntityState {
    #[getter]
    fn kind(&self) -> &'static str {
        state_name(self.inner)
    }
    /// The count, or None (absent or unknown).
    #[getter]
    fn value(&self) -> Option<i64> {
        match self.inner {
            fx::State::Value(v) => Some(v),
            _ => None,
        }
    }
    fn __repr__(&self) -> String {
        match self.inner {
            fx::State::Value(v) => format!("EntityState(value={v})"),
            s => format!("EntityState({})", state_name(s)),
        }
    }
}

fn types(g: &mut PyGraph) -> PyResult<EffectTypes> {
    crate::graph_state::declare(&mut g.inner, |w| EffectTypes::declare_in(w, MAX_ROLES))
}

/// Records a state stated or given for `entity` (an entity node): `value` a count, or None for unknown. A new
/// version, never an overwrite; provenance `mode` / `op`; at most `max_versions` states per entity (beyond it,
/// `StateError`). Returns the state node.
#[pyfunction]
#[pyo3(signature = (graph, entity, value, *, mode, op, max_versions))]
fn observe(
    graph: &mut PyGraph,
    entity: NodeId,
    value: Option<i64>,
    mode: &str,
    op: &str,
    max_versions: usize,
) -> PyResult<NodeId> {
    let prov = provenance(mode, op, None)?;
    let t = types(graph)?;
    let state = value.map_or(fx::State::Unknown, fx::State::Value);
    fx::observe(&mut graph.inner, &t, entity, state, prov, max_versions).map_err(state_err)
}

/// The entity's current state (`EntityState`: absent, unknown or a value). A malformed chain raises
/// `StateError`.
#[pyfunction]
fn current_state(graph: &mut PyGraph, entity: NodeId) -> PyResult<PyEntityState> {
    let t = types(graph)?;
    let inner = fx::current_state(&graph.inner, &t, entity).map_err(state_err)?;
    Ok(PyEntityState { inner })
}

/// Every state node of the entity, oldest first (`version_of` followed back from the current one).
#[pyfunction]
fn versions(graph: &mut PyGraph, entity: NodeId) -> PyResult<Vec<NodeId>> {
    let t = types(graph)?;
    fx::versions(&graph.inner, &t, entity).map_err(state_err)
}

/// Applies `effect` to the entity nodes `bindings` (one per role, in role order) with the event's number `n`
/// (`qlm_block::effects::apply`): one pre-event snapshot, then, in a region bounded by `region_nodes` and
/// `region_edges`, an Event node (provenance: the effect's id and execution `mode`) with a new state version per
/// changed role, or for a query a Result node. Bounds: `max_versions` per entity, the ALU's `result_bits` /
/// `work_bits`, each program's `store_bits`, and `work` steps for all the event's programs.
/// `mode` is "supplied" or "acquired"; "acquired" only for an effect whose `origin` is "acquired" (ValueError
/// otherwise), and "verified" / "unverified-native" have no meaning for an effect (ValueError).
/// Returns `{"event": id, "states": [id | None per role]}` or `{"result": id, "value": int}`; raises
/// `EffectRefusal` (the graph unchanged).
#[pyfunction]
#[pyo3(signature = (graph, effect, bindings, n, *, mode, region_nodes, region_edges, max_versions,
                    result_bits, work_bits, store_bits, work))]
#[allow(clippy::too_many_arguments)]
fn apply_effect(
    py: Python<'_>,
    graph: &mut PyGraph,
    effect: &PyEffect,
    bindings: Vec<NodeId>,
    n: i64,
    mode: &str,
    region_nodes: usize,
    region_edges: usize,
    max_versions: usize,
    result_bits: u64,
    work_bits: u64,
    store_bits: u64,
    work: u64,
) -> PyResult<Py<PyAny>> {
    let mode = crate::modes::mode(mode)?;
    if mode == qlm_program::modes::Mode::Acquired && !effect.acquired {
        return Err(PyValueError::new_err(
            "mode \"acquired\" for an effect that `acquire_effect` did not return (origin \"supplied\")",
        ));
    }
    let cap = EffectCapability::new(effect.effect.clone(), mode)
        .map_err(|e| PyValueError::new_err(format!("effect: {e:?}")))?;
    let alu = alu(result_bits, work_bits)?;
    let bounds = fx::Bounds {
        region: StateBudgets {
            max_nodes: region_nodes,
            max_edges: region_edges,
            max_dense_values: 0,
        },
        max_versions,
        alu: &alu,
        store_bits,
        work,
    };
    let t = types(graph)?;
    let out = fx::apply(&mut graph.inner, &t, &cap, &bindings, n, bounds).map_err(apply_refusal)?;
    let d = PyDict::new(py);
    match out {
        fx::Applied::Event { event, states } => {
            d.set_item("event", event)?;
            d.set_item("states", states)?;
        }
        fx::Applied::Answer { result, value } => {
            d.set_item("result", result)?;
            d.set_item("value", value)?;
        }
    }
    Ok(d.into_any().unbind())
}

/// Acquires an effect from `examples` (`qlm_synth::effect`, through `run_request`). Each example is
/// `{"n": int | None, "before": [STATE, ...], "after": [STATE, ...]}` or `{..., "answer": int}`, a STATE a count,
/// None (unknown) or "absent", participants in order of mention. The plan and budgets are all required:
/// `ops` (ALU operation names), `max_size`, `max_terms`, `max_orientations`, `steps` ({base, per_unit, max}),
/// `store_bits`, `result_bits`, `work_bits`, `max_expansions`, `max_steps`; `time_limit_secs` (None: no
/// wall-clock limit) cancels. Returns the result as JSON (`found`, `status`, `kind`, `arity`, `hypotheses`,
/// `orientations`, `fitted`, `candidates`, `tested`, `expansions`, `steps`, `secs`, `capabilities`), with
/// `effect` an `Effect` (or None when none was found) and `effect_json` its JSON form. The GIL is released.
#[pyfunction]
#[pyo3(signature = (examples, *, ops, max_size, max_terms, max_orientations, steps, store_bits, result_bits,
                    work_bits, max_expansions, max_steps, time_limit_secs))]
#[allow(clippy::too_many_arguments)]
fn acquire_effect(
    py: Python<'_>,
    examples: &Bound<'_, PyAny>,
    ops: Vec<String>,
    max_size: u64,
    max_terms: u64,
    max_orientations: u64,
    steps: &Bound<'_, PyDict>,
    store_bits: u64,
    result_bits: u64,
    work_bits: u64,
    max_expansions: u64,
    max_steps: u64,
    time_limit_secs: Option<f64>,
) -> PyResult<Py<PyAny>> {
    let s = steps_of(steps)?;
    let mut req = serde_json::json!({
        "effect": {"ops": ops, "max_size": max_size, "max_terms": max_terms,
                   "max_orientations": max_orientations,
                   "steps": {"base": s.base, "per_unit": s.per_unit, "max": s.max},
                   "store_bits": store_bits, "result_bits": result_bits, "work_bits": work_bits},
        "budget": {"max_expansions": max_expansions, "max_steps": max_steps},
        "examples": from_py_json(py, examples)?,
    });
    if let Some(t) = time_limit_secs {
        req["time_limit_secs"] = serde_json::json!(t);
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let out = py
        .detach(|| qlm_synth::json::run_request(&req, cancel))
        .map_err(PyValueError::new_err)?;
    let effect = match out.get("effect") {
        Some(e) if !e.is_null() => {
            let library = qlm_synth::json::capabilities(&out).map_err(PyValueError::new_err)?;
            let effect = ej::effect_from_json(e, &library).map_err(PyValueError::new_err)?;
            Some(Py::new(py, PyEffect::new(effect, true)?)?)
        }
        _ => None,
    };
    let d = to_py_json(py, &out)?;
    let d = d.bind(py).cast::<PyDict>()?.clone();
    d.set_item("effect_json", d.get_item("effect")?)?;
    d.set_item("effect", effect)?;
    Ok(d.into_any().unbind())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEffect>()?;
    m.add_class::<PyEntityState>()?;
    m.add("EffectRefusal", m.py().get_type::<EffectRefusal>())?;
    m.add_function(wrap_pyfunction!(observe, m)?)?;
    m.add_function(wrap_pyfunction!(current_state, m)?)?;
    m.add_function(wrap_pyfunction!(versions, m)?)?;
    m.add_function(wrap_pyfunction!(apply_effect, m)?)?;
    m.add_function(wrap_pyfunction!(acquire_effect, m)?)?;
    Ok(())
}
