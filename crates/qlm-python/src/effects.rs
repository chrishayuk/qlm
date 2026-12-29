//! Bindings for effects: `qlm_program::effect` (`Effect`: the contract, content id, JSON, evaluation) and
//! `qlm_synth::effect` (`acquire_effect`, through the one JSON request path, `run_request` with `effect`). Effects are
//! applied to the working graph in Rust alone.
//!
//! Nothing is evaluated here: every program runs through `qlm_program::exec` inside the engine. Every bound is
//! an argument (ALU limits, store size, work); none has a default. A refused evaluation raises `EffectRefusal` (a
//! `ValueError`) whose `kind` names it.
//!
//! Terms cross in the JSON form of acquisition results (`qlm_synth::effect::json`): `"n"`, `"r<i>"` (role
//! `i`) or `[OP, TERM, TERM]`.

use crate::{from_py_json, to_py_json};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use qlm_alu::{Alu, BigInt, Limits};
use qlm_program::capability::Library;
use qlm_program::effect::{self as pe, json as ej, Effect, Update};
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
    "An effect that was not evaluated: `kind` names why (unread, no_number, negative, not_integer, budget, malformed, \
     failed), `role` the role concerned (None: the query or none)."
);

fn refusal(kind: &str, role: Option<usize>, detail: String) -> PyErr {
    let err = EffectRefusal::new_err(format!("{kind}: {detail}"));
    Python::attach(|py| {
        let v = err.value(py);
        let set = || -> PyResult<()> {
            v.setattr("kind", kind)?;
            v.setattr("role", role)?;
            Ok(())
        };
        set().map(|()| err.clone_ref(py)).unwrap_or_else(|e| e)
    })
}

fn evaluate_refusal(r: pe::Refusal) -> PyErr {
    match r {
        pe::Refusal::Malformed(e) => refusal("malformed", None, format!("{e:?}")),
        pe::Refusal::Unread { role } => {
            refusal("unread", Some(role), format!("role {role} has no value"))
        }
        pe::Refusal::NoNumber => refusal("no_number", None, "the event has no number".into()),
        pe::Refusal::Negative { role } => refusal("negative", role, "a count below zero".into()),
        pe::Refusal::NotInteger { role } => refusal("not_integer", role, "not an integer".into()),
        pe::Refusal::Budget(e) => refusal("budget", None, format!("{e:?}")),
        pe::Refusal::Failed(e) => refusal("failed", None, format!("{e:?}")),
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
/// loaded effect is always "supplied", whatever the document says.  Equality and hashing are by content identity alone.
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
    m.add("EffectRefusal", m.py().get_type::<EffectRefusal>())?;
    m.add_function(wrap_pyfunction!(acquire_effect, m)?)?;
    Ok(())
}
