//! Labelled execution ([`qlm_program::modes`]): every call served by an allowed order of modes
//! (supplied, acquired, verified, unverified-native) or refused, and the account of calls by mode.
//!
//! `EXECUTION_MODES` names the modes, in the order of the report's counters; `step_allowance` is
//! the allowance a step contract gives a call. `ModeExecutor` wraps
//! one [`Executor`]: the caller declares its callables by name (the ALU primitive each IS, the
//! acquired program that computes it, an ALU primitive claimed without proof to compute the same),
//! the recorded proofs, the order of modes and every bound. Callables, proofs and the contract
//! cross as plain Python data (dicts and lists), in the form of the parity fixture exported by
//! q-lm `mid/export_rust_modes.py`. Nothing is decided here: refusals, memoisation and the
//! counters are the executor's.

use crate::{from_py_json, to_py_json};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_alu::{Alu, AluOp, BigInt, Limits, Value};
use qlm_program::exec::Work;
use qlm_program::graph::StepBound;
use qlm_program::modes::{
    Bound as Domain, Callable, Counts, Executor, Mode, ModeError, Proof, Setup,
};
use serde_json::{json, Value as Json};
use std::collections::BTreeMap;

const REFUSED: &str = "refused";

fn mode_error(e: ModeError) -> PyErr {
    PyValueError::new_err(match e {
        ModeError::NoModes => "no mode is allowed".to_string(),
        ModeError::Repeated(m) => format!("mode {:?} is named twice", m.name()),
        ModeError::NoProofs => "`verified` is allowed and no proof is registered".to_string(),
        ModeError::NoNative => {
            "`unverified-native` is allowed and no callable names a native primitive".to_string()
        }
        ModeError::Library(e) => format!("a callable's program is not in the library: {e:?}"),
        ModeError::NoCallable(i) => format!("no callable number {i}"),
        ModeError::SuppliedAndAcquired(i) => {
            format!("callable number {i} is both supplied and acquired (one or the other)")
        }
        ModeError::Work => "the work limit is spent (nothing was counted)".to_string(),
        ModeError::Primitive { op, cause } => {
            format!(
                "primitive {}: its program could not be built: {cause}",
                op.name()
            )
        }
        ModeError::NoProgramForm(op) => format!(
            "primitive {} has no program form (only binary operations are executed)",
            op.name()
        ),
    })
}

pub(crate) fn mode(s: &str) -> PyResult<Mode> {
    Mode::from_name(s).ok_or_else(|| {
        let names: Vec<&str> = Mode::ALL.iter().map(|m| m.name()).collect();
        PyValueError::new_err(format!("unknown mode {s:?} ({})", names.join(", ")))
    })
}

/// An optional ALU primitive by name (`null`: none).
fn alu_op(v: &Json, what: &str) -> PyResult<Option<AluOp>> {
    match v {
        Json::Null => Ok(None),
        Json::String(s) => (s.parse().map(Some))
            .map_err(|_| PyValueError::new_err(format!("{what}: unknown ALU operation {s:?}"))),
        _ => Err(PyValueError::new_err(format!("{what}: a name or None"))),
    }
}

fn field<'a>(v: &'a Json, key: &str, what: &str) -> PyResult<&'a Json> {
    (v.as_object().and_then(|o| o.get(key)))
        .ok_or_else(|| PyValueError::new_err(format!("{what}: missing `{key}`")))
}

fn int_or_none(v: &Json, what: &str) -> PyResult<Option<BigInt>> {
    match v {
        Json::Null => Ok(None),
        Json::Number(n) => (n.as_i64().map(|i| Some(BigInt::from(i))))
            .ok_or_else(|| PyValueError::new_err(format!("{what}: an integer"))),
        _ => Err(PyValueError::new_err(format!("{what}: an integer or None"))),
    }
}

/// `[{"name", "supplied", "acquired", "native"}, ...]` -> names and callables.
fn callables(v: &Json) -> PyResult<(Vec<String>, Vec<Callable>)> {
    let list = (v.as_array()).ok_or_else(|| PyValueError::new_err("callables: a list"))?;
    let (mut names, mut out) = (Vec::new(), Vec::new());
    for c in list {
        let name = (field(c, "name", "a callable")?.as_str())
            .ok_or_else(|| PyValueError::new_err("a callable's name: a string"))?;
        if names.iter().any(|n| n == name) {
            return Err(PyValueError::new_err(format!(
                "callable {name:?} is declared twice"
            )));
        }
        let acquired = match field(c, "acquired", name)? {
            Json::Null => None,
            Json::String(s) => Some(crate::call::id(s)?),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "{name}: `acquired` an id or None"
                )))
            }
        };
        out.push(Callable {
            supplied: alu_op(field(c, "supplied", name)?, name)?,
            acquired,
            native: alu_op(field(c, "native", name)?, name)?,
        });
        names.push(name.to_string());
    }
    Ok((names, out))
}

/// `[{"id", "native", "domain": [{"min", "max"}, ...], "source"}, ...]` -> proofs by identity.
fn proofs(v: &Json) -> PyResult<BTreeMap<qlm_program::capability::Id, Proof>> {
    let list = (v.as_array()).ok_or_else(|| PyValueError::new_err("proofs: a list"))?;
    let mut out = BTreeMap::new();
    for p in list {
        let id = (field(p, "id", "a proof")?.as_str())
            .ok_or_else(|| PyValueError::new_err("a proof's id: a string"))?;
        let native = alu_op(field(p, "native", "a proof")?, "a proof")?
            .ok_or_else(|| PyValueError::new_err("a proof names its native primitive"))?;
        let domain = (field(p, "domain", "a proof")?.as_array())
            .ok_or_else(|| PyValueError::new_err("a proof's domain: a list"))?
            .iter()
            .map(|b| {
                Ok(Domain {
                    min: int_or_none(field(b, "min", "a bound")?, "a bound's min")?,
                    max: int_or_none(field(b, "max", "a bound")?, "a bound's max")?,
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let source = (field(p, "source", "a proof")?.as_str())
            .ok_or_else(|| PyValueError::new_err("a proof's source: a string"))?
            .to_string();
        let proof = Proof {
            native,
            domain,
            source,
        };
        if out.insert(crate::call::id(id)?, proof).is_some() {
            return Err(PyValueError::new_err(format!(
                "two proofs for capability {id}"
            )));
        }
    }
    Ok(out)
}

/// `{"base", "per_unit", "max"}` -> a step contract.
fn step_bound(v: &Json) -> PyResult<StepBound> {
    let n = |k: &str| {
        (field(v, k, "a contract")?.as_u64())
            .ok_or_else(|| PyValueError::new_err(format!("a contract's `{k}`: a natural number")))
    };
    Ok(StepBound {
        base: n("base")?,
        per_unit: n("per_unit")?,
        max: n("max")?,
    })
}

fn counts(c: &Counts) -> Json {
    let mut o = serde_json::Map::new();
    for m in Mode::ALL {
        o.insert(m.name().into(), json!(c.of(m)));
    }
    o.insert(REFUSED.into(), json!(c.refused));
    Json::Object(o)
}

fn value_to_py(py: Python<'_>, v: &Value) -> PyResult<Py<PyAny>> {
    match v {
        Value::Int(i) => Ok(i.into_pyobject(py)?.into_any().unbind()),
        Value::Bool(b) => Ok(b.into_pyobject(py)?.to_owned().into_any().unbind()),
        other => Err(PyValueError::new_err(format!(
            "a result that is neither an integer nor a truth value: {other:?}"
        ))),
    }
}

fn values_to_py(py: Python<'_>, vs: Option<Vec<Value>>) -> PyResult<Option<Vec<Py<PyAny>>>> {
    vs.map(|vs| vs.iter().map(|v| value_to_py(py, v)).collect())
        .transpose()
}

fn mode_name(m: Option<Mode>) -> &'static str {
    m.map_or(REFUSED, Mode::name)
}

/// Serves calls by the allowed modes in order and keeps the account.
///
/// `ModeExecutor(capabilities, callables, order, *, proofs, contract, result_bits, work_bits,
/// store_bits)`:
/// - `capabilities`: a `Library`, or a dict of capability id -> library entry (the
///   `"capabilities"` form of `qlm-synth`'s JSON: `frame`, `nodes`, `dependencies`, `interface`);
/// - `callables`: a list of `{"name", "supplied", "acquired", "native"}` (ALU operation names,
///   a capability id, or None), names distinct;
/// - `order`: the modes to try, in turn (names from `EXECUTION_MODES`, none twice);
/// - `proofs`: a list of `{"id", "native", "domain": [{"min", "max"}, ...], "source"}` (the
///   caller's claim, carried as data, not checked; required, may be empty);
/// - `contract`: `{"base", "per_unit", "max"}` replacing each called program's own step contract,
///   or None for its own (required);
/// - `result_bits`, `work_bits` bound the ALU and `store_bits` the store of each acquired call.
///
/// Operations that declare reading memory are not served as acquired (no memory is given).
/// Raises ValueError for malformed declarations and for the executor's refusals to be made
/// (no mode, a repeated mode, `verified` with no proof, `unverified-native` with no native
/// primitive, a program not in the library).
#[pyclass(name = "ModeExecutor", module = "qlm", unsendable)]
struct PyModeExecutor {
    inner: Executor,
    names: Vec<String>,
}

#[pymethods]
impl PyModeExecutor {
    #[new]
    #[pyo3(signature = (capabilities, callables, order, *, proofs, contract, result_bits, work_bits, store_bits))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        capabilities: &Bound<'_, PyAny>,
        callables: &Bound<'_, PyAny>,
        order: Vec<String>,
        proofs: &Bound<'_, PyAny>,
        contract: Option<&Bound<'_, PyAny>>,
        result_bits: u64,
        work_bits: u64,
        store_bits: u64,
    ) -> PyResult<Self> {
        let library = match capabilities.cast::<crate::call::PyLibrary>() {
            Ok(l) => l.borrow().library().clone(),
            Err(_) => {
                let doc = json!({ "capabilities": from_py_json(py, capabilities)? });
                qlm_synth::json::capabilities(&doc).map_err(PyValueError::new_err)?
            }
        };
        let (names, callables) = self::callables(&from_py_json(py, callables)?)?;
        let order = (order.iter().map(|s| mode(s))).collect::<PyResult<Vec<_>>>()?;
        let proofs = self::proofs(&from_py_json(py, proofs)?)?;
        let contract = match contract {
            None => None,
            Some(c) => Some(step_bound(&from_py_json(py, c)?)?),
        };
        let inner = Executor::new(Setup {
            library: &library,
            callables,
            proofs,
            order: &order,
            contract,
            alu: Alu::new(Limits::bounded(result_bits, work_bits)),
            bits: store_bits,
            memory: None,
        })
        .map_err(mode_error)?;
        Ok(PyModeExecutor { inner, names })
    }

    /// The callables' names, in declaration order.
    fn names(&self) -> Vec<String> {
        self.names.clone()
    }

    /// The modes allowed, in the order tried.
    fn order(&self) -> Vec<&'static str> {
        self.inner.order().iter().map(|m| m.name()).collect()
    }

    /// Calls `name` on integer `args`; `work` bounds the steps of acquired programs for this call
    /// (nested calls included). Returns `(mode, values)`: the mode that served it (a name from
    /// `EXECUTION_MODES`) and every result in declared order, or `("refused", None)`. A repeated
    /// call is counted and not re-executed. Raises ValueError for an unknown name or a spent
    /// `work` (the call then leaves no trace in the account).
    fn call(
        &mut self,
        py: Python<'_>,
        name: &str,
        args: Vec<BigInt>,
        work: u64,
    ) -> PyResult<(&'static str, Option<Vec<Py<PyAny>>>)> {
        let callable = (self.names.iter().position(|n| n == name))
            .ok_or_else(|| PyValueError::new_err(format!("no callable named {name:?}")))?;
        let args: Vec<Value> = args.into_iter().map(Value::Int).collect();
        let mut w = Work::new(work);
        let served = (self.inner.call(callable, &args, &mut w)).map_err(mode_error)?;
        Ok((mode_name(served.mode), values_to_py(py, served.values())?))
    }

    /// The account: `calls` (every call, repeats included) and `distinct` (distinct (callable,
    /// arguments)), each a dict of mode name -> count with `"refused"`, all keys present;
    /// `acquired_steps` (steps executed by acquired programs, failed attempts included up to their
    /// allowance), `acquired_max_steps` (the most one successful acquired call took) and
    /// `distinct_beyond_own_contract` (distinct acquired calls that needed more than the
    /// operation's own contract).
    fn report(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let r = self.inner.report();
        to_py_json(
            py,
            &json!({
                "calls": counts(&r.calls),
                "distinct": counts(&r.distinct),
                "acquired_steps": r.acquired_steps,
                "acquired_max_steps": r.acquired_max_steps,
                "distinct_beyond_own_contract": r.distinct_beyond_own_contract,
            }),
        )
    }

    /// Every distinct call so far, in order of first call: `(name, args, mode, values,
    /// beyond_own_contract)`.
    #[allow(clippy::type_complexity)]
    fn served(
        &self,
        py: Python<'_>,
    ) -> PyResult<
        Vec<(
            String,
            Vec<Py<PyAny>>,
            &'static str,
            Option<Vec<Py<PyAny>>>,
            bool,
        )>,
    > {
        (self.inner.served())
            .map(|(c, args, s)| {
                let args = (args.iter().map(|a| value_to_py(py, a))).collect::<PyResult<_>>()?;
                Ok((
                    self.names[c].clone(),
                    args,
                    mode_name(s.mode),
                    values_to_py(py, s.values())?,
                    s.beyond_own_contract,
                ))
            })
            .collect()
    }

    /// Re-executes the first `limit` distinct substituted calls (verified or unverified-native)
    /// by their acquired programs under the contract `wide` (`{"base", "per_unit", "max"}`), with
    /// `work` bounding all their steps together. Returns `(checked, disagreeing)`: the positions
    /// in `served()` of the calls whose program gave another value or none (a substituted call
    /// with no acquired program disagrees). Raises ValueError when `work` is spent.
    fn audit(
        &self,
        py: Python<'_>,
        limit: usize,
        wide: &Bound<'_, PyAny>,
        work: u64,
    ) -> PyResult<(usize, Vec<usize>)> {
        let wide = step_bound(&from_py_json(py, wide)?)?;
        let mut w = Work::new(work);
        (self.inner.audit(limit, wide, &mut w)).map_err(mode_error)
    }

    fn __len__(&self) -> usize {
        self.names.len()
    }
}

/// The step allowance a contract (`{"base", "per_unit", "max"}`) gives a call on integer `args`:
/// `min(base + per_unit * sum(|a|), max)`, saturating (the executor's own rule).
#[pyfunction]
fn step_allowance(py: Python<'_>, contract: &Bound<'_, PyAny>, args: Vec<BigInt>) -> PyResult<u64> {
    let steps = step_bound(&from_py_json(py, contract)?)?;
    let args: Vec<Value> = args.into_iter().map(Value::Int).collect();
    Ok(qlm_program::exec::contract_allowance(steps, &args))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let names: Vec<&str> = Mode::ALL.iter().map(|m| m.name()).collect();
    m.add("EXECUTION_MODES", pyo3::types::PyTuple::new(m.py(), names)?)?;
    m.add_class::<PyModeExecutor>()?;
    m.add_function(wrap_pyfunction!(step_allowance, m)?)?;
    Ok(())
}
