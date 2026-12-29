//! Calling an acquired library operation: the minimal bridge between a language model's contextual
//! state and a capability library (address, bind, execute, return; addressing and binding are the
//! caller's).
//!
//! `call_operation(entry, args, work)` executes the operation's program graph exactly
//! ([`qlm_program::exec::call`]) on integer arguments bound to its input registers, and returns its
//! results in declared output order with the steps used. Nothing is learned or chosen here: the
//! operation is data (a promoted library entry, the JSON form of `qlm-synth` requests), and a
//! failed or over-budget call is an error, never a guess.
//!
//! `Library` is the content-addressed store of such operations ([`qlm_program::capability::Library`]):
//! an entry added is stored under its identity (`capability_id`: the SHA-256 of its canonical form)
//! and called by that id.
//!
//! An operation that reads memory (`"memory": "read_only"` or `"window"` in its interface) is given
//! a caller memory: `memory = [ints]`, the cells at addresses `0..`, and for a window reader
//! `window = (base, stride, len)`, the cells `base + stride * i` it reads at address `i`
//! ([`qlm_program::exec::caller_memory`], bounded by `store_bits`). It is read, never written.
//! Without one such an operation is refused (`NoMemory`), as it always was.

use num_traits::ToPrimitive;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_alu::{Alu, BigInt, Limits, Value};
use qlm_program::capability::{self, Id};
use qlm_program::exec::{allowance, call, caller_memory, Work};
use qlm_program::graph::Operation;
use qlm_program::store::{Store, Window};
use std::collections::BTreeMap;

/// A promoted library entry (JSON text with `frame`, `nodes`, optional `operations`, `interface`).
pub(crate) fn operation(entry: &str) -> PyResult<Operation> {
    let v: serde_json::Value =
        serde_json::from_str(entry).map_err(|e| PyValueError::new_err(e.to_string()))?;
    qlm_synth::json::operation_from_json(&v).map_err(PyValueError::new_err)
}

pub(crate) fn id(text: &str) -> PyResult<Id> {
    text.parse()
        .map_err(|e| PyValueError::new_err(format!("not a capability id: {e:?}")))
}

/// The identity of an operation, as text.
pub(crate) fn id_of(op: &Operation) -> PyResult<Id> {
    capability::id(op).map_err(|e| PyValueError::new_err(format!("{e:?}")))
}

/// A caller memory: `memory`'s cells at addresses `0..`, through `window` (base, stride, len) if
/// given, within `store_bits` (None without memory; a window without memory is refused).
pub(crate) fn memory_of(
    memory: Option<Vec<i64>>,
    window: Option<(i64, i64, i64)>,
    store_bits: u64,
) -> PyResult<Option<Store>> {
    let Some(cells) = memory else {
        return match window {
            None => Ok(None),
            Some(_) => Err(PyValueError::new_err("a window needs a memory")),
        };
    };
    let cells: Vec<Value> = (cells.into_iter())
        .map(|c| Value::Int(BigInt::from(c)))
        .collect();
    let window = window.map(|(base, stride, len)| Window {
        base: base.into(),
        stride: stride.into(),
        len: len.into(),
    });
    caller_memory(&cells, window, store_bits)
        .map(Some)
        .map_err(|e| PyValueError::new_err(format!("{e:?}")))
}

/// Executes `op` on integer `args` under the bounds given, with the caller memory given:
/// (results, steps used, allowance).
#[allow(clippy::too_many_arguments)]
fn execute(
    op: &Operation,
    args: Vec<i64>,
    work: u64,
    result_bits: u64,
    work_bits: u64,
    store_bits: u64,
    memory: Option<Vec<i64>>,
    window: Option<(i64, i64, i64)>,
) -> PyResult<(Vec<i64>, u64, u64)> {
    let memory = memory_of(memory, window, store_bits)?;
    let args: Vec<Value> = args
        .into_iter()
        .map(|a| Value::Int(BigInt::from(a)))
        .collect();
    let alu = Alu::new(Limits::bounded(result_bits, work_bits));
    let mut w = Work::new(work);
    let out = call(op, &args, &alu, store_bits, memory.as_ref(), &mut w)
        .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
    let out = out
        .into_iter()
        .map(|r| match r {
            Value::Int(i) => i
                .to_i64()
                .ok_or_else(|| PyValueError::new_err("a result does not fit in 64 bits")),
            other => Err(PyValueError::new_err(format!(
                "a non-integer result: {other:?}"
            ))),
        })
        .collect::<PyResult<Vec<i64>>>()?;
    Ok((out, w.used, allowance(op, &args)))
}

/// Executes a library operation (`entry`: JSON with `frame`, `nodes`, optional `operations`, and
/// `interface`) on `args`. `work` bounds every step, those of nested calls included; the call's own
/// allowance from its interface also applies. `result_bits` / `work_bits` bound the ALU and
/// `store_bits` the callee's store, and separately the caller memory (all required: no hidden limits).
/// `memory` / `window`: the caller memory of an operation that reads memory (module documentation).
/// Returns `(results, steps, allowance)`; raises ValueError for a malformed operation, a wrong
/// number of arguments, a missing or malformed memory, a spent budget or an execution error (named).
#[pyfunction]
#[pyo3(signature = (entry, args, work, *, result_bits, work_bits, store_bits, memory = None, window = None))]
#[allow(clippy::too_many_arguments)]
fn call_operation(
    entry: &str,
    args: Vec<i64>,
    work: u64,
    result_bits: u64,
    work_bits: u64,
    store_bits: u64,
    memory: Option<Vec<i64>>,
    window: Option<(i64, i64, i64)>,
) -> PyResult<(Vec<i64>, u64, u64)> {
    execute(
        &operation(entry)?,
        args,
        work,
        result_bits,
        work_bits,
        store_bits,
        memory,
        window,
    )
}

/// The content identity of a library entry (64 hex digits): the same id, the same program.
#[pyfunction]
fn capability_id(entry: &str) -> PyResult<String> {
    Ok(id_of(&operation(entry)?)?.to_string())
}

/// A content-addressed library of operations: `add(entry)` stores an entry under its id (the same
/// program added twice is stored once), `call(id, args, work)` executes it as `call_operation`.
#[pyclass(name = "Library", module = "qlm", skip_from_py_object)]
pub(crate) struct PyLibrary {
    pub(crate) inner: capability::Library,
    /// Provenance of capabilities promoted into this library (`promote_template`), kept BESIDE the content-addressed
    /// store and never part of an identity (as an import's names and sources are).
    provenance: BTreeMap<Id, serde_json::Value>,
}

impl PyLibrary {
    /// A checkpoint's library (its `capabilities/1` section), with the promotion provenance the section records.
    pub(crate) fn from_model_library(l: &qlm_block::ModelLibrary) -> Self {
        PyLibrary {
            inner: l.library().clone(),
            provenance: l.provenances().clone(),
        }
    }

    /// The promotion provenance recorded, by content id (to persist it with the library).
    pub(crate) fn provenance_records(&self) -> &BTreeMap<Id, serde_json::Value> {
        &self.provenance
    }
}

#[pymethods]
impl PyLibrary {
    #[new]
    fn new() -> Self {
        PyLibrary {
            inner: capability::Library::new(),
            provenance: BTreeMap::new(),
        }
    }

    /// Stores a library entry (JSON text); returns its id.
    fn add(&mut self, entry: &str) -> PyResult<String> {
        let op = operation(entry)?;
        Ok(self
            .inner
            .insert(&op)
            .map_err(|e| PyValueError::new_err(format!("{e:?}")))?
            .to_string())
    }

    /// The ids stored, in id order.
    fn ids(&self) -> Vec<String> {
        self.inner.entries().map(|(i, _)| i.to_string()).collect()
    }

    /// Executes the operation stored under `id` (ValueError for an id not stored), with the caller
    /// memory `memory` / `window` for an operation that reads memory.
    #[pyo3(signature = (id, args, work, *, result_bits, work_bits, store_bits, memory = None, window = None))]
    #[allow(clippy::too_many_arguments)]
    fn call(
        &self,
        id: &str,
        args: Vec<i64>,
        work: u64,
        result_bits: u64,
        work_bits: u64,
        store_bits: u64,
        memory: Option<Vec<i64>>,
        window: Option<(i64, i64, i64)>,
    ) -> PyResult<(Vec<i64>, u64, u64)> {
        execute(
            &self.get(id)?,
            args,
            work,
            result_bits,
            work_bits,
            store_bits,
            memory,
            window,
        )
    }

    /// Executes the operation stored under `id` as `trace_call` does: per-step records within `trace_bits`.
    /// The records are those of the stored (canonical) form, whose registers may be numbered differently
    /// from the entry added: the same results and steps, not necessarily the same register names.
    /// `memory` / `window` as for `call`.
    #[pyo3(signature = (id, args, work, *, result_bits, work_bits, store_bits, trace_bits, snapshots = 0, memory = None, window = None))]
    #[allow(clippy::too_many_arguments)]
    fn trace(
        &self,
        py: Python<'_>,
        id: &str,
        args: Vec<i64>,
        work: u64,
        result_bits: u64,
        work_bits: u64,
        store_bits: u64,
        trace_bits: u64,
        snapshots: u64,
        memory: Option<Vec<i64>>,
        window: Option<(i64, i64, i64)>,
    ) -> PyResult<Py<PyAny>> {
        crate::trace::traced(
            py,
            &self.get(id)?,
            args,
            work,
            crate::trace::Bounds {
                result_bits,
                work_bits,
                store_bits,
                trace_bits,
            },
            snapshots,
            memory,
            window,
        )
    }

    /// The operation stored under `id` as a library entry (JSON text with its interface), as `Invocable` and
    /// `call_operation` take it.
    fn entry(&self, id: &str) -> PyResult<String> {
        let v = qlm_synth::json::operation_json(&self.get(id)?).map_err(PyValueError::new_err)?;
        Ok(v.to_string())
    }

    /// The provenance recorded when `id` was promoted into this library (`promote_template`), or None. A library
    /// loaded from a checkpoint (`qlm.load(path).capabilities`) carries the provenance its `capabilities` section
    /// records, and `qlm.block.write_sections(..., capabilities=library)` writes it.
    fn provenance(&self, py: Python<'_>, id: &str) -> PyResult<Option<Py<PyAny>>> {
        (self.provenance.get(&self::id(id)?))
            .map(|v| crate::to_py_json(py, v))
            .transpose()
    }

    fn __contains__(&self, id: &str) -> bool {
        self::id(id).is_ok_and(|i| self.inner.get(i).is_ok())
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

impl PyLibrary {
    /// The library itself.
    pub(crate) fn library(&self) -> &capability::Library {
        &self.inner
    }

    /// The library, to change it (a promotion), and its provenance records.
    pub(crate) fn parts_mut(
        &mut self,
    ) -> (
        &mut capability::Library,
        &mut BTreeMap<Id, serde_json::Value>,
    ) {
        (&mut self.inner, &mut self.provenance)
    }

    /// The operation stored under `id`, its dependencies resolved.
    pub(crate) fn get(&self, id: &str) -> PyResult<Operation> {
        self.inner
            .get(self::id(id)?)
            .map_err(|e| PyValueError::new_err(format!("{e:?}")))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(call_operation, m)?)?;
    m.add_function(wrap_pyfunction!(capability_id, m)?)?;
    m.add_class::<PyLibrary>()?;
    Ok(())
}
