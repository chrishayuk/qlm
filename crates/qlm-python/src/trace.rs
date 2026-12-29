//! Per-step execution records of a capability call (engine requirement 9): `trace_call(entry, ...)` and
//! `Library.trace(id, ...)` run [`qlm_program::exec::call_traced`], the same execution as `call_operation` /
//! `Library.call` with the machine's `qlm_program::step::StepRecord`s kept within the caller's `trace_bits`.
//!
//! What is recorded is the called operation's own machine: per step its index, instruction, reads, writes and
//! error. The registers before the first step (`initial`) and after the last (`final`) are always returned; the
//! registers between are returned only on request (`snapshots = k`: after every k-th step), rebuilt here by
//! committing each record's writes to the initial store (the store's own commit, not a second executor). A nested
//! call's inner steps are **not** recorded: the caller's trace holds one `WRITE` of a literal per result (see
//! `call_traced`). Nothing is invented for them.
//!
//! Memory (engine requirement 10): an operation that reads memory is traced with a caller memory, `memory = [ints]`
//! (the cells at addresses `0..`) and, for a window reader, `window = (base, stride, len)`, built and read exactly as
//! for `call_operation` (`qlm_program::exec::caller_memory`, bounded by `store_bits`). A `READ` records two reads:
//! its address register (`"r<i>"`) and the memory cell (`"[<a>]"`, at the address the operation names: through a
//! window, the window's index), so a memory site is never confused with a register. Memory is read-only, so it is
//! returned once, at the top level (`memory`, `window`), not in each snapshot: it is the same at every step.
//!
//! Memory bound: the returned object is proportional to the records (at most `trace_bits /
//! qlm_program::step::record_bits` of them, each its reads and writes) plus two register files, plus one register file per
//! snapshot (`steps / k` of them) when asked. Without snapshots it is bounded by `trace_bits`; a register file per
//! step (the earlier default) grew with registers x steps, far beyond the record bits.

use crate::graph_state::to_py;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use qlm_alu::{Alu, BigInt, Limits, Value};
use qlm_program::exec::{allowance, call_traced, ExecError, Work};
use qlm_program::graph::Operation;
use qlm_program::step::{replay, Instr, Site, StepError};
use qlm_program::store::{Location, Store};

fn value(py: Python<'_>, v: &Value) -> PyResult<Py<PyAny>> {
    // an undetermined value has no Python form: its canonical text
    to_py(py, v).or_else(|_| Ok(v.to_string().into_pyobject(py)?.into_any().unbind()))
}

fn site(s: &Site) -> String {
    match s {
        Site::Reg(r) => format!("r{}", r.0),
        Site::Mem(a) => a.to_string(),
    }
}

fn location(l: &Location) -> String {
    match l {
        Location::Reg(r) => format!("r{}", r.0),
        Location::Mem(a) => a.to_string(),
    }
}

fn tag(i: &Instr) -> String {
    match i {
        Instr::Read { .. } => "READ".into(),
        Instr::Write { .. } => "WRITE".into(),
        Instr::Apply { op, .. } => format!("APPLY {}", op.name()),
        Instr::Halt => "HALT".into(),
    }
}

fn registers(py: Python<'_>, s: &Store) -> PyResult<Vec<Py<PyAny>>> {
    s.register_values().iter().map(|v| value(py, v)).collect()
}

/// The caller's bounds of a traced call.
pub(crate) struct Bounds {
    pub result_bits: u64,
    pub work_bits: u64,
    pub store_bits: u64,
    pub trace_bits: u64,
}

/// Runs `op` traced and returns the record (see the module documentation and `trace_call`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn traced(
    py: Python<'_>,
    op: &Operation,
    args: Vec<i64>,
    work: u64,
    b: Bounds,
    snapshots: u64,
    memory: Option<Vec<i64>>,
    window: Option<(i64, i64, i64)>,
) -> PyResult<Py<PyAny>> {
    let args: Vec<Value> = args
        .into_iter()
        .map(|a| Value::Int(BigInt::from(a)))
        .collect();
    let alu = Alu::new(Limits::bounded(b.result_bits, b.work_bits));
    let mut w = Work::new(work);
    let caller = crate::call::memory_of(memory.clone(), window, b.store_bits)?;
    let t = call_traced(
        op,
        &args,
        &alu,
        b.store_bits,
        b.trace_bits,
        caller.as_ref(),
        &mut w,
    )
    .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
    let d = PyDict::new(py);
    d.set_item("memory", memory)?;
    d.set_item("window", window)?;
    let (status, error) = match &t.outcome {
        Ok(_) => ("halted", None),
        Err(ExecError::Step(StepError::TraceFull { .. })) => (
            "trace_full",
            Some(format!("{:?}", t.outcome.as_ref().unwrap_err())),
        ),
        Err(e) => ("failed", Some(format!("{e:?}"))),
    };
    d.set_item("status", status)?;
    d.set_item("error", error)?;
    let results = match &t.outcome {
        Ok(vs) => Some(
            vs.iter()
                .map(|v| value(py, v))
                .collect::<PyResult<Vec<_>>>()?,
        ),
        Err(_) => None,
    };
    d.set_item("results", results)?;
    d.set_item("steps_used", t.steps)?;
    d.set_item("work_used", w.used)?;
    d.set_item("allowance", allowance(op, &args))?;
    d.set_item("initial", registers(py, &t.initial)?)?;
    let records = PyList::empty(py);
    let snaps = PyList::empty(py);
    let mut store = (snapshots > 0).then(|| t.initial.clone());
    for r in &t.trace {
        if let Some(store) = store.as_mut() {
            store.commit(&r.writes).map_err(|e| {
                PyValueError::new_err(format!("a recorded write does not commit: {e:?}"))
            })?;
            if (r.index + 1) % snapshots == 0 {
                let snap = PyDict::new(py);
                snap.set_item("after", r.index)?;
                snap.set_item("registers", registers(py, store)?)?;
                snaps.append(snap)?;
            }
        }
        let rec = PyDict::new(py);
        rec.set_item("index", r.index)?;
        rec.set_item("instr", r.instr.to_string())?;
        rec.set_item("op", tag(&r.instr))?;
        let reads = (r.reads.iter())
            .map(|(s, v)| Ok((site(s), value(py, v)?)))
            .collect::<PyResult<Vec<_>>>()?;
        rec.set_item("reads", reads)?;
        let writes = (r.writes.iter())
            .map(|wr| Ok((location(&wr.to), value(py, &wr.value)?)))
            .collect::<PyResult<Vec<_>>>()?;
        rec.set_item("writes", writes)?;
        rec.set_item("error", r.error.as_ref().map(ToString::to_string))?;
        records.append(rec)?;
    }
    d.set_item("records", records)?;
    d.set_item("snapshots", snaps)?;
    d.set_item("final", registers(py, &t.last)?)?;
    // the engine's own replay of the records from the initial store
    let replayed = replay(t.initial.clone(), alu, &t.trace)
        .map_err(|m| PyValueError::new_err(format!("replay mismatch: {m:?}")))?;
    d.set_item("replayed", registers(py, &replayed)?)?;
    Ok(d.into_any().unbind())
}

/// Executes a library entry (JSON) as `call_operation` does, keeping per-step records within `trace_bits`
/// (`qlm_program::step::record_bits` per record). Returns a dict:
/// - `status`: "halted", "trace_full" (the trace bound was reached: the records end before the refused step,
///   which did not execute) or "failed" (another execution error, recorded as the machine recorded it);
/// - `error` (None or the named error), `results` (None unless halted), `steps_used`, `work_used`, `allowance`;
/// - `initial`: the registers before the first step; `final`: after the last recorded one; `replayed`: the
///   registers `qlm_program::step::replay` reproduces from `initial` and the records;
/// - `records`: per machine step `index`, `instr` (canonical text), `op` (tag), `reads` [(site, value)],
///   `writes` [(site, value)], `error`;
/// - `snapshots`: `[]` unless `snapshots = k > 0` (opt-in): then `{after, registers}` after every k-th step
///   (`after` = the record's index, for indices k-1, 2k-1, ...);
/// - `memory`, `window`: the caller memory given (None without): read-only, so the same at every step and
///   stated once here rather than in each snapshot.
///
/// `memory` (a list of ints, the cells at addresses 0..) and `window` (`(base, stride, len)`, for an operation
/// that reads only through a window) are the caller memory of an operation that reads memory, as for
/// `call_operation`; a memory read appears in a record's `reads` as `("[a]", value)` after its address register
/// `("r<i>", a)`.
///
/// The result's size is bounded by `trace_bits` (the records) plus two register files, plus one per snapshot.
///
/// A nested call's inner steps are not recorded (one literal WRITE per result stands for the call). Raises
/// ValueError before any step for a malformed entry, a wrong argument count, an operation that reads memory
/// called without one (`NoMemory`), a window reader without a window (`NoWindow`), a window outside the memory
/// (`WindowOutsideMemory`), or a memory over `store_bits` (`Memory(SizeExceeded ...)`).
#[pyfunction]
#[pyo3(signature = (entry, args, work, *, result_bits, work_bits, store_bits, trace_bits, snapshots = 0, memory = None, window = None))]
#[allow(clippy::too_many_arguments)]
fn trace_call(
    py: Python<'_>,
    entry: &str,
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
    traced(
        py,
        &crate::call::operation(entry)?,
        args,
        work,
        Bounds {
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

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(trace_call, m)?)?;
    Ok(())
}
