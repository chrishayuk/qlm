//! Direct exact execution of a [`ProgramGraph`], calls included.
//!
//! Node by node, on the [`crate::step`] machine: an instruction is one machine step; `HALT` (a cell) is
//! the machine's `HALT`; a comparison is evaluated by the machine's ALU (`LT`, `EQ`) and costs no
//! step, exactly as in the rule executor (for a graph without calls the two give the same trace;
//! tested). An empty cell is [`ExecError::NoRule`], never a guess.
//!
//! A [`Call`] runs the operation's own graph on a fresh machine (its frame, the arguments in its
//! input registers, the caller's ALU limits and store size, the memory the call gives it, the
//! operation's step allowance for these arguments), and its results are written to the call's
//! destinations in the order the operation declares its outputs, EACH BY ONE `WRITE`: a call with
//! `k` results is `k` machine steps of the caller and `k` writes in its trace (one result: one
//! step, one write). What happens inside the call is not in the caller's trace; the call is exact
//! and deterministic, so it can be re-executed from the arguments (and window) the trace's state
//! shows.
//!
//! A call that fails writes nothing. With several results the writes are checked together before
//! any is made (the caller's remaining steps and work, every destination, the store's capacity and
//! the trace's): if one could not be made, none is, and none is recorded.
//!
//! [`call_traced`] is the same call with its machine's step records kept, within a caller-supplied
//! trace bound (requirement 9: per-step execution records); what it does and does not record is
//! documented there. It takes the same caller memory as [`call`] (requirement 10: tracing an
//! operation that reads memory); [`caller_memory`] builds one for a top-level call from a list of
//! cells and an optional window.
//!
//! # Memory
//! The callee never writes the caller's memory and never sees the caller's registers. What it may
//! READ is decided by its declaration ([`Memory`]) and the call:
//! - [`Memory::None`]: no memory;
//! - no window: a read-only view of everything the caller sees, at the caller's addresses. A
//!   caller that itself runs in a window passes that window on unchanged: its callee sees what it
//!   sees, never more;
//! - a window ([`crate::graph::WindowRegs`], three registers read when the call is made): only the
//!   cells `base + stride * i`, `0 <= i < len`, of what the caller sees, at address `i`. A read
//!   elsewhere is `StoreError::OutsideWindow`, never a guess. Windows nest: each level checks its
//!   own bound. A window register that holds no integer, or a negative length, refuses the call
//!   ([`ExecError::WindowNotInteger`], [`ExecError::WindowLength`]).
//!
//! The step allowance is computed from the arguments alone; the window's registers are not
//! arguments.
//!
//! A top-level call has no calling program: its caller memory, if the operation reads memory, is
//! supplied ([`caller_memory`]: a list of cells and, for a window reader, a window onto them) and
//! is read exactly as a calling program's store is, never written.

use crate::capability::{id, Id};
use crate::contract::ContractId;
use crate::graph::{Action, Memory, Operation, ProgramGraph, StepBound, WindowRegs};
use crate::step::{record_bits, Budget, Instr, Machine, Operand, StepError, StepRecord, Target};
use crate::store::{Address, Capacity, Location, Reg, Store, StoreError, Window, Write};
use qlm_alu::{Alu, AluOp, BigInt, Value};

mod checked;
mod control;
mod projection;
use checked::Guard;
pub use checked::{call_checked, call_checked_under, BitLimits, Receipt, Remembered};
pub use control::traverse_program;
use projection::Source;
pub use projection::{Attempt, Failure, Projection};

/// Steps executed, those inside calls at every depth included, against a limit. A call's own
/// allowance bounds that call alone; this bounds the whole computation, whatever is nested in it.
///
/// What is counted: each node's action, BEFORE it runs ([`Action::steps`](crate::graph::Action::steps):
/// one per instruction, one per result a call writes), at every depth. The final `HALT` of a
/// program (its own and each callee's) is NOT counted, although the machine takes it as a step
/// against the call's own allowance: a computation of `k` actions uses `k` work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Work {
    pub used: u64,
    pub limit: u64,
}

impl Work {
    pub fn new(limit: u64) -> Work {
        Work { used: 0, limit }
    }

    /// Counts one step; false when the limit was already spent.
    pub fn step(&mut self) -> bool {
        self.steps(1)
    }

    /// Counts `n` steps, all or none; false (and the limit spent) when fewer than `n` are left.
    pub fn steps(&mut self, n: u64) -> bool {
        if self.limit.saturating_sub(self.used) < n {
            self.used = self.used.max(self.limit);
            return false;
        }
        self.used += n;
        true
    }
}

/// Why execution stopped without halting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecError {
    /// The graph is malformed.
    Graph(crate::graph::GraphError),
    /// An empty cell (or a node with no successor) was reached at this node.
    NoRule { node: usize },
    /// A comparison could not be evaluated.
    Compare { node: usize },
    /// A register could not be read.
    Read(StoreError),
    /// An instruction failed (including a spent step budget).
    Step(StepError),
    /// The operation reads memory and there is no caller whose memory it could read.
    NoMemory,
    /// The operation reads memory only relative to a window ([`Memory::Window`]) and the memory it
    /// is given is not a windowed view.
    NoWindow,
    /// A window register of the call at this node does not hold an integer.
    WindowNotInteger { node: usize },
    /// The window of the call at this node has a negative length.
    WindowLength { node: usize },
    /// A caller memory ([`caller_memory`]) could not be built: its cells exceed the bit bound, or
    /// its window has a negative length.
    Memory(StoreError),
    /// The window given with a caller memory ([`caller_memory`]) reaches a cell outside it.
    WindowOutsideMemory,
    /// One result was asked of an operation that declares another number ([`call_one`]).
    Outputs { declared: usize },
    /// The operation is malformed (see [`Operation::is_valid`]).
    Operation,
    /// The aggregate work limit is spent (see [`Work`]).
    Work,
    /// The wrong number of arguments.
    Arity { expected: usize, given: usize },
    /// Checked execution: this argument of the call is an integer outside the bounds of the contract the
    /// call is held to. Found before the call's first step.
    OutsideDomain {
        contract: ContractId,
        argument: usize,
    },
    /// Checked execution: this argument of the call is not an integer.
    NotInteger {
        contract: ContractId,
        argument: usize,
    },
    /// Checked execution: this result of the call is not of the type its contract declares.
    ResultType { contract: ContractId, output: usize },
    /// A called operation did not halt with a result (its own error inside).
    Call { node: usize, error: Box<ExecError> },
}

fn compare(m: &Machine, op: AluOp, a: &Value, b: &Value) -> Option<bool> {
    match m.alu().apply(op, &[a.clone(), b.clone()]) {
        Ok(Value::Bool(x)) => Some(x),
        _ => None,
    }
}

fn compare_registers(
    m: &Machine,
    node: usize,
    a: Reg,
    b: Reg,
) -> Result<std::cmp::Ordering, ExecError> {
    let x = m.store().reg(a).map_err(ExecError::Read)?.clone();
    let y = m.store().reg(b).map_err(ExecError::Read)?.clone();
    if compare(m, AluOp::Lt, &x, &y).ok_or(ExecError::Compare { node })? {
        Ok(std::cmp::Ordering::Less)
    } else if compare(m, AluOp::Eq, &x, &y).ok_or(ExecError::Compare { node })? {
        Ok(std::cmp::Ordering::Equal)
    } else {
        Ok(std::cmp::Ordering::Greater)
    }
}

/// The step allowance of a call on `args`.
pub fn allowance(op: &Operation, args: &[Value]) -> u64 {
    contract_allowance(op.steps, args)
}

/// The allowance a step contract gives a call on `args`: the contract at the sum of the integer
/// arguments' magnitudes (saturating; other values count nothing).
pub fn contract_allowance(steps: StepBound, args: &[Value]) -> u64 {
    let units = args.iter().fold(0u64, |acc, v| {
        let m = match v {
            Value::Int(i) => u64::try_from(i.magnitude()).unwrap_or(u64::MAX),
            _ => 0,
        };
        acc.saturating_add(m)
    });
    steps.allowance(units)
}

/// The memory a call gives its callee.
enum Seen<'a> {
    Nothing,
    /// Everything this store sees.
    All(&'a Store),
    /// A window of what this store sees.
    Window(&'a Store, Window),
}

/// Executes `op` on `args` exactly, under `alu` and a store of at most `bits` bits, with the
/// memory `caller` sees if the operation declares that it reads memory (an error if there is no
/// caller; for an operation that reads only relative to a window, `caller` must be a windowed
/// view, `Store::viewing_window`). Its results in the order it declares its outputs, or why there
/// are none. The operation and the number of arguments are checked.
pub fn call(
    op: &Operation,
    args: &[Value],
    alu: &Alu,
    bits: u64,
    caller: Option<&Store>,
    work: &mut Work,
) -> Result<Vec<Value>, ExecError> {
    validate_arguments(op, args)?;
    call_valid(op, args, alu, bits, seen(op, caller)?, work, None)
}

fn validate_arguments(op: &Operation, args: &[Value]) -> Result<(), ExecError> {
    if !op.is_valid() {
        return Err(ExecError::Operation);
    }
    if args.len() != op.inputs.len() {
        return Err(ExecError::Arity {
            expected: op.inputs.len(),
            given: args.len(),
        });
    }
    Ok(())
}

/// The memory a top-level call gives `op`: what `caller` sees, under the operation's declaration
/// (nothing for [`Memory::None`]; [`ExecError::NoMemory`] without a caller;
/// [`ExecError::NoWindow`] for a window reader whose caller is not a windowed view).
fn seen<'a>(op: &Operation, caller: Option<&'a Store>) -> Result<Seen<'a>, ExecError> {
    match (op.memory, caller) {
        (Memory::None, _) => Ok(Seen::Nothing),
        (_, None) => Err(ExecError::NoMemory),
        (Memory::Window, Some(s)) if s.windows().is_empty() => Err(ExecError::NoWindow),
        (_, Some(s)) => Ok(Seen::All(s)),
    }
}

/// A caller's memory for a top-level [`call`] or [`call_traced`]: a store with no registers whose
/// cells `0..` hold `cells`, bounded by `bits` (cells and addresses counted as a store counts them;
/// [`ExecError::Memory`] beyond it). With a `window`, a read-only view through it
/// ([`Store::viewing_window`], held within the same `bits`), as an operation that reads only
/// relative to a window needs: its cells `base + stride * i`, `0 <= i < len`, must all lie in
/// `0..cells.len()` ([`ExecError::WindowOutsideMemory`] otherwise; a negative length is
/// [`ExecError::Memory`]). The callee reads it as it reads a calling program's memory, and never
/// writes it.
pub fn caller_memory(
    cells: &[Value],
    window: Option<Window>,
    bits: u64,
) -> Result<Store, ExecError> {
    let capacity = Capacity {
        cells: cells.len(),
        bits,
    };
    let mut owner = Store::new(Vec::new(), capacity).map_err(ExecError::Memory)?;
    let writes: Vec<Write> = (cells.iter().enumerate())
        .map(|(i, v)| Write {
            to: Location::Mem(Address::Index(i.into())),
            value: v.clone(),
        })
        .collect();
    owner.commit(&writes).map_err(ExecError::Memory)?;
    let Some(window) = window else {
        return Ok(owner);
    };
    if window.len < BigInt::from(0) {
        return Err(ExecError::Memory(StoreError::WindowLength {
            len: window.len,
        }));
    }
    if window.len > BigInt::from(0) {
        // an arithmetic progression: its first and last cells bound it
        let n = BigInt::from(cells.len());
        let last = &window.len - BigInt::from(1);
        let inside = |i: &BigInt| (window.image(i)).is_some_and(|a| a >= BigInt::from(0) && a < n);
        if !inside(&BigInt::from(0)) || !inside(&last) {
            return Err(ExecError::WindowOutsideMemory);
        }
    }
    Store::viewing_window(&owner, window, Vec::new(), bits).map_err(ExecError::Memory)
}

/// [`call`], for an operation with exactly one result ([`ExecError::Outputs`] otherwise).
pub fn call_one(
    op: &Operation,
    args: &[Value],
    alu: &Alu,
    bits: u64,
    caller: Option<&Store>,
    work: &mut Work,
) -> Result<Value, ExecError> {
    if op.outputs.len() != 1 {
        return Err(ExecError::Outputs {
            declared: op.outputs.len(),
        });
    }
    call(op, args, alu, bits, caller, work).map(|mut v| v.remove(0))
}

/// [`call`], for an operation and argument count already checked (a validated graph's calls).
fn call_valid(
    op: &Operation,
    args: &[Value],
    alu: &Alu,
    bits: u64,
    seen: Seen,
    work: &mut Work,
    guard: Option<&mut Guard<'_>>,
) -> Result<Vec<Value>, ExecError> {
    let mut m = machine(op, args, alu, bits, seen, u64::MAX)?;
    run_valid(&mut m, &op.graph, work, None, guard, None)?;
    results(&m, op)
}

/// The machine a call of `op` on `args` runs on: its frame, the arguments in its input registers,
/// its constants protected, the memory `seen`, its step allowance for `args`, and `trace_bits`.
fn machine(
    op: &Operation,
    args: &[Value],
    alu: &Alu,
    bits: u64,
    seen: Seen,
    trace_bits: u64,
) -> Result<Machine, ExecError> {
    let mut regs = vec![Value::Int(BigInt::from(0)); op.data];
    regs.extend(op.constants.iter().cloned());
    for (r, v) in op.inputs.iter().zip(args) {
        regs[r.0] = v.clone();
    }
    let mut store = match seen {
        Seen::Nothing => Store::new(regs, Capacity { cells: 0, bits }),
        Seen::All(owner) => Store::viewing(owner, regs, bits),
        Seen::Window(owner, window) => Store::viewing_window(owner, window, regs, bits),
    }
    .map_err(ExecError::Read)?;
    for r in op.data..op.data + op.constants.len() {
        store.protect(Reg(r)).map_err(ExecError::Read)?;
    }
    let budget = Budget {
        steps: allowance(op, args),
        trace_bits,
    };
    Ok(Machine::new(store, *alu, budget))
}

/// The values of `op`'s output registers, in declared order.
fn results(m: &Machine, op: &Operation) -> Result<Vec<Value>, ExecError> {
    (op.outputs.iter())
        .map(|r| m.store().reg(*r).cloned().map_err(ExecError::Read))
        .collect()
}

/// A call executed with its machine's trace kept ([`call_traced`]).
#[derive(Clone, Debug)]
pub struct Traced {
    /// The store before the first step (the frame, the arguments, the constants protected).
    pub initial: Store,
    /// One record per step of the call's own machine, in order (see [`call_traced`] for what a
    /// nested call leaves in it).
    pub trace: Vec<StepRecord>,
    /// The store after the last recorded step.
    pub last: Store,
    /// Steps the machine attempted (failed ones included).
    pub steps: u64,
    /// The nested calls whose results the trace holds, in order of execution: which records are
    /// results of a callee rather than instructions of this program.
    pub calls: Vec<NestedCall>,
    /// The results in declared output order, or why there are none. A trace that would exceed
    /// `trace_bits` ends at the refused step: `ExecError::Step(StepError::TraceFull)`, the steps
    /// before it recorded, the refused one neither executed nor recorded.
    pub outcome: Result<Vec<Value>, ExecError>,
}

/// A nested call in a [`Traced`] trace: its results are the `WRITE`s of literals at positions
/// `record..record + n` of `trace`, one per destination in order (fewer if the trace ended there).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NestedCall {
    /// The position in `trace` of the first `WRITE` of its results.
    pub record: usize,
    /// The calling node.
    pub node: usize,
    /// The identity of the operation called.
    pub callee: Id,
    /// The registers its arguments were read from, in order.
    pub args: Vec<Reg>,
}

/// [`call`], keeping the machine's step records within `trace_bits` (accounted by
/// `crate::step::record_bits`). It is the same execution as [`call`] (the same machine, allowance, ALU,
/// store, caller memory and aggregate `work`); only the trace bound differs.
///
/// Memory (requirement 10): `caller` is the memory the call reads, exactly as for [`call`] (and as a
/// calling program's store is for a nested call): read-only, under the operation's declaration, never
/// written. [`caller_memory`] builds one from a list of cells and an optional window. A `READ`
/// records its memory site (`Site::Mem`, at the address the callee names: through a window, the
/// window's index) and the value read, as `crate::step` records every read. `initial` shares the
/// caller's memory (a view: registers plus memory), so `crate::step::replay` from it reproduces `last`.
///
/// What is recorded is the call's **own** machine: every instruction, its reads, its writes and its
/// error, as `crate::step` records them, and the final `HALT`. A nested call ([`crate::graph::Call`])
/// runs on its own machine, whose steps are **not** recorded; the caller's trace holds, per result,
/// the one `WRITE` of a literal that put it in its destination (with the inner steps counted in
/// `work`). Replaying the trace (`crate::step::replay` from `initial`) therefore reproduces `last` without
/// re-executing the callee. [`Traced::calls`] says which records those are.
///
/// `Err` before any step: a malformed operation, a wrong number of arguments, an operation that reads
/// memory called without one ([`ExecError::NoMemory`]) or a window reader called on memory that is not
/// a windowed view ([`ExecError::NoWindow`]), or a store that cannot be built.
pub fn call_traced(
    op: &Operation,
    args: &[Value],
    alu: &Alu,
    bits: u64,
    trace_bits: u64,
    caller: Option<&Store>,
    work: &mut Work,
) -> Result<Traced, ExecError> {
    validate_arguments(op, args)?;
    let seen = seen(op, caller)?;
    let mut m = machine(op, args, alu, bits, seen, trace_bits)?;
    let initial = m.store().clone();
    let mut marks = Vec::new();
    let outcome = run_valid(&mut m, &op.graph, work, Some(&mut marks), None, None)
        .and_then(|()| results(&m, op));
    let ids = (op.graph.operations.iter())
        .map(id)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| ExecError::Operation)?;
    let calls = (marks.into_iter())
        .map(|(record, node, k, args)| NestedCall {
            record,
            node,
            callee: ids[k],
            args,
        })
        .collect();
    Ok(Traced {
        initial,
        steps: m.steps_used(),
        calls,
        last: m.store().clone(),
        trace: m.take_trace(),
        outcome,
    })
}

/// The window the registers `w` hold for the call at `node`.
fn window(m: &Machine, w: WindowRegs, node: usize) -> Result<Window, ExecError> {
    let int = |r: Reg| match m.store().reg(r).map_err(ExecError::Read)? {
        Value::Int(i) => Ok(i.clone()),
        _ => Err(ExecError::WindowNotInteger { node }),
    };
    let window = Window {
        base: int(w.base)?,
        stride: int(w.stride)?,
        len: int(w.len)?,
    };
    if window.len < BigInt::from(0) {
        return Err(ExecError::WindowLength { node });
    }
    Ok(window)
}

/// Writes a call's `results` to `dsts`, each by one `WRITE`; several are all written or none.
fn write_results(m: &mut Machine, dsts: &[Reg], results: Vec<Value>) -> Result<(), ExecError> {
    if dsts.len() > 1 {
        let (mut trial, mut trace) = (m.store().clone(), m.trace_bits_used());
        for (dst, value) in dsts.iter().zip(&results) {
            let write = Write {
                to: Location::Reg(*dst),
                value: value.clone(),
            };
            trace = trace.saturating_add(record_bits(&[], std::slice::from_ref(&write)));
            let bits = m.budget().trace_bits;
            if trace > bits {
                return Err(ExecError::Step(StepError::TraceFull { bits }));
            }
            trial
                .commit(&[write])
                .map_err(|e| ExecError::Step(StepError::Store(e)))?;
        }
    }
    for (dst, value) in dsts.iter().zip(results) {
        m.step(&Instr::Write {
            target: Target::Reg(*dst),
            src: Operand::Lit(value),
        })
        .map_err(ExecError::Step)?;
    }
    Ok(())
}

/// A nested call's results in a trace: (position of the first, node, operation, argument registers).
type Mark = (usize, usize, usize, Vec<Reg>);

fn perform(
    m: &mut Machine,
    g: &ProgramGraph,
    node: usize,
    work: &mut Work,
    marks: Option<&mut Vec<Mark>>,
    guard: Option<&mut Guard<'_>>,
    source: Option<&mut Source<'_>>,
) -> Result<(), ExecError> {
    let action = &g.nodes[node].action;
    if !work.steps(action.steps()) {
        return Err(ExecError::Work);
    }
    let mut guard = guard;
    if let Some(g) = guard.as_mut() {
        g.executed(action.steps());
    }
    match action {
        Action::Instr(i) => match source {
            None => m.step(i),
            Some(view) => m.step_with_read(i, |_, a| view.load(a)),
        }
        .map_err(ExecError::Step),
        Action::Call(c) => {
            let op = &g.operations[c.operation];
            let values = (c.args.iter())
                .map(|r| m.store().reg(*r).cloned().map_err(ExecError::Read))
                .collect::<Result<Vec<_>, _>>()?;
            let seen = match (op.memory, c.window) {
                (Memory::None, _) => Seen::Nothing,
                (_, None) => Seen::All(m.store()),
                (_, Some(w)) => Seen::Window(m.store(), window(m, w, node)?),
            };
            let bits = m.store().capacity().bits;
            let results = match guard {
                None => call_valid(op, &values, m.alu(), bits, seen, work, None),
                // held to the contract this program's contract names for it, under the limits in force here
                Some(g) => g.nested(c.operation, op, &values, m.alu(), bits, seen, work),
            };
            let results = results.map_err(|e| match e {
                ExecError::Work => ExecError::Work,
                e => ExecError::Call {
                    node,
                    error: Box::new(e),
                },
            })?;
            if let Some(marks) = marks {
                marks.push((m.trace().len(), node, c.operation, c.args.clone()));
            }
            write_results(m, &c.dsts, results)
        }
    }
}

/// Runs `graph` on `machine` from node 0 until `HALT` or an error, within `work`.
pub fn run(machine: &mut Machine, graph: &ProgramGraph, work: &mut Work) -> Result<(), ExecError> {
    graph.validate().map_err(ExecError::Graph)?;
    run_valid(machine, graph, work, None, None, None)
}

fn run_valid(
    machine: &mut Machine,
    graph: &ProgramGraph,
    work: &mut Work,
    mut marks: Option<&mut Vec<Mark>>,
    mut guard: Option<&mut Guard<'_>>,
    mut source: Option<&mut Source<'_>>,
) -> Result<(), ExecError> {
    traverse_program(
        graph,
        machine.steps_used(),
        machine.budget().steps,
        machine,
        |m, at, _| {
            if source.as_deref_mut().is_some_and(Source::cancelled) {
                return Err(ExecError::Work);
            }
            perform(
                m,
                graph,
                at,
                work,
                marks.as_deref_mut(),
                guard.as_deref_mut(),
                source.as_deref_mut(),
            )
        },
        compare_registers,
    )?;
    machine.step(&Instr::Halt).map_err(ExecError::Step)
}
