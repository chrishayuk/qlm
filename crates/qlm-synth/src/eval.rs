//! Fast evaluation of one instruction on machine integers, for search only.
//!
//! A call of an operation (a previously acquired program promoted to one action) runs the
//! operation's own graph here too, on machine integers, under the operation's step allowance: the
//! same semantics as `qlm_program::exec` (the callee in its own frame; one caller step per result;
//! with a window, the callee's memory is only that window of what the caller sees, [`Mem`]).
//!
//! Agrees with the exact ALU (`qlm-alu`) wherever it returns a value: `ADD SUB MUL` are integer
//! arithmetic; `QUOT` and `MOD` are Euclidean (`0 <= r < |y|`) and undefined for a zero divisor.
//! It returns `None` where the ALU would fail AND where an `i64` would overflow: a candidate that
//! needs a value beyond 64 bits on a SEARCH example is rejected on that example (conservative; it
//! can only lose candidates, never accept a wrong one). Acceptance is always decided by the exact
//! engine (`crate::exact`).

use crate::cache::Calls;
use qlm_alu::{AluOp, Value};
use qlm_program::exec::Work;
use qlm_program::graph::{Action, Call, Control, Memory, Next, Operation, ProgramGraph};
use qlm_step::{Instr, Operand, Target};
use qlm_store::Reg;

/// The operations this evaluator supports (others are refused when the search space is built).
pub const SUPPORTED: [AluOp; 5] = [AluOp::Add, AluOp::Sub, AluOp::Mul, AluOp::Quot, AluOp::Mod];

/// A step of an operation's graph this evaluator cannot run: the search space refuses the operation
/// (`crate::space::SpaceError::Unrunnable`) rather than let every call of it fail unseen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unrunnable {
    /// A write to memory: search examples' memory is read only.
    MemoryWrite,
    /// `HALT` as a node's action (a graph halts through its control).
    Halt,
    /// An `APPLY` of an operation outside [`SUPPORTED`], or with other than two operands.
    Apply { op: AluOp, args: usize },
    /// A literal that is not an integer.
    Literal,
}

/// The first node of `g` (or of an operation it calls, reported at the calling node) holding a step
/// this evaluator cannot run.
pub fn unrunnable(g: &ProgramGraph) -> Option<(usize, Unrunnable)> {
    // Operation indices are local to this graph. A callee is immutable, so
    // validating its body twice would traverse its entire call tree again.
    let mut checked = vec![false; g.operations.len()];
    let lit = |o: &Operand| matches!(o, Operand::Lit(v) if !matches!(v, Value::Int(_)));
    for (i, n) in g.nodes.iter().enumerate() {
        let why = match &n.action {
            Action::Instr(Instr::Halt) => Some(Unrunnable::Halt),
            Action::Instr(Instr::Write {
                target: Target::Mem(_),
                ..
            }) => Some(Unrunnable::MemoryWrite),
            Action::Instr(Instr::Write { src, .. }) => lit(src).then_some(Unrunnable::Literal),
            Action::Instr(Instr::Read { addr, .. }) => lit(addr).then_some(Unrunnable::Literal),
            Action::Instr(Instr::Apply { op, args, .. }) => {
                if args.len() != 2 || !SUPPORTED.contains(op) {
                    Some(Unrunnable::Apply {
                        op: *op,
                        args: args.len(),
                    })
                } else {
                    args.iter().any(lit).then_some(Unrunnable::Literal)
                }
            }
            Action::Call(c) => {
                // Graph validity checks the index separately.
                let Some(op) = g.operations.get(c.operation) else {
                    continue;
                };
                if checked[c.operation] {
                    continue;
                }
                if let Some((_, why)) = unrunnable(&op.graph) {
                    return Some((i, why));
                }
                checked[c.operation] = true;
                None
            }
        };
        if let Some(why) = why {
            return Some((i, why));
        }
    }
    None
}

/// `op(x, y)`, or `None` (undefined, or outside `i64`).
pub fn apply(op: AluOp, x: i64, y: i64) -> Option<i64> {
    match op {
        AluOp::Add => x.checked_add(y),
        AluOp::Sub => x.checked_sub(y),
        AluOp::Mul => x.checked_mul(y),
        AluOp::Quot if y != 0 => x.checked_div_euclid(y),
        // `x mod -1` is 0 for every x; `checked_rem_euclid` refuses `i64::MIN mod -1` (its internal
        // quotient overflows) though the remainder exists.
        AluOp::Mod if y == -1 => Some(0),
        AluOp::Mod if y != 0 => x.checked_rem_euclid(y),
        _ => None,
    }
}

/// `M[addr]`, or `None` when the address is outside memory.
pub fn read(memory: &[i64], addr: i64) -> Option<i64> {
    usize::try_from(addr)
        .ok()
        .and_then(|i| memory.get(i).copied())
}

/// The memory a program reads: all of an example's, or a window of what its caller reads (the
/// cells `base + stride * i`, `0 <= i < len`, at address `i`; windows nest, each checking its own
/// bound, as `qlm_store::Window` does).
#[derive(Clone, Copy, Debug)]
pub enum Mem<'a> {
    Whole(&'a [i64]),
    Window {
        of: &'a Mem<'a>,
        base: i64,
        stride: i64,
        len: i64,
    },
}

impl Mem<'_> {
    /// The cell at `addr`, or `None`: outside memory or a window, or an address beyond `i64`.
    pub fn read(&self, addr: i64) -> Option<i64> {
        match self {
            Mem::Whole(cells) => read(cells, addr),
            Mem::Window {
                of,
                base,
                stride,
                len,
            } => {
                if addr < 0 || addr >= *len {
                    return None;
                }
                of.read(base.checked_add(stride.checked_mul(addr)?)?)
            }
        }
    }
}

/// The outcome cell of comparing `x` with `y`: 0 for `<`, 1 for `=`, 2 for `>`.
pub fn cell(x: i64, y: i64) -> usize {
    match x.cmp(&y) {
        std::cmp::Ordering::Less => 0,
        std::cmp::Ordering::Equal => 1,
        std::cmp::Ordering::Greater => 2,
    }
}

/// The value of an operand: a register, or a literal integer that fits `i64`.
fn operand(op: &Operand, regs: &[i64]) -> Option<i64> {
    match op {
        Operand::Reg(Reg(r)) => regs.get(*r).copied(),
        Operand::Lit(Value::Int(v)) => i64::try_from(v).ok(),
        Operand::Lit(_) => None,
    }
}

/// Executes `instr` on `regs` (`APPLY` of a supported operation with two operands, `READ`, or `WRITE` to a
/// register).
/// `None`: undefined here (the ALU would fail, a value leaves `i64`, an address is outside
/// memory) or an instruction this evaluator does not run.
pub fn execute(instr: &Instr, regs: &mut [i64], memory: &[i64]) -> Option<()> {
    execute_in(instr, regs, &Mem::Whole(memory))
}

fn execute_in(instr: &Instr, regs: &mut [i64], memory: &Mem) -> Option<()> {
    let (dst, value) = match instr {
        Instr::Apply { op, dst, args } if args.len() == 2 => (
            dst.0,
            apply(*op, operand(&args[0], regs)?, operand(&args[1], regs)?)?,
        ),
        Instr::Read { dst, addr } => (dst.0, memory.read(operand(addr, regs)?)?),
        // a register copy, as the machine writes it
        Instr::Write {
            target: Target::Reg(dst),
            src,
        } => (dst.0, operand(src, regs)?),
        _ => return None,
    };
    *regs.get_mut(dst)? = value;
    Some(())
}

/// Performs `action` on `regs`: an instruction (see [`execute`]) or a call of one of `operations`.
/// `work` counts every step executed here, those inside calls included; `None` when it is spent.
/// `calls` may answer a call (see [`crate::cache`]).
pub fn perform(
    action: &Action,
    regs: &mut [i64],
    memory: &[i64],
    operations: &[Operation],
    work: &mut Work,
    calls: &mut Calls,
) -> Option<()> {
    perform_in(action, regs, &Mem::Whole(memory), operations, work, calls)
}

fn perform_in(
    action: &Action,
    regs: &mut [i64],
    memory: &Mem,
    operations: &[Operation],
    work: &mut Work,
    calls: &mut Calls,
) -> Option<()> {
    if !work.steps(action.steps()) {
        return None;
    }
    match action {
        Action::Instr(i) => execute_in(i, regs, memory),
        Action::Call(c) => {
            let op = operations.get(c.operation)?;
            let results = results(c, op, regs, memory, work, calls)?;
            if results.len() != c.dsts.len() {
                return None;
            }
            // every destination is checked before any is written: a failed call writes nothing
            let twice = |i: usize| c.dsts[..i].contains(&c.dsts[i]);
            if c.dsts.iter().any(|d| d.0 >= regs.len()) || (1..c.dsts.len()).any(twice) {
                return None;
            }
            for (d, v) in c.dsts.iter().zip(results) {
                regs[d.0] = v;
            }
            Some(())
        }
    }
}

/// The results of the call `c` of `op` in state `regs`.
fn results(
    c: &Call,
    op: &Operation,
    regs: &[i64],
    memory: &Mem,
    work: &mut Work,
    calls: &mut Calls,
) -> Option<Vec<i64>> {
    let reg = |r: Reg| regs.get(r.0).copied();
    let args = (c.args.iter())
        .map(|r| reg(*r))
        .collect::<Option<Vec<_>>>()?;
    match (op.memory, c.window) {
        (Memory::None, Some(_)) | (Memory::Window, None) => None,
        (Memory::None, None) if op.outputs.len() == 1 => calls
            .call(c.operation, &args, work, |work| {
                call_in(op, &args, &Mem::Whole(&[]), work).map(|v| v[0])
            })
            .map(|v| vec![v]),
        // the memory of calls holds one result per call
        (Memory::None, None) => calls.forgotten(|| call_in(op, &args, &Mem::Whole(&[]), work)),
        // its results depend on memory, which the key of a remembered call does not hold
        (_, None) => calls.forgotten(|| call_in(op, &args, memory, work)),
        // nor does the key hold the window: a windowed call is never remembered
        (_, Some(w)) => {
            let window = Mem::Window {
                of: memory,
                base: reg(w.base)?,
                stride: reg(w.stride)?,
                len: reg(w.len).filter(|n| *n >= 0)?,
            };
            calls.forgotten(|| call_in(op, &args, &window, work))
        }
    }
}

/// The registers `action` writes, if it is one this evaluator runs.
fn written(action: &Action) -> Option<&[Reg]> {
    match action {
        Action::Instr(
            Instr::Apply { dst, .. }
            | Instr::Read { dst, .. }
            | Instr::Write {
                target: Target::Reg(dst),
                ..
            },
        ) => Some(std::slice::from_ref(dst)),
        Action::Call(c) => Some(&c.dsts),
        Action::Instr(_) => None,
    }
}

fn int(v: &Value) -> Option<i64> {
    match v {
        Value::Int(i) => i64::try_from(i).ok(),
        _ => None,
    }
}

/// The results of `op` on `args`, in the order it declares its outputs, with `memory` if it
/// declares that it reads it; or `None` (the wrong number of arguments, undefined, an empty cell,
/// its allowance exceeded, a value outside `i64`, or an operation that reads only relative to a
/// window: there is none here).
pub fn call(op: &Operation, args: &[i64], memory: &[i64], work: &mut Work) -> Option<Vec<i64>> {
    if op.memory == Memory::Window {
        return None;
    }
    call_in(op, args, &Mem::Whole(memory), work)
}

/// [`call`], for an operation with exactly one result (`None` otherwise).
pub fn call_one(op: &Operation, args: &[i64], memory: &[i64], work: &mut Work) -> Option<i64> {
    if op.outputs.len() != 1 {
        return None;
    }
    call(op, args, memory, work).map(|v| v[0])
}

fn call_in(op: &Operation, args: &[i64], memory: &Mem, work: &mut Work) -> Option<Vec<i64>> {
    if args.len() != op.inputs.len() || op.outputs.is_empty() {
        return None;
    }
    let units = args
        .iter()
        .fold(0u64, |acc, v| acc.saturating_add(v.unsigned_abs()));
    let allowance = op.steps.allowance(units);
    let mut regs = vec![0; op.data];
    for c in &op.constants {
        regs.push(int(c)?);
    }
    for (r, v) in op.inputs.iter().zip(args) {
        *regs.get_mut(r.0)? = *v;
    }
    let none = Mem::Whole(&[]);
    let memory = match op.memory {
        Memory::None => &none,
        Memory::ReadOnly | Memory::Window => memory,
    };
    run(&op.graph, op.data, &mut regs, memory, allowance, work)?;
    op.outputs.iter().map(|r| regs.get(r.0).copied()).collect()
}

/// Runs a complete graph (on `memory`, read only; registers from `data` on are read-only, as on the machine) until it halts within `allowance` steps (`HALT` included).
fn run(
    g: &ProgramGraph,
    data: usize,
    regs: &mut [i64],
    memory: &Mem,
    allowance: u64,
    work: &mut Work,
) -> Option<()> {
    let (mut at, mut steps) = (0, 0u64);
    loop {
        let node = g.nodes.get(at)?;
        steps = steps.saturating_add(node.action.steps());
        if steps > allowance {
            return None;
        }
        if written(&node.action).is_none_or(|w| w.iter().any(|r| r.0 >= data)) {
            return None;
        }
        perform_in(
            &node.action,
            regs,
            memory,
            &g.operations,
            work,
            &mut Calls::new(0),
        )?;
        let c = match &node.control {
            Control::Always(_) => 0,
            Control::Compare { a, b, .. } => cell(*regs.get(a.0)?, *regs.get(b.0)?),
        };
        match node.cell(c)? {
            Next::Halt => {
                return (steps < allowance).then_some(());
            }
            Next::Node(j) => at = j,
        }
    }
}
