//! Fast evaluation of one instruction on machine integers, for search only.
//!
//! A call of an operation (a previously acquired program promoted to one action) runs the
//! operation's own graph here too, on machine integers, under the operation's step allowance: the
//! same semantics as `qlm_program::exec` (one caller step; the callee in its own frame).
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
use qlm_program::graph::{Action, Control, Memory, Next, Operation, ProgramGraph};
use qlm_step::{Instr, Operand};
use qlm_store::Reg;

/// The operations this evaluator supports (others are refused when the search space is built).
pub const SUPPORTED: [AluOp; 5] = [AluOp::Add, AluOp::Sub, AluOp::Mul, AluOp::Quot, AluOp::Mod];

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

/// Executes `instr` on `regs` (`APPLY` of a supported operation with two operands, or `READ`).
/// `None`: undefined here (the ALU would fail, a value leaves `i64`, an address is outside
/// memory) or an instruction this evaluator does not run.
pub fn execute(instr: &Instr, regs: &mut [i64], memory: &[i64]) -> Option<()> {
    let (dst, value) = match instr {
        Instr::Apply { op, dst, args } if args.len() == 2 => (
            dst.0,
            apply(*op, operand(&args[0], regs)?, operand(&args[1], regs)?)?,
        ),
        Instr::Read { dst, addr } => (dst.0, read(memory, operand(addr, regs)?)?),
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
    if !work.step() {
        return None;
    }
    match action {
        Action::Instr(i) => execute(i, regs, memory),
        Action::Call(c) => {
            let args = c
                .args
                .iter()
                .map(|r| regs.get(r.0).copied())
                .collect::<Option<Vec<_>>>()?;
            let op = operations.get(c.operation)?;
            let v = match op.memory {
                Memory::None => {
                    calls.call(c.operation, &args, work, |work| call(op, &args, &[], work))
                }
                // its result depends on memory, which the key of a remembered call does not hold
                Memory::ReadOnly => calls.forgotten(|| call(op, &args, memory, work)),
            }?;
            *regs.get_mut(c.dst.0)? = v;
            Some(())
        }
    }
}

/// The register `action` writes, if it is one this evaluator runs.
fn written(action: &Action) -> Option<Reg> {
    match action {
        Action::Instr(Instr::Apply { dst, .. } | Instr::Read { dst, .. }) => Some(*dst),
        Action::Call(c) => Some(c.dst),
        Action::Instr(_) => None,
    }
}

fn int(v: &Value) -> Option<i64> {
    match v {
        Value::Int(i) => i64::try_from(i).ok(),
        _ => None,
    }
}

/// The result of `op` on `args` and, if it declares that it reads it, `memory`; or `None` (the wrong number of arguments, undefined, an empty cell, its allowance exceeded, or a
/// value outside `i64`).
pub fn call(op: &Operation, args: &[i64], memory: &[i64], work: &mut Work) -> Option<i64> {
    if args.len() != op.inputs.len() {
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
    let memory = match op.memory {
        Memory::None => &[],
        Memory::ReadOnly => memory,
    };
    run(&op.graph, op.data, &mut regs, memory, allowance, work)?;
    regs.get(op.output.0).copied()
}

/// Runs a complete graph (on `memory`, read only; registers from `data` on are read-only, as on the machine) until it halts within `allowance` steps (`HALT` included).
fn run(
    g: &ProgramGraph,
    data: usize,
    regs: &mut [i64],
    memory: &[i64],
    allowance: u64,
    work: &mut Work,
) -> Option<()> {
    let (mut at, mut steps) = (0, 0u64);
    loop {
        let node = g.nodes.get(at)?;
        steps += 1;
        if steps > allowance {
            return None;
        }
        if written(&node.action).is_none_or(|r| r.0 >= data) {
            return None;
        }
        perform(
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
