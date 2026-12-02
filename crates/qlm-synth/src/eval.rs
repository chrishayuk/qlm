//! Fast evaluation of one instruction on machine integers, for search only.
//!
//! Agrees with the exact ALU (`qlm-alu`) wherever it returns a value: `ADD SUB MUL` are integer
//! arithmetic; `QUOT` and `MOD` are Euclidean (`0 <= r < |y|`) and undefined for a zero divisor.
//! It returns `None` where the ALU would fail AND where an `i64` would overflow: a candidate that
//! needs a value beyond 64 bits on a SEARCH example is rejected on that example (conservative; it
//! can only lose candidates, never accept a wrong one). Acceptance is always decided by the exact
//! engine (`crate::exact`).

use qlm_alu::{AluOp, Value};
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
