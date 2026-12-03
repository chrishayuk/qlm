//! The candidates for one node of a [`ProgramGraph`](qlm_program::graph::ProgramGraph), built from the
//! caller's frame and vocabulary: actions (`qlm-step` [`Instr`]s, and calls of any operations the
//! caller supplies) and controls (graph [`Control`] with every cell empty).
//!
//! Only provable duplicates are removed (an identity of the ALU's integer semantics that holds for
//! every input), so no behaviour is lost:
//! - commutative operations (`ADD`, `MUL`) take their operands in register order;
//! - an instruction whose operands are both constants is the constant it computes;
//! - identities with a constant operand, recognised by the constant's VALUE, not its position:
//!   `x+0`, `0+x`, `x-0`, `x*1`, `1*x`, `x quot 1` copy `x`; `x-x`, `x*0`, `0*x`, `x mod 1` give 0;
//! - instructions that always fail (a constant zero divisor) are dropped;
//! - every instruction that leaves the state unchanged (`r := r`) is the same no-op: one is kept.
//!
//! Calls: `dst := L(args)` for every operation `L` the caller supplies (a previously acquired
//! program, see [`Space::with_operations`]), every data register `dst` and every choice of argument
//! registers. Nothing is known about what an operation computes, so no call is removed.
//!
//! Controls: `Always`, then every comparison of two registers that are not both constants
//! (comparing two constants always gives the same cell, which `Always` already covers).

use crate::eval::{apply, SUPPORTED};
use crate::library::{blocks, Block, Entry};
use crate::task::Task;
use qlm_alu::AluOp;
use qlm_program::graph::{Action, Call, Control, Operation};
use qlm_step::{Instr, Operand};
use qlm_store::Reg;
use std::collections::HashSet;

/// The candidates for any node, in a fixed order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Space {
    pub actions: Vec<Action>,
    pub controls: Vec<Control>,
    /// Previously acquired programs, under every binding (see [`crate::library`]); empty unless
    /// the caller supplies a library.
    pub blocks: Vec<Block>,
    /// The operations that calls among `actions` refer to (empty unless the caller supplies some).
    pub operations: Vec<Operation>,
}

/// Why a space cannot be built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpaceError {
    /// An operation the search evaluator does not support (refused, never ignored).
    Unsupported(AluOp),
    /// The output register is not a data register.
    OutputNotData(usize),
    NoDataRegisters,
}

/// What an instruction computes, up to the identities above.
#[derive(PartialEq, Eq, Hash)]
enum Form {
    NoOp,
    Const(usize, i64),
    Copy(usize, usize),
    Op(usize, AluOp, usize, usize),
    Read(usize, usize),
}

fn form(task: &Task, op: AluOp, dst: usize, a: usize, b: usize) -> Option<Form> {
    let c = |r| task.frame.constant(r);
    let copy = |x: usize| {
        if x == dst {
            Form::NoOp
        } else {
            Form::Copy(dst, x)
        }
    };
    let (ca, cb) = (c(a), c(b));
    if let (Some(x), Some(y)) = (ca, cb) {
        return apply(op, x, y).map(|v| Form::Const(dst, v));
    }
    Some(match (op, ca, cb) {
        (AluOp::Add, Some(0), _) => copy(b),
        (AluOp::Add, _, Some(0)) | (AluOp::Sub, _, Some(0)) => copy(a),
        (AluOp::Mul, Some(1), _) => copy(b),
        (AluOp::Mul, _, Some(1)) | (AluOp::Quot, _, Some(1)) => copy(a),
        (AluOp::Mul, Some(0), _) | (AluOp::Mul, _, Some(0)) | (AluOp::Mod, _, Some(1)) => {
            Form::Const(dst, 0)
        }
        (AluOp::Quot | AluOp::Mod, _, Some(0)) => return None,
        (AluOp::Sub, _, _) if a == b => Form::Const(dst, 0),
        (AluOp::Add | AluOp::Mul, _, _) => Form::Op(dst, op, a.min(b), a.max(b)),
        _ => Form::Op(dst, op, a, b),
    })
}

fn reg(r: usize) -> Operand {
    Operand::Reg(Reg(r))
}

impl Space {
    pub fn new(task: &Task) -> Result<Space, SpaceError> {
        let (n, data) = (task.frame.registers(), task.frame.data);
        if data == 0 {
            return Err(SpaceError::NoDataRegisters);
        }
        if task.output >= data {
            return Err(SpaceError::OutputNotData(task.output));
        }
        let mut seen = HashSet::new();
        let mut instrs = Vec::new();
        for &op in &task.vocabulary.ops {
            if !SUPPORTED.contains(&op) {
                return Err(SpaceError::Unsupported(op));
            }
            for dst in 0..data {
                for a in 0..n {
                    for b in 0..n {
                        if form(task, op, dst, a, b).is_some_and(|f| seen.insert(f)) {
                            instrs.push(Action::Instr(Instr::Apply {
                                op,
                                dst: Reg(dst),
                                args: vec![reg(a), reg(b)],
                            }));
                        }
                    }
                }
            }
        }
        if task.vocabulary.read {
            for dst in 0..data {
                for addr in 0..n {
                    if seen.insert(Form::Read(dst, addr)) {
                        instrs.push(Action::Instr(Instr::Read {
                            dst: Reg(dst),
                            addr: reg(addr),
                        }));
                    }
                }
            }
        }
        let mut controls = vec![Control::Always(None)];
        for p in 0..n {
            for q in p + 1..n {
                if task.frame.constant(p).is_none() || task.frame.constant(q).is_none() {
                    controls.push(Control::Compare {
                        a: Reg(p),
                        b: Reg(q),
                        cells: [None; 3],
                    });
                }
            }
        }
        Ok(Space {
            actions: instrs,
            controls,
            blocks: Vec::new(),
            operations: Vec::new(),
        })
    }

    /// The space for `task` with `library` offered as blocks.
    pub fn with_library(task: &Task, library: &[Entry]) -> Result<Space, SpaceError> {
        let mut space = Space::new(task)?;
        space.blocks = blocks(library, &task.frame);
        Ok(space)
    }

    /// The space for `task` with every call of `operations` added after the instructions (see
    /// the module documentation). Calls refer to operations by position in `operations`.
    pub fn with_operations(task: &Task, operations: &[Operation]) -> Result<Space, SpaceError> {
        let mut space = Space::new(task)?;
        let (n, data) = (task.frame.registers(), task.frame.data);
        for (j, op) in operations.iter().enumerate() {
            for dst in 0..data {
                for args in tuples(op.inputs.len(), n) {
                    space.actions.push(Action::Call(Call {
                        operation: j,
                        dst: Reg(dst),
                        args: args.into_iter().map(Reg).collect(),
                    }));
                }
            }
        }
        space.operations = operations.to_vec();
        Ok(space)
    }
}

/// Every `k`-tuple over `0..n`, in lexicographic order.
fn tuples(k: usize, n: usize) -> Vec<Vec<usize>> {
    (0..k).fold(vec![Vec::new()], |acc, _| {
        acc.into_iter()
            .flat_map(|t| {
                (0..n).map(move |r| {
                    let mut t = t.clone();
                    t.push(r);
                    t
                })
            })
            .collect()
    })
}
