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
//! Two further forms of call are offered ONLY where the caller asks ([`Offer`], off by default, so
//! a space built without it is what it always was, in the same order):
//! - calls of operations with SEVERAL results: every choice of distinct data registers as
//!   destinations, in the order of the operation's outputs;
//! - calls with a WINDOW onto memory: after an operation's other calls, each again with every choice
//!   of three registers (constants included) as the window's base, stride and length.
//!
//! An operation that needs a form not offered is refused ([`SpaceError::BadOperation`]), never
//! silently left out.
//!
//! Controls: `Always`, then every comparison of two registers that are not both constants
//! (comparing two constants always gives the same cell, which `Always` already covers).

use crate::eval::{apply, SUPPORTED};
use crate::library::{blocks, Block, Entry};
use crate::task::{InputError, Task};
use qlm_alu::AluOp;
use qlm_program::graph::{Action, Call, Control, GraphError, Memory, Operation, WindowRegs};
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

/// The most candidates for one node (a limit of the engine: they are enumerated before any search
/// budget applies).
pub const MAX_CANDIDATES: usize = 1_000_000;

/// Why a space cannot be built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpaceError {
    /// An operation the search evaluator does not support (refused, never ignored).
    Unsupported(AluOp),
    /// The task's frame or output register.
    Task(InputError),
    /// A library entry is malformed.
    BadEntry { entry: usize, error: GraphError },
    /// A supplied operation is malformed, takes no argument, reads memory in a task whose
    /// programs may not, or needs a form of call that is not offered ([`Offer`]).
    BadOperation(usize),
    /// More than [`MAX_CANDIDATES`] candidates for one node.
    TooLarge,
}

/// The further forms of call a space holds (see the module documentation). The default offers
/// neither.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Offer {
    /// Calls of operations with several results.
    pub several_results: bool,
    /// Calls with a window onto memory, of operations that read memory.
    pub windows: bool,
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
        task.validate().map_err(SpaceError::Task)?;
        let size = [data, n, n, task.vocabulary.ops.len().max(1)];
        if size.into_iter().fold(1, usize::saturating_mul) > MAX_CANDIDATES {
            return Err(SpaceError::TooLarge);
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
        Space::build(task, library, &[])
    }

    /// The space for `task` with every call of `operations` added after the instructions (see
    /// the module documentation). Calls refer to operations by position in `operations`.
    pub fn with_operations(task: &Task, operations: &[Operation]) -> Result<Space, SpaceError> {
        Space::build(task, &[], operations)
    }

    /// The space for `task` with calls of `operations`, and `library` as blocks. The operations
    /// that the library's own programs call follow `operations` in the space's list; they are
    /// reached only through those blocks.
    pub fn build(
        task: &Task,
        library: &[Entry],
        operations: &[Operation],
    ) -> Result<Space, SpaceError> {
        Space::build_with(task, library, operations, Offer::default())
    }

    /// [`Space::build`], with the further forms of call that `offer` names.
    pub fn build_with(
        task: &Task,
        library: &[Entry],
        operations: &[Operation],
        offer: Offer,
    ) -> Result<Space, SpaceError> {
        let mut space = Space::new(task)?;
        let (n, data) = (task.frame.registers(), task.frame.data);
        for (j, op) in operations.iter().enumerate() {
            let undeclared = op.memory != Memory::None && !task.vocabulary.read;
            let not_offered = (op.outputs.len() > 1 && !offer.several_results)
                || (op.memory == Memory::Window && !offer.windows);
            if op.inputs.is_empty() || !op.is_valid() || undeclared || not_offered {
                return Err(SpaceError::BadOperation(j));
            }
            let (plain, windowed) = (
                op.memory != Memory::Window,
                offer.windows && op.memory != Memory::None,
            );
            let sized = |k: usize, by: usize, from: usize| {
                (0..k).fold(from, |acc, _| acc.saturating_mul(by))
            };
            let calls = sized(op.inputs.len(), n, sized(op.outputs.len(), data, 1));
            let calls = (if plain { calls } else { 0 }).saturating_add(if windowed {
                sized(3, n, calls)
            } else {
                0
            });
            if calls > MAX_CANDIDATES - space.actions.len().min(MAX_CANDIDATES) {
                return Err(SpaceError::TooLarge);
            }
            let regs = |t: Vec<usize>| t.into_iter().map(Reg).collect::<Vec<_>>();
            let all_dsts: Vec<Vec<usize>> = (tuples(op.outputs.len(), data).into_iter())
                .filter(|t| (1..t.len()).all(|i| !t[..i].contains(&t[i])))
                .collect();
            let window_regs = if windowed { tuples(3, n) } else { Vec::new() };
            let windows = [None]
                .into_iter()
                .filter(|_| plain)
                .chain(window_regs.into_iter().map(Some));
            for window in windows {
                for dsts in &all_dsts {
                    for args in tuples(op.inputs.len(), n) {
                        space.actions.push(Action::Call(Call {
                            operation: j,
                            dsts: regs(dsts.clone()),
                            args: regs(args),
                            window: window.as_ref().map(|w| WindowRegs {
                                base: Reg(w[0]),
                                stride: Reg(w[1]),
                                len: Reg(w[2]),
                            }),
                        }));
                    }
                }
            }
        }
        let (placed, needed) = blocks(library, &task.frame, operations.len())?;
        space.blocks = placed;
        space.operations = operations.iter().cloned().chain(needed).collect();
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
