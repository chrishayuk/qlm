//! The candidates for one node of a [`ProgramGraph`](qlm_program::graph::ProgramGraph), built from the
//! caller's frame and vocabulary: actions (machine [`Instr`]s, and calls of any operations the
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
//! The caller may RESTRICT the windows offered ([`Windows`], through [`Space::build_within`]): to
//! operations declared [`Memory::Window`], and each of base, stride and length to some of the
//! registers. The choices are independent and each is stated; a restriction only removes calls.
//!
//! The ORDER of an operation's calls is fixed: first its calls without a window (if it may be
//! called without one), then its windowed calls, by base, then stride, then length, each in
//! ascending register order over the registers allowed for it; within one window (or none), by
//! destinations, then arguments, lexicographically. With nothing restricted ([`Windows::ALL`],
//! which is what [`Space::build_with`] uses) this is exactly the order windows were first offered
//! in, and a restricted space's actions are a subsequence of the unrestricted space's.
//!
//! An operation that needs a form not offered is refused ([`SpaceError::BadOperation`]), never
//! silently left out: an operation declared [`Memory::Window`] is refused too if the restrictions
//! leave it no window at all.
//!
//! Controls: `Always`, then every comparison of two registers that are not both constants
//! (comparing two constants always gives the same cell, which `Always` already covers).

use crate::eval::{apply, unrunnable, Unrunnable, SUPPORTED};
use crate::library::{blocks, Block, Entry};
use crate::task::{InputError, Task};
use qlm_alu::AluOp;
use qlm_program::graph::{Action, Call, Control, GraphError, Memory, Operation, WindowRegs};
use qlm_program::step::{Instr, Operand};
use qlm_program::store::Reg;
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

impl Space {
    /// How many of the actions are calls without a window, and calls with one: what a caller
    /// compares to see what an [`Offer`] or a restriction ([`Windows`]) did.
    pub fn calls(&self) -> (usize, usize) {
        let with = |windowed: bool| {
            (self.actions.iter())
                .filter(|a| matches!(a, Action::Call(c) if c.window.is_some() == windowed))
                .count()
        };
        (with(false), with(true))
    }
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
    /// An operation (`operation`, by its position in the space's list) has a step the search's fast
    /// evaluator cannot run, at `node` of its graph (refused, never left unfound: every call of it
    /// would fail on every example).
    Unrunnable {
        operation: usize,
        node: usize,
        why: Unrunnable,
    },
    /// The registers named for a window's length ([`WindowLen::Inputs`]) are not data registers
    /// in strictly ascending order.
    BadWindows,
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

/// The registers a window's base, or its stride, is taken from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowReg {
    /// Any register.
    Any,
    /// The frame's constant registers only.
    Constants,
}

/// The registers a window's length is taken from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WindowLen {
    /// Any register.
    Any,
    /// The data registers only: never a constant.
    Data,
    /// These registers only: the ones the caller names as the task's inputs (a task does not
    /// declare them; its examples set them). Data registers, in strictly ascending order.
    Inputs(Vec<usize>),
}

/// Which windowed calls are offered, where windows are ([`Offer::windows`]; without it this has no
/// effect). Every field is an independent restriction; [`Windows::ALL`] restricts nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Windows {
    /// A window only on calls of operations declared [`Memory::Window`]; one declared
    /// [`Memory::ReadOnly`] is then called only without a window.
    pub declared_only: bool,
    pub base: WindowReg,
    pub stride: WindowReg,
    pub len: WindowLen,
}

impl Windows {
    /// Every window: any operation that reads memory, any three registers.
    pub const ALL: Windows = Windows {
        declared_only: false,
        base: WindowReg::Any,
        stride: WindowReg::Any,
        len: WindowLen::Any,
    };

    /// The registers allowed for the base, the stride and the length, each ascending.
    fn registers(&self, task: &Task) -> Result<[Vec<usize>; 3], SpaceError> {
        let (n, data) = (task.frame.registers(), task.frame.data);
        let from = |w: WindowReg| match w {
            WindowReg::Any => (0..n).collect::<Vec<_>>(),
            WindowReg::Constants => (data..n).collect(),
        };
        let len = match &self.len {
            WindowLen::Any => (0..n).collect(),
            WindowLen::Data => (0..data).collect(),
            WindowLen::Inputs(r) => {
                if r.iter().any(|x| *x >= data) || r.windows(2).any(|w| w[0] >= w[1]) {
                    return Err(SpaceError::BadWindows);
                }
                r.clone()
            }
        };
        Ok([from(self.base), from(self.stride), len])
    }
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

    /// [`Space::build`], with the further forms of call that `offer` names; windows, if offered,
    /// unrestricted ([`Windows::ALL`]).
    pub fn build_with(
        task: &Task,
        library: &[Entry],
        operations: &[Operation],
        offer: Offer,
    ) -> Result<Space, SpaceError> {
        Space::build_within(task, library, operations, offer, &Windows::ALL)
    }

    /// [`Space::build_with`], offering only the windows `within` allows (see the module
    /// documentation for the order).
    pub fn build_within(
        task: &Task,
        library: &[Entry],
        operations: &[Operation],
        offer: Offer,
        within: &Windows,
    ) -> Result<Space, SpaceError> {
        let mut space = Space::new(task)?;
        let [bases, strides, lens] = within.registers(task)?;
        let triples = (bases.len().saturating_mul(strides.len())).saturating_mul(lens.len());
        let (n, data) = (task.frame.registers(), task.frame.data);
        for (j, op) in operations.iter().enumerate() {
            let undeclared = op.memory != Memory::None && !task.vocabulary.read;
            let not_offered = (op.outputs.len() > 1 && !offer.several_results)
                || (op.memory == Memory::Window && !offer.windows);
            if op.inputs.is_empty() || !op.is_valid() || undeclared || not_offered {
                return Err(SpaceError::BadOperation(j));
            }
            if let Some((node, why)) = unrunnable(&op.graph) {
                return Err(SpaceError::Unrunnable {
                    operation: j,
                    node,
                    why,
                });
            }
            let (plain, windowed) = (
                op.memory != Memory::Window,
                offer.windows
                    && op.memory != Memory::None
                    && (op.memory == Memory::Window || !within.declared_only),
            );
            if !plain && triples == 0 {
                return Err(SpaceError::BadOperation(j));
            }
            let sized = |k: usize, by: usize, from: usize| {
                (0..k).fold(from, |acc, _| acc.saturating_mul(by))
            };
            let calls = sized(op.inputs.len(), n, sized(op.outputs.len(), data, 1));
            let calls = (if plain { calls } else { 0 }).saturating_add(if windowed {
                calls.saturating_mul(triples)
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
            let (strides, lens) = (&strides, &lens);
            let window_regs = bases.iter().filter(|_| windowed).flat_map(|b| {
                (strides.iter()).flat_map(move |s| lens.iter().map(move |l| [*b, *s, *l]))
            });
            let windows = [None]
                .into_iter()
                .filter(|_| plain)
                .chain(window_regs.map(Some));
            for window in windows {
                for dsts in &all_dsts {
                    for args in tuples(op.inputs.len(), n) {
                        space.actions.push(Action::Call(Call {
                            operation: j,
                            dsts: regs(dsts.clone()),
                            args: regs(args),
                            window: window.map(|w| WindowRegs {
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
        // the operations the library's programs call run in search too
        for (j, op) in needed.iter().enumerate() {
            if let Some((node, why)) = unrunnable(&op.graph) {
                return Err(SpaceError::Unrunnable {
                    operation: operations.len() + j,
                    node,
                    why,
                });
            }
        }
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
