//! Terms: compositions without control flow, as a representation for ACQUIRING programs only. A term
//! is a data register's initial value, a constant, or an operator of the space applied to terms.
//! Terms are kept in an arena (each refers to earlier ones) and [`lower`]ed to a [`ProgramGraph`],
//! which is what is executed, promoted, identified and merged. Nothing executes a term as such
//! outside the search.

use crate::task::{Frame, Task};
use qlm_alu::AluOp;
use qlm_program::graph::{
    Action, Call, Control, GraphError, GraphNode, Memory, Next, Operation, ProgramGraph,
};
use qlm_step::{Instr, Operand};
use qlm_store::Reg;

/// What a term applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Operator {
    Alu(AluOp),
    Read,
    /// A call of operation number `.0`.
    Call(usize),
}

impl Operator {
    /// The number of arguments, given the operations calls refer to.
    pub fn arity(self, operations: &[Operation]) -> usize {
        match self {
            Operator::Alu(_) => 2,
            Operator::Read => 1,
            Operator::Call(j) => operations[j].inputs.len(),
        }
    }
}

/// The operators of `task`, in a fixed order: its ALU operations, memory reads, then `operations`.
pub fn operators(task: &Task, operations: &[Operation]) -> Vec<Operator> {
    let mut out: Vec<Operator> = task
        .vocabulary
        .ops
        .iter()
        .map(|o| Operator::Alu(*o))
        .collect();
    if task.vocabulary.read {
        out.push(Operator::Read);
    }
    out.extend((0..operations.len()).map(Operator::Call));
    out
}

/// A term's position in its arena.
pub type TermId = u32;

/// One term.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Term {
    /// The initial value of a data register.
    Input(usize),
    /// The frame's constant number `.0`.
    Constant(usize),
    /// An operator and where its arguments are listed (see [`Arena::args`]).
    Apply(Operator, u32, u32),
}

/// Terms, in order of creation.
#[derive(Clone, Debug, Default)]
pub struct Arena {
    terms: Vec<Term>,
    args: Vec<TermId>,
}

impl Arena {
    pub fn len(&self) -> usize {
        self.terms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn get(&self, t: TermId) -> Term {
        self.terms[t as usize]
    }

    /// The arguments of `t` (none for a leaf).
    pub fn args(&self, t: TermId) -> &[TermId] {
        match self.get(t) {
            Term::Apply(_, start, n) => &self.args[start as usize..(start + n) as usize],
            _ => &[],
        }
    }

    pub fn leaf(&mut self, t: Term) -> TermId {
        self.terms.push(t);
        (self.terms.len() - 1) as TermId
    }

    pub fn apply(&mut self, op: Operator, args: &[TermId]) -> TermId {
        let start = self.args.len() as u32;
        self.args.extend_from_slice(args);
        self.leaf(Term::Apply(op, start, args.len() as u32))
    }

    /// The bytes held for terms and their arguments.
    pub fn bytes(&self) -> usize {
        self.terms.len() * size_of::<Term>() + self.args.len() * size_of::<TermId>()
    }
}

/// A program and the frame it runs in (the task's, with one more data register per retained result).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lowered {
    pub graph: ProgramGraph,
    pub frame: Frame,
}

impl Lowered {
    /// `task` with this program's frame (inputs and output are the same registers).
    pub fn task(&self, task: &Task) -> Task {
        Task {
            frame: self.frame.clone(),
            ..task.clone()
        }
    }
}

/// Why a term has no program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LowerError {
    /// A leaf: there is nothing to execute.
    Leaf,
    Graph(GraphError),
}

/// The straight-line program of `root`: one node per DISTINCT application it contains (a shared
/// subterm is computed once), each writing a new register, the last writing the task's output. The
/// graph carries only the operations it calls, in order of first call.
pub fn lower(
    task: &Task,
    arena: &Arena,
    operations: &[Operation],
    root: TermId,
) -> Result<Lowered, LowerError> {
    if !matches!(arena.get(root), Term::Apply(..)) {
        return Err(LowerError::Leaf);
    }
    // arguments come before what uses them: creation order is an execution order
    let mut needed = vec![root];
    let mut at = 0;
    while at < needed.len() {
        for &a in arena.args(needed[at]) {
            if matches!(arena.get(a), Term::Apply(..)) && !needed.contains(&a) {
                needed.push(a);
            }
        }
        at += 1;
    }
    needed.sort_unstable();
    let data = task.frame.data + needed.len() - 1;
    let frame = Frame {
        data,
        constants: task.frame.constants.clone(),
    };
    let register = |t: TermId| {
        Reg(match arena.get(t) {
            Term::Input(r) => r,
            Term::Constant(c) => data + c,
            Term::Apply(..) if t == root => task.output,
            Term::Apply(..) => {
                task.frame.data + needed.binary_search(&t).expect("a needed application")
            }
        })
    };
    let (mut used, mut nodes): (Vec<usize>, Vec<GraphNode>) = Default::default();
    for (i, &t) in needed.iter().enumerate() {
        let Term::Apply(op, ..) = arena.get(t) else {
            continue;
        };
        let (dst, args): (Reg, Vec<Reg>) = (
            register(t),
            arena.args(t).iter().map(|a| register(*a)).collect(),
        );
        let action = match op {
            Operator::Alu(op) => Action::Instr(Instr::Apply {
                op,
                dst,
                args: args.into_iter().map(Operand::Reg).collect(),
            }),
            Operator::Read => Action::Instr(Instr::Read {
                dst,
                addr: Operand::Reg(args[0]),
            }),
            Operator::Call(j) => {
                let operation = used.iter().position(|u| *u == j).unwrap_or_else(|| {
                    used.push(j);
                    used.len() - 1
                });
                Action::Call(Call {
                    operation,
                    dsts: vec![dst],
                    args,
                    window: None,
                })
            }
        };
        let next = if i + 1 == needed.len() {
            Next::Halt
        } else {
            Next::Node(i + 1)
        };
        nodes.push(GraphNode {
            action,
            control: Control::Always(Some(next)),
        });
    }
    let graph = ProgramGraph {
        nodes,
        operations: used.into_iter().map(|j| operations[j].clone()).collect(),
    };
    graph
        .validate()
        .and_then(|()| graph.validate_frame(frame.data, frame.constants.len()))
        .map_err(LowerError::Graph)?;
    Ok(Lowered { graph, frame })
}

/// The most arguments of an operation that terms may call (a limit of the engine).
pub const MAX_ARITY: usize = 8;

/// Whether `op` may be called by terms of `task`. A term is one value computed from its arguments
/// on the task's whole memory, so an operation with several results (no term projects one of them)
/// or one that reads only relative to a window (no term supplies one) may not.
pub fn callable(task: &Task, op: &Operation) -> bool {
    !op.inputs.is_empty()
        && op.is_valid()
        && op.outputs.len() == 1
        && op.memory != Memory::Window
        && (op.memory == Memory::None || task.vocabulary.read)
}
