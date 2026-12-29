//! Composition of program graphs: a copy of one graph placed inside another.
//!
//! [`relabel`] copies a graph's nodes with every register renamed by a caller-supplied map, every
//! node index shifted by `base` (the position of the copy in the host), and every `HALT` cell
//! replaced by `exit` (`None`: left empty, for the host to decide where the copy continues). The
//! copy is entered at `base` (the copied graph's node 0). Literal operands are unchanged. A call
//! keeps every destination and, if it has one, its window, each register renamed like any other
//! (so a map that sends two destinations of one call to the same register gives a copy that
//! validation refuses: `GraphError::BadCall`). Which
//! registers to map where, and what to do on exit, is the caller's decision: this module knows no
//! program and no task.

use crate::graph::{Action, Call, Control, GraphNode, Next, ProgramGraph, WindowRegs};
use crate::step::{Instr, Operand, Target};
use crate::store::Reg;

fn operand(o: &Operand, map: &impl Fn(Reg) -> Reg) -> Operand {
    match o {
        Operand::Reg(r) => Operand::Reg(map(*r)),
        lit => lit.clone(),
    }
}

/// `instr` with its registers renamed by `map`.
pub fn rename(instr: &Instr, map: &impl Fn(Reg) -> Reg) -> Instr {
    match instr {
        Instr::Read { dst, addr } => Instr::Read {
            dst: map(*dst),
            addr: operand(addr, map),
        },
        Instr::Write { target, src } => Instr::Write {
            target: match target {
                Target::Reg(r) => Target::Reg(map(*r)),
                Target::Mem(a) => Target::Mem(operand(a, map)),
            },
            src: operand(src, map),
        },
        Instr::Apply { op, dst, args } => Instr::Apply {
            op: *op,
            dst: map(*dst),
            args: args.iter().map(|a| operand(a, map)).collect(),
        },
        Instr::Halt => Instr::Halt,
    }
}

/// `action` with its registers renamed by `map` (a call keeps its operation index: the operation
/// list is the caller's to arrange).
pub fn rename_action(action: &Action, map: &impl Fn(Reg) -> Reg) -> Action {
    match action {
        Action::Instr(i) => Action::Instr(rename(i, map)),
        Action::Call(c) => Action::Call(Call {
            operation: c.operation,
            dsts: c.dsts.iter().map(|r| map(*r)).collect(),
            args: c.args.iter().map(|r| map(*r)).collect(),
            window: c.window.map(|w| WindowRegs {
                base: map(w.base),
                stride: map(w.stride),
                len: map(w.len),
            }),
        }),
    }
}

/// A copy of `graph` for placement at node `base` of a host (see the module documentation).
pub fn relabel(
    graph: &ProgramGraph,
    map: &impl Fn(Reg) -> Reg,
    base: usize,
    exit: Option<Next>,
) -> Vec<GraphNode> {
    let next = |t: Option<Next>| match t {
        Some(Next::Halt) => exit,
        Some(Next::Node(j)) => Some(Next::Node(base + j)),
        None => None,
    };
    graph
        .nodes
        .iter()
        .map(|n| GraphNode {
            action: rename_action(&n.action, map),
            control: match &n.control {
                Control::Always(t) => Control::Always(next(*t)),
                Control::Compare { a, b, cells } => Control::Compare {
                    a: map(*a),
                    b: map(*b),
                    cells: [next(cells[0]), next(cells[1]), next(cells[2])],
                },
            },
        })
        .collect()
}
