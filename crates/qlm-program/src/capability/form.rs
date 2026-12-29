//! The canonical form of an operation's own program (see [`crate::capability`]).

use super::Capability;
use crate::graph::{Action, Call, Control, GraphNode, Next, Operation, WindowRegs};
use crate::step::{Instr, Operand, Target};
use crate::store::Reg;
use qlm_alu::Value;
use std::collections::BTreeMap;

/// Numbers registers canonically as they are met.
struct Names<'a> {
    op: &'a Operation,
    data: BTreeMap<usize, usize>,
    constants: Vec<Value>,
}

/// A register's canonical name: data register `n`, or constant number `n`.
#[derive(Clone, Copy)]
enum Name {
    Data(usize),
    Constant(usize),
}

impl Names<'_> {
    fn of(&mut self, r: Reg) -> Name {
        if r.0 < self.op.data {
            let n = self.data.len();
            return Name::Data(*self.data.entry(r.0).or_insert(n));
        }
        let v = &self.op.constants[r.0 - self.op.data];
        Name::Constant(match self.constants.iter().position(|c| c == v) {
            Some(i) => i,
            None => {
                self.constants.push(v.clone());
                self.constants.len() - 1
            }
        })
    }
}

/// The comparison cell order of a node's control, as `Always` where it cannot matter: a comparison of
/// two constant registers that hold the same number (the same canonical register) always takes its
/// `=` cell. A comparison of a DATA register with itself is kept: it fails when the register holds a
/// value that is not a number. Deciding on values, not register numbers, makes the form a fixed point
/// (constants are merged by value).
fn settled(op: &Operation, control: &Control) -> Control {
    let number = |r: &Reg| {
        let v = op.constants.get(r.0.checked_sub(op.data)?)?;
        v.kind().is_numeric().then_some(v)
    };
    match control {
        Control::Compare { a, b, cells } if number(a).is_some() && number(a) == number(b) => {
            Control::Always(cells[1])
        }
        c => c.clone(),
    }
}

fn cells_mut(control: &mut Control) -> &mut [Option<Next>] {
    match control {
        Control::Always(t) => std::slice::from_mut(t),
        Control::Compare { cells, .. } => cells,
    }
}

/// Renames the registers of `action` with `name`, in a fixed order of mention (reads, then the
/// writes; for a call: its arguments, its window's registers if it has one, its destinations).
fn rename(action: &Action, name: &mut impl FnMut(Reg) -> Reg) -> Action {
    let operand = |o: &Operand, name: &mut dyn FnMut(Reg) -> Reg| match o {
        Operand::Reg(r) => Operand::Reg(name(*r)),
        lit => lit.clone(),
    };
    match action {
        Action::Call(c) => {
            let args = c.args.iter().map(|r| name(*r)).collect();
            let window = c.window.map(|w| WindowRegs {
                base: name(w.base),
                stride: name(w.stride),
                len: name(w.len),
            });
            Action::Call(Call {
                operation: c.operation,
                dsts: c.dsts.iter().map(|r| name(*r)).collect(),
                args,
                window,
            })
        }
        Action::Instr(Instr::Apply { op, dst, args }) => {
            let args = args.iter().map(|a| operand(a, name)).collect();
            Action::Instr(Instr::Apply {
                op: *op,
                dst: name(*dst),
                args,
            })
        }
        Action::Instr(Instr::Read { dst, addr }) => {
            let addr = operand(addr, name);
            Action::Instr(Instr::Read {
                dst: name(*dst),
                addr,
            })
        }
        Action::Instr(Instr::Write { target, src }) => {
            let src = operand(src, name);
            let target = match target {
                Target::Reg(r) => Target::Reg(name(*r)),
                Target::Mem(a) => Target::Mem(operand(a, name)),
            };
            Action::Instr(Instr::Write { target, src })
        }
        Action::Instr(Instr::Halt) => Action::Instr(Instr::Halt),
    }
}

/// The canonical form of `op`'s own program (its callees by position in the returned list).
pub(super) fn skeleton(op: &Operation) -> (Capability, Vec<&Operation>) {
    // nodes, in the order execution can first reach them
    let mut order = vec![0];
    let mut at = 0;
    while at < order.len() {
        for t in cells_mut(&mut settled(op, &op.graph.nodes[order[at]].control))
            .iter()
            .flatten()
        {
            if let Next::Node(j) = t {
                if !order.contains(j) {
                    order.push(*j);
                }
            }
        }
        at += 1;
    }
    let mut names = Names {
        op,
        data: BTreeMap::new(),
        constants: Vec::new(),
    };
    for r in op.inputs.iter().chain(&op.outputs) {
        names.of(*r);
    }
    let mut callees: Vec<usize> = Vec::new();
    // constants are placed after the data registers, whose number is known at the end: mark them
    const MARK: usize = 1 << 32;
    let mut nodes: Vec<GraphNode> = Vec::new();
    for &i in &order {
        let node = &op.graph.nodes[i];
        let mut name = |r: Reg| match names.of(r) {
            Name::Data(n) => Reg(n),
            Name::Constant(n) => Reg(MARK + n),
        };
        let mut action = rename(&node.action, &mut name);
        if let Action::Call(c) = &mut action {
            c.operation = match callees.iter().position(|k| *k == c.operation) {
                Some(k) => k,
                None => {
                    callees.push(c.operation);
                    callees.len() - 1
                }
            };
        }
        let mut control = settled(op, &node.control);
        if let Control::Compare { a, b, .. } = &mut control {
            *a = name(*a);
            *b = name(*b);
        }
        for t in cells_mut(&mut control).iter_mut().flatten() {
            if let Next::Node(j) = t {
                *j = order.iter().position(|o| o == j).expect("reached");
            }
        }
        nodes.push(GraphNode { action, control });
    }
    let data = names.data.len();
    let mut place = |r: Reg| {
        Reg(if r.0 >= MARK {
            data + (r.0 - MARK)
        } else {
            r.0
        })
    };
    for n in &mut nodes {
        n.action = rename(&n.action, &mut place);
        if let Control::Compare { a, b, .. } = &mut n.control {
            *a = place(*a);
            *b = place(*b);
        }
    }
    let interface = |r: &Reg| Reg(names.data[&r.0]);
    let c = Capability {
        nodes,
        dependencies: Vec::new(),
        data,
        constants: names.constants.clone(),
        inputs: op.inputs.iter().map(interface).collect(),
        outputs: op.outputs.iter().map(interface).collect(),
        steps: op.steps,
        memory: op.memory,
    };
    let callees = callees
        .into_iter()
        .map(|k| &op.graph.operations[k])
        .collect();
    (c, callees)
}
