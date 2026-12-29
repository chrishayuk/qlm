//! The bytes an identity is the hash of (see [`crate::capability`]).
//!
//! Fields added to the interface since `qlm-program/1` was fixed enter the bytes ONLY WHERE THEY ARE
//! USED, after everything that was there before: a call's further destinations and its window after
//! its arguments, an operation's further outputs after its access to memory. An operation with one
//! output whose calls have one destination and no window has the bytes, and the id, it always had.

use super::{Capability, Id, SEMANTICS};
use crate::graph::{Action, Control, GraphNode, Memory, Next, Operation, StepBound};
use crate::step::{Instr, Operand, Target};
use crate::store::Reg;
use qlm_alu::Value;
use sha2::{Digest, Sha256};

/// An unambiguous byte form: every field tagged or of fixed length, every list and text with its length.
struct Bytes(Sha256);

impl Bytes {
    fn n(&mut self, n: usize) {
        self.0.update((n as u64).to_le_bytes());
    }
    fn text(&mut self, s: &str) {
        self.n(s.len());
        self.0.update(s.as_bytes());
    }
    fn value(&mut self, v: &Value) {
        // the kind as well as the text: 1 and true must differ
        let kind = match v {
            Value::Int(_) => "int",
            Value::Rat(_) => "rat",
            Value::Bool(_) => "bool",
            Value::Ref(_) => "ref",
            Value::Unknown(_) => "unknown",
        };
        self.text(kind);
        self.text(&v.to_string());
    }
    /// The first result, as it was always written. (A list with none is not well formed; it is
    /// still given bytes of its own, by `further`, so that any content has an id to be refused under.)
    fn first(&mut self, regs: &[Reg]) {
        self.n(regs.first().map_or(usize::MAX, |r| r.0));
    }
    /// The results after the first, where there is not exactly one.
    fn further(&mut self, regs: &[Reg]) {
        if regs.len() != 1 {
            self.text("further results");
            self.n(regs.len().saturating_sub(1));
            regs.iter().skip(1).for_each(|r| self.n(r.0));
        }
    }
    fn operand(&mut self, o: &Operand) {
        match o {
            Operand::Reg(r) => {
                self.text("reg");
                self.n(r.0);
            }
            Operand::Lit(v) => {
                self.text("lit");
                self.value(v);
            }
        }
    }
    fn action(&mut self, a: &Action) {
        match a {
            Action::Call(c) => {
                self.text("call");
                self.n(c.operation);
                self.first(&c.dsts);
                self.n(c.args.len());
                c.args.iter().for_each(|r| self.n(r.0));
                self.further(&c.dsts);
                if let Some(w) = c.window {
                    self.text("window");
                    [w.base, w.stride, w.len].iter().for_each(|r| self.n(r.0));
                }
            }
            Action::Instr(Instr::Apply { op, dst, args }) => {
                self.text("apply");
                self.text(op.name());
                self.n(dst.0);
                self.n(args.len());
                args.iter().for_each(|o| self.operand(o));
            }
            Action::Instr(Instr::Read { dst, addr }) => {
                self.text("read");
                self.n(dst.0);
                self.operand(addr);
            }
            Action::Instr(Instr::Write { target, src }) => {
                match target {
                    Target::Reg(r) => {
                        self.text("write-reg");
                        self.n(r.0);
                    }
                    Target::Mem(a) => {
                        self.text("write-mem");
                        self.operand(a);
                    }
                }
                self.operand(src);
            }
            Action::Instr(Instr::Halt) => self.text("halt"),
        }
    }
    fn control(&mut self, c: &Control) {
        let cell = |me: &mut Bytes, t: &Option<Next>| match t {
            None => me.text("empty"),
            Some(Next::Halt) => me.text("halt"),
            Some(Next::Node(j)) => {
                me.text("node");
                me.n(*j);
            }
        };
        match c {
            Control::Always(t) => {
                self.text("always");
                cell(self, t);
            }
            Control::Compare { a, b, cells } => {
                self.text("compare");
                self.n(a.0);
                self.n(b.0);
                cells.iter().for_each(|t| cell(self, t));
            }
        }
    }
}

impl Capability {
    /// The identity of this content (any content: what is not well formed is refused elsewhere).
    pub fn id(&self) -> Id {
        encoded(
            &self.nodes,
            self.dependencies.iter().copied(),
            self.data,
            &self.constants,
            &self.inputs,
            &self.outputs,
            self.steps,
            self.memory,
        )
    }
}

/// Caller has validated the operation tree. Preserve every slot in order,
/// even repeated or unused ones. No cloning and no canonicalisation.
pub(super) fn raw(op: &Operation) -> Id {
    encoded(
        &op.graph.nodes,
        op.graph.operations.iter().map(raw),
        op.data,
        &op.constants,
        &op.inputs,
        &op.outputs,
        op.steps,
        op.memory,
    )
}

#[allow(clippy::too_many_arguments)]
fn encoded(
    nodes: &[GraphNode],
    dependencies: impl ExactSizeIterator<Item = Id>,
    data: usize,
    constants: &[Value],
    inputs: &[Reg],
    outputs: &[Reg],
    steps: StepBound,
    memory: Memory,
) -> Id {
    let mut b = Bytes(Sha256::new());
    b.text(SEMANTICS);
    b.n(nodes.len());
    for n in nodes {
        b.action(&n.action);
        b.control(&n.control);
    }
    b.n(dependencies.len());
    for d in dependencies {
        b.0.update(d.0);
    }
    b.n(data);
    b.n(constants.len());
    constants.iter().for_each(|v| b.value(v));
    b.n(inputs.len());
    inputs.iter().for_each(|r| b.n(r.0));
    b.first(outputs);
    for s in [steps.base, steps.per_unit, steps.max] {
        b.0.update(s.to_le_bytes());
    }
    b.text(match memory {
        Memory::None => "no memory",
        Memory::ReadOnly => "reads memory",
        Memory::Window => "reads a window",
    });
    b.further(outputs);
    Id(b.0.finalize().into())
}
