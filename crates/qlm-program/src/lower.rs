//! The inverse of [`ProgramGraph::to_rules`]: a rule set as one operation, so that a program held as rules runs through
//! the one graph executor. Nothing is searched, guessed or simplified: a rule set whose control a graph cannot state
//! exactly is refused.
//!
//! Every rule becomes one node, which performs the rule's instruction. Its control is what the rules of the label it
//! goes to say: one untested rule, or the three outcomes of ONE comparison (a missing outcome stays an empty cell, so
//! reaching it is still an error). Literals become constants of the frame, as the stored form of a graph requires.
//!
//! Rules can halt at different labels, and a graph has no labels. Each declared [`Exit`] therefore writes its code to
//! one further register, which is the operation's first output. That write is one step: a run of the rules that takes
//! `n` steps takes `n + 1` here, and the operation's allowance is one more than the caller's, so both forms admit the
//! same runs. One difference remains: a graph compares numbers only, so rules that compare references fail here.

use crate::graph::{Action, Control, GraphNode, Memory, Next, Operation, ProgramGraph, StepBound};
use crate::step::{Instr, Operand, Target};
use crate::store::Reg;
use crate::{Rel, Rule};
use qlm_alu::Value;
use std::collections::BTreeMap;

/// The registers a rule set runs over, and its step allowance (`HALT` included).
#[derive(Clone, Copy, Debug)]
pub struct Frame<'a> {
    pub registers: usize,
    pub inputs: &'a [Reg],
    pub outputs: &'a [Reg],
    pub steps: u64,
}

/// A label the rules may halt at, and the code that says so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exit<'a> {
    pub label: &'a str,
    pub code: i64,
}

/// Why a rule set is not one operation. Rules are named by index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LowerError {
    /// The entry label does not have exactly one rule, untested, that does something.
    Entry,
    /// The rules of a label are not one untested rule or distinct outcomes of one comparison.
    Control(String),
    /// A rule halts at a label that is not a declared exit.
    Exit(usize),
    /// Two exits share a label or a code.
    Exits,
    /// A rule names a register outside the frame.
    Register(usize),
    /// The step allowance leaves no room for the exit's write.
    Steps,
    /// The rules make no valid operation (they write memory, or the interface is malformed).
    Operation,
}

impl std::fmt::Display for LowerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "rules as a program graph: {self:?}")
    }
}

impl std::error::Error for LowerError {}

struct Lowering<'a> {
    rules: &'a [Rule],
    labels: BTreeMap<&'a str, Vec<usize>>,
    /// Data registers: the frame's and the exit code's.
    data: usize,
    constants: Vec<Value>,
}

/// The operation `rules` state from `entry`: its first output is the code of the exit taken, then `frame.outputs`.
pub fn lower(
    rules: &[Rule],
    entry: &str,
    frame: Frame<'_>,
    exits: &[Exit<'_>],
) -> Result<Operation, LowerError> {
    let shared = |i: usize, e: &Exit<'_>| {
        (exits[..i].iter()).any(|x| x.label == e.label || x.code == e.code)
    };
    if exits.iter().enumerate().any(|(i, e)| shared(i, e)) {
        return Err(LowerError::Exits);
    }
    let mut labels: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, r) in rules.iter().enumerate() {
        labels.entry(&r.label).or_default().push(i);
    }
    let start = match labels.get(entry).map(Vec::as_slice) {
        Some(&[i]) if rules[i].tests.is_empty() && rules[i].instr != Instr::Halt => i,
        _ => return Err(LowerError::Entry),
    };
    let code = Reg(frame.registers);
    let mut lowering = Lowering {
        rules,
        labels,
        // no frame is this large, and a constant's register can always be numbered
        data: (frame.registers < isize::MAX as usize)
            .then(|| frame.registers + 1)
            .ok_or(LowerError::Operation)?,
        constants: Vec::new(),
    };
    // execution starts at node 0: the entry's rule changes places with the first
    let place = |i: usize| match i {
        i if i == start => 0,
        0 => start,
        i => i,
    };
    let mut nodes = Vec::with_capacity(rules.len());
    for at in 0..rules.len() {
        let i = place(at);
        let (action, control) = if rules[i].instr == Instr::Halt {
            let exit = (exits.iter())
                .find(|e| e.label == rules[i].next)
                .ok_or(LowerError::Exit(i))?;
            let write = Instr::Write {
                target: Target::Reg(code),
                src: Operand::Reg(lowering.constant(&Value::int(exit.code))),
            };
            (Action::Instr(write), Control::Always(Some(Next::Halt)))
        } else {
            let (written, read) = Action::Instr(rules[i].instr.clone()).registers();
            if written.iter().chain(&read).any(|r| r.0 >= frame.registers) {
                return Err(LowerError::Register(i));
            }
            let instr = lowering.instruction(&rules[i].instr);
            (
                Action::Instr(instr),
                lowering.control(&rules[i].next, place)?,
            )
        };
        nodes.push(GraphNode { action, control });
    }
    let steps = frame.steps.checked_add(1).ok_or(LowerError::Steps)?;
    let graph = ProgramGraph::new(nodes);
    let memory = match graph.reads_memory() {
        true => Memory::ReadOnly,
        false => Memory::None,
    };
    let op = Operation {
        graph,
        data: lowering.data,
        constants: lowering.constants,
        inputs: frame.inputs.to_vec(),
        outputs: [code].iter().chain(frame.outputs).copied().collect(),
        steps: StepBound {
            base: steps,
            per_unit: 0,
            max: steps,
        },
        memory,
    };
    let caller_code = frame.inputs.iter().chain(frame.outputs).any(|r| *r == code);
    (op.is_valid() && !caller_code)
        .then_some(op)
        .ok_or(LowerError::Operation)
}

impl Lowering<'_> {
    fn control(
        &mut self,
        label: &str,
        place: impl Fn(usize) -> usize,
    ) -> Result<Control, LowerError> {
        let bad = || LowerError::Control(label.to_string());
        let Some(at) = self.labels.get(label).cloned() else {
            return Ok(Control::Always(None));
        };
        let rules = self.rules;
        if let [only] = at[..] {
            if rules[only].tests.is_empty() {
                return Ok(Control::Always(Some(Next::Node(place(only)))));
            }
        }
        let at_first = at[0];
        let mut pair = None;
        let mut cells = [None; 3];
        for i in at {
            let [test] = rules[i].tests.as_slice() else {
                return Err(bad());
            };
            let operands = (&test.a, &test.b);
            if *pair.get_or_insert(operands) != operands {
                return Err(bad());
            }
            let cell = &mut cells[match test.rel {
                Rel::Lt => 0,
                Rel::Eq => 1,
                Rel::Gt => 2,
            }];
            if cell.replace(Next::Node(place(i))).is_some() {
                return Err(bad());
            }
        }
        let (a, b) = pair.ok_or_else(bad)?;
        let (a, b) = (self.register(a), self.register(b));
        let (a, b) = a.zip(b).ok_or(LowerError::Register(at_first))?;
        Ok(Control::Compare { a, b, cells })
    }

    /// The register an operand of a comparison is read from: a literal is a constant of the frame.
    fn register(&mut self, operand: &Operand) -> Option<Reg> {
        match operand {
            Operand::Reg(r) => (r.0 < self.data - 1).then_some(*r),
            Operand::Lit(value) => Some(self.constant(value)),
        }
    }

    /// The instruction with each literal read from its constant.
    fn instruction(&mut self, instr: &Instr) -> Instr {
        let mut read = |o: &Operand| match o {
            Operand::Lit(value) => Operand::Reg(self.constant(value)),
            register => register.clone(),
        };
        match instr {
            Instr::Read { dst, addr } => Instr::Read {
                dst: *dst,
                addr: read(addr),
            },
            Instr::Write { target, src } => Instr::Write {
                target: target.clone(),
                src: read(src),
            },
            Instr::Apply { op, dst, args } => Instr::Apply {
                op: *op,
                dst: *dst,
                args: args.iter().map(read).collect(),
            },
            Instr::Halt => Instr::Halt,
        }
    }

    fn constant(&mut self, value: &Value) -> Reg {
        let known = self.constants.iter().position(|c| c == value);
        let i = known.unwrap_or_else(|| {
            self.constants.push(value.clone());
            self.constants.len() - 1
        });
        Reg(self.data + i)
    }
}
