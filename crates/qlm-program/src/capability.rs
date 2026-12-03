//! Content-addressed identity of operations, and libraries of them that merge without loss.
//!
//! **Identity is structural.** An operation's [`Id`] is the SHA-256 of its canonical form: its program,
//! interface, constants, step allowance, access to memory, the ids of the operations it calls, and the
//! version of the execution semantics ([`SEMANTICS`]). Same id: the same program. That two different
//! programs compute the same function is another claim, and nothing here makes it.
//!
//! **Canonical form** ([`canonical`]) removes only what cannot affect execution:
//! - nodes are numbered in the order execution can first reach them; unreachable nodes are dropped;
//! - data registers are numbered: arguments first, in order, then by first mention; data registers
//!   never mentioned are dropped. A constant register is known by its VALUE, so the order of the
//!   constants, duplicates and unused ones do not matter;
//! - operations never called are dropped and the rest numbered by first call;
//! - a comparison of a register with itself takes its `=` cell (registers hold numbers): it is written
//!   as `Always`.
//!
//! Operand order, instruction choice and the order of nodes' work are kept: they are the program.
//!
//! The canonical operation is executed in place of the original: same results, same failures, same
//! work (tested). A [`Library`] stores each distinct operation once, its calls as ids.

use crate::graph::{
    Action, Call, Control, GraphNode, Memory, Next, Operation, ProgramGraph, StepBound, MAX_DEPTH,
};
use qlm_alu::Value;
use qlm_step::{Instr, Operand, Target};
use qlm_store::Reg;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt;

/// The version of what executing a graph means (instructions, comparison cells, steps, allowances). Part
/// of every id: a change of meaning changes every identity.
pub const SEMANTICS: &str = "qlm-program/1";

/// The identity of an operation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Id([u8; 32]);

impl fmt::Display for Id {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}

impl fmt::Debug for Id {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self}")
    }
}

impl std::str::FromStr for Id {
    type Err = CapabilityError;
    fn from_str(s: &str) -> Result<Id, CapabilityError> {
        let bad = || CapabilityError::BadId(s.to_string());
        if s.len() != 64 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return Err(bad());
        }
        let mut id = [0; 32];
        for (i, b) in id.iter_mut().enumerate() {
            *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).map_err(|_| bad())?;
        }
        Ok(Id(id))
    }
}

/// Why an operation or a library is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CapabilityError {
    /// The operation is not well formed ([`Operation::is_valid`]).
    Invalid,
    /// Not the text of an id.
    BadId(String),
    /// An id that no entry of the library has.
    Unresolved(Id),
    /// An entry whose content does not have the id it is stored under.
    Mismatch { stored: Id, actual: Id },
    /// Dependencies deeper than operations may nest.
    TooDeep(Id),
    /// An entry's program calls a dependency it does not list, or lists one it does not call.
    Dependencies(Id),
}

/// An operation as stored: its program without the operations it calls, which are named by id (a call
/// of operation `j` is a call of `dependencies[j]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Capability {
    pub nodes: Vec<GraphNode>,
    pub dependencies: Vec<Id>,
    pub data: usize,
    pub constants: Vec<Value>,
    pub inputs: Vec<Reg>,
    pub output: Reg,
    pub steps: StepBound,
    pub memory: Memory,
}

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

/// The comparison cell order of a node's control, as `Always` where it cannot matter.
fn settled(control: &Control) -> Control {
    match control {
        Control::Compare { a, b, cells } if a == b => Control::Always(cells[1]),
        c => c.clone(),
    }
}

fn cells_mut(control: &mut Control) -> &mut [Option<Next>] {
    match control {
        Control::Always(t) => std::slice::from_mut(t),
        Control::Compare { cells, .. } => cells,
    }
}

/// Renames the registers of `action` with `name`, in a fixed order of mention (reads, then the write).
fn rename(action: &Action, name: &mut impl FnMut(Reg) -> Reg) -> Action {
    let operand = |o: &Operand, name: &mut dyn FnMut(Reg) -> Reg| match o {
        Operand::Reg(r) => Operand::Reg(name(*r)),
        lit => lit.clone(),
    };
    match action {
        Action::Call(c) => {
            let args = c.args.iter().map(|r| name(*r)).collect();
            Action::Call(Call {
                operation: c.operation,
                dst: name(c.dst),
                args,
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
fn skeleton(op: &Operation) -> (Capability, Vec<&Operation>) {
    // nodes, in the order execution can first reach them
    let mut order = vec![0];
    let mut at = 0;
    while at < order.len() {
        for t in cells_mut(&mut settled(&op.graph.nodes[order[at]].control))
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
    for r in op.inputs.iter().chain([&op.output]) {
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
        let mut control = settled(&node.control);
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
        output: interface(&op.output),
        steps: op.steps,
        memory: op.memory,
    };
    let callees = callees
        .into_iter()
        .map(|k| &op.graph.operations[k])
        .collect();
    (c, callees)
}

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
                self.n(c.dst.0);
                self.n(c.args.len());
                c.args.iter().for_each(|r| self.n(r.0));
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
    /// The identity of this content.
    pub fn id(&self) -> Id {
        let mut b = Bytes(Sha256::new());
        b.text(SEMANTICS);
        b.n(self.nodes.len());
        for n in &self.nodes {
            b.action(&n.action);
            b.control(&n.control);
        }
        b.n(self.dependencies.len());
        for d in &self.dependencies {
            b.0.update(d.0);
        }
        b.n(self.data);
        b.n(self.constants.len());
        self.constants.iter().for_each(|v| b.value(v));
        b.n(self.inputs.len());
        self.inputs.iter().for_each(|r| b.n(r.0));
        b.n(self.output.0);
        for s in [self.steps.base, self.steps.per_unit, self.steps.max] {
            b.0.update(s.to_le_bytes());
        }
        b.text(match self.memory {
            Memory::None => "no memory",
            Memory::ReadOnly => "reads memory",
        });
        Id(b.0.finalize().into())
    }

    fn operation(&self, operations: Vec<Operation>) -> Operation {
        Operation {
            graph: ProgramGraph {
                nodes: self.nodes.clone(),
                operations,
            },
            data: self.data,
            constants: self.constants.clone(),
            inputs: self.inputs.clone(),
            output: self.output,
            steps: self.steps,
            memory: self.memory,
        }
    }
}

/// The identity of `op`.
pub fn id(op: &Operation) -> Result<Id, CapabilityError> {
    Library::new().insert(op)
}

/// The canonical form of `op`, its dependencies included.
pub fn canonical(op: &Operation) -> Result<Operation, CapabilityError> {
    let mut l = Library::new();
    let id = l.insert(op)?;
    l.get(id)
}

/// Operations by identity, each stored once, closed under dependency.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Library {
    entries: BTreeMap<Id, Capability>,
}

impl Library {
    pub fn new() -> Library {
        Library::default()
    }

    /// The number of distinct operations (dependencies included).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The entries, in order of id.
    pub fn entries(&self) -> impl Iterator<Item = (Id, &Capability)> {
        self.entries.iter().map(|(i, c)| (*i, c))
    }

    /// Adds `op` and everything it depends on; its identity.
    pub fn insert(&mut self, op: &Operation) -> Result<Id, CapabilityError> {
        if !op.is_valid() {
            return Err(CapabilityError::Invalid);
        }
        Ok(self.add(op))
    }

    fn add(&mut self, op: &Operation) -> Id {
        let (mut c, callees) = skeleton(op);
        let ids: Vec<Id> = callees.into_iter().map(|o| self.add(o)).collect();
        // callees that are the same operation become one dependency
        let mut kept: Vec<Id> = Vec::new();
        let map: Vec<usize> = (ids.iter())
            .map(|i| match kept.iter().position(|k| k == i) {
                Some(p) => p,
                None => {
                    kept.push(*i);
                    kept.len() - 1
                }
            })
            .collect();
        for n in &mut c.nodes {
            if let Action::Call(call) = &mut n.action {
                call.operation = map[call.operation];
            }
        }
        c.dependencies = kept;
        let id = c.id();
        self.entries.insert(id, c);
        id
    }

    /// The operation `id` names, with everything it depends on.
    pub fn get(&self, id: Id) -> Result<Operation, CapabilityError> {
        self.expand(id, MAX_DEPTH)
    }

    fn expand(&self, id: Id, depth: usize) -> Result<Operation, CapabilityError> {
        if depth == 0 {
            return Err(CapabilityError::TooDeep(id));
        }
        let c = (self.entries.get(&id)).ok_or(CapabilityError::Unresolved(id))?;
        let operations = (c.dependencies.iter())
            .map(|d| self.expand(*d, depth - 1))
            .collect::<Result<_, _>>()?;
        Ok(c.operation(operations))
    }

    /// Adds everything in `other`: nothing is renamed or rewritten, and an operation both have is one.
    /// Both are checked first; on an error nothing is added.
    pub fn merge(&mut self, other: &Library) -> Result<(), CapabilityError> {
        self.validate()?;
        other.validate()?;
        for (id, c) in &other.entries {
            self.entries.entry(*id).or_insert_with(|| c.clone());
        }
        Ok(())
    }

    /// A library read from elsewhere: refused unless every entry is canonical, has the id it is stored
    /// under, and finds everything it depends on.
    pub fn from_entries(
        entries: impl IntoIterator<Item = (Id, Capability)>,
    ) -> Result<Library, CapabilityError> {
        let l = Library {
            entries: entries.into_iter().collect(),
        };
        l.validate()?;
        Ok(l)
    }

    /// Checks every entry (see [`Library::from_entries`]).
    pub fn validate(&self) -> Result<(), CapabilityError> {
        for (stored, c) in &self.entries {
            let actual = c.id();
            if actual != *stored {
                return Err(CapabilityError::Mismatch {
                    stored: *stored,
                    actual,
                });
            }
            for d in &c.dependencies {
                if !self.entries.contains_key(d) {
                    return Err(CapabilityError::Unresolved(*d));
                }
            }
        }
        let mut levels = BTreeMap::new();
        for (id, c) in &self.entries {
            self.level(*id, &mut levels, MAX_DEPTH)?;
            // each entry against its direct dependencies' interfaces; their own are checked in turn
            let shallow = (c.dependencies.iter())
                .map(|d| self.entries[d].stand_in())
                .collect();
            let op = c.operation(shallow);
            if !op.is_valid() {
                return Err(CapabilityError::Invalid);
            }
            let (mut again, callees) = skeleton(&op);
            again.dependencies.clone_from(&c.dependencies);
            if callees.len() != c.dependencies.len() || again != *c {
                return Err(CapabilityError::Dependencies(*id));
            }
        }
        Ok(())
    }

    /// How deep the operations below `id` nest, remembering what is known.
    fn level(
        &self,
        id: Id,
        known: &mut BTreeMap<Id, usize>,
        left: usize,
    ) -> Result<usize, CapabilityError> {
        if left == 0 {
            return Err(CapabilityError::TooDeep(id));
        }
        if let Some(n) = known.get(&id) {
            return Ok(*n);
        }
        let mut n = 0;
        for d in &self.entries[&id].dependencies {
            n = n.max(1 + self.level(*d, known, left - 1)?);
        }
        if n >= MAX_DEPTH {
            return Err(CapabilityError::TooDeep(id));
        }
        known.insert(id, n);
        Ok(n)
    }
}

impl Capability {
    /// A valid operation with this one's interface and memory access, for checking its callers.
    fn stand_in(&self) -> Operation {
        let read = Action::Instr(match self.memory {
            Memory::ReadOnly => Instr::Read {
                dst: self.output,
                addr: Operand::Reg(self.output),
            },
            Memory::None => Instr::Write {
                target: Target::Reg(self.output),
                src: Operand::Reg(self.output),
            },
        });
        Operation {
            graph: ProgramGraph::new(vec![GraphNode {
                action: read,
                control: Control::Always(Some(Next::Halt)),
            }]),
            data: self.data,
            constants: self.constants.clone(),
            inputs: self.inputs.clone(),
            output: self.output,
            steps: self.steps,
            memory: self.memory,
        }
    }
}
