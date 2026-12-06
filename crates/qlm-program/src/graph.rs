//! Program graphs: the node-and-table form in which programs are acquired, and its exact
//! correspondence with rules.
//!
//! A program is a list of nodes. Node `i` performs one [`Action`] (an instruction, any [`Instr`]
//! except `HALT`, or a [`Call`] of one of the graph's [`Operation`]s), then chooses its successor
//! by its [`Control`]: always the same successor, or a comparison of
//! two registers whose three outcomes (`<`, `=`, `>`) each have a cell. A cell names a node or
//! halts. A cell may be EMPTY: the case was never observed, and reaching it is an error (no
//! rule), never a guess. Execution starts at node 0.
//!
//! An [`Operation`] is a previously acquired program promoted to one action `dst := L(args)`: its
//! meaning is its own graph, executed exactly (see [`crate::exec`]), and it is carried by the
//! graph that uses it, as data. Nothing about what it computes is supplied.
//!
//! An operation has ONE OR MORE results (`dsts := L(args)`, its output registers in declared
//! order), and a call may give it a WINDOW onto the caller's memory ([`WindowRegs`], read-only):
//! see [`Call`] and [`Memory`].
//!
//! [`ProgramGraph::to_rules`] gives the rule set that the rule executor runs (for graphs without
//! calls; [`crate::exec`] runs any graph). Labels are derived
//! from node positions only (`start`, `n0`, `n1`, ...): they carry no meaning. Node `i`'s cell
//! for relation `r` becomes `IF n<i> [a r b] THEN <instruction of the cell's node> GOTO n<that>`
//! (or `HALT`). Nothing here knows any task or algorithm.

use crate::{Rel, Rule, Test};
use qlm_alu::Value;
use qlm_step::{Instr, Operand, Target};
use qlm_store::Reg;

/// Where a cell leads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Next {
    Node(usize),
    Halt,
}

/// How a node chooses its successor.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Control {
    /// One successor whatever the state (`None`: not yet observed).
    Always(Option<Next>),
    /// Compare registers `a` and `b`; `cells` are the successors for `<`, `=`, `>`.
    Compare {
        a: Reg,
        b: Reg,
        cells: [Option<Next>; 3],
    },
}

/// The three registers of the caller that hold a window at the moment of a call: the callee's
/// memory is then ONLY the cells `base + stride * i` of what the caller sees, for integer
/// `0 <= i < len`, each at address `i` (see `qlm_store::Window`). They are read when the call is
/// made and must hold integers, `len` not negative; they are not arguments (the callee does not
/// receive them, and the step allowance does not count them).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WindowRegs {
    pub base: Reg,
    pub stride: Reg,
    pub len: Reg,
}

/// `dsts := operations[operation](args)`: the operation's results, in the order it declares its
/// outputs, each written to its destination register (one destination per output, no two the
/// same). `window`: the part of the caller's memory the callee may read, if it is confined to one.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Call {
    pub operation: usize,
    pub dsts: Vec<Reg>,
    pub args: Vec<Reg>,
    pub window: Option<WindowRegs>,
}

impl Call {
    /// A call of an operation with one result, with no window: `dst := operations[operation](args)`.
    pub fn new(operation: usize, dst: Reg, args: Vec<Reg>) -> Call {
        Call {
            operation,
            dsts: vec![dst],
            args,
            window: None,
        }
    }
}

/// What a node does before choosing its successor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Action {
    Instr(Instr),
    Call(Call),
}

/// One node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphNode {
    pub action: Action,
    pub control: Control,
}

/// The step allowance of one call: `base + per_unit * (sum of |argument|)` steps of the callee
/// (its `HALT` included), and never more than `max`, so that one call is bounded work whatever its
/// arguments. Supplied by the caller with the operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StepBound {
    pub base: u64,
    pub per_unit: u64,
    pub max: u64,
}

impl StepBound {
    /// The allowance for arguments whose magnitudes sum to `units`.
    pub fn allowance(&self, units: u64) -> u64 {
        self.base
            .saturating_add(self.per_unit.saturating_mul(units))
            .min(self.max)
    }
}

/// What an operation may do with its caller's memory. Declared, checked against everything the
/// operation's program does (the operations it calls included), and part of what it is. No
/// operation writes its caller's memory, allocates in it, or sees the caller's registers other than
/// through its arguments.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Memory {
    /// Nothing: its results depend on its arguments alone. A call may not give it a window.
    #[default]
    None,
    /// Read what the call gives it: the window of the call, or without one everything the caller
    /// sees, at the caller's own addresses (the caller's whole memory, or the caller's own window if
    /// the caller is itself running in one). Never write it.
    ReadOnly,
    /// Read memory ONLY relative to a window: every call must give it one. Such an operation is
    /// relocatable: the same program serves any base and stride. Never write it.
    Window,
}

/// A program promoted to an operation: its graph, its own register frame (`data` writable
/// registers, zero unless they receive an argument, then read-only `constants`), the registers that
/// receive the arguments, the registers holding its results when it halts (at least one, no two the
/// same, in the order a call receives them), its step allowance, and its access to the caller's
/// memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Operation {
    pub graph: ProgramGraph,
    pub data: usize,
    pub constants: Vec<Value>,
    pub inputs: Vec<Reg>,
    pub outputs: Vec<Reg>,
    pub steps: StepBound,
    pub memory: Memory,
}

/// A program graph and the operations its calls refer to.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct ProgramGraph {
    pub nodes: Vec<GraphNode>,
    pub operations: Vec<Operation>,
}

/// A structural defect of a graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphError {
    Empty,
    /// A node's instruction is `HALT` (halting is a cell, not an instruction).
    HaltInstruction(usize),
    /// A cell names a node that does not exist.
    DanglingTarget {
        node: usize,
        target: usize,
    },
    /// A call names an operation that does not exist, passes the wrong number of arguments, or names
    /// the wrong number of destinations or the same destination twice.
    BadCall(usize),
    /// A call gives a window to an operation that declares no memory ([`Memory::None`]), or none to
    /// one that reads only relative to a window ([`Memory::Window`]).
    BadWindow(usize),
    /// An operation is malformed (its own graph, its registers, or its interface).
    BadOperation(usize),
    /// A node names a register that the frame does not have.
    BadRegister(usize),
    /// A node writes one of the frame's constants.
    WritesConstant(usize),
    /// Operations are nested more than [`MAX_DEPTH`] deep.
    TooDeep,
    /// The rule form has no calls ([`ProgramGraph::to_rules`]).
    HasCalls(usize),
}

/// The deepest nesting of operations accepted (a limit of the engine: execution and validation
/// recurse once per level).
pub const MAX_DEPTH: usize = 64;

const RELS: [Rel; 3] = [Rel::Lt, Rel::Eq, Rel::Gt];

fn label(i: usize) -> String {
    format!("n{i}")
}

impl Operation {
    /// Whether the operation is well formed: a valid graph that names only its frame's registers
    /// and writes no constant; interface registers that are data registers, no two arguments in
    /// the same one; at least one output, no two the same; no memory read that it does not declare.
    pub fn is_valid(&self) -> bool {
        self.fits(MAX_DEPTH - 1)
    }

    /// [`Operation::is_valid`], with at most `depth` further levels of operations below.
    fn fits(&self, depth: usize) -> bool {
        self.graph.validate_to(depth).is_ok()
            && !self.graph.writes_memory()
            && (self.memory != Memory::None || !self.graph.reads_memory())
            && self
                .graph
                .validate_frame(self.data, self.constants.len())
                .is_ok()
            && !self.outputs.is_empty()
            && self.outputs.iter().all(|r| r.0 < self.data)
            && distinct(&self.outputs)
            && self.inputs.iter().all(|r| r.0 < self.data)
            && distinct(&self.inputs)
    }
}

/// Whether no register is named twice.
fn distinct(regs: &[Reg]) -> bool {
    (1..regs.len()).all(|i| !regs[..i].contains(&regs[i]))
}

impl ProgramGraph {
    /// The defect of `call` at node `node`, if it does not fit the operation it names.
    fn check_call(&self, node: usize, call: &Call) -> Result<(), GraphError> {
        let fits = |o: &&Operation| {
            o.inputs.len() == call.args.len()
                && o.outputs.len() == call.dsts.len()
                && distinct(&call.dsts)
        };
        let op = (self.operations.get(call.operation))
            .filter(fits)
            .ok_or(GraphError::BadCall(node))?;
        match (op.memory, call.window) {
            (Memory::None, Some(_)) | (Memory::Window, None) => Err(GraphError::BadWindow(node)),
            _ => Ok(()),
        }
    }
}

impl ProgramGraph {
    /// A graph without operations.
    pub fn new(nodes: Vec<GraphNode>) -> ProgramGraph {
        ProgramGraph {
            nodes,
            operations: Vec::new(),
        }
    }

    /// Checks the structure (not behaviour), operations included.
    pub fn validate(&self) -> Result<(), GraphError> {
        self.validate_to(MAX_DEPTH)
    }

    fn validate_to(&self, depth: usize) -> Result<(), GraphError> {
        if depth == 0 && !self.operations.is_empty() {
            return Err(GraphError::TooDeep);
        }
        if self.nodes.is_empty() {
            return Err(GraphError::Empty);
        }
        if let Some(j) = (self.operations.iter()).position(|o| !o.fits(depth - 1)) {
            return Err(GraphError::BadOperation(j));
        }
        for (i, n) in self.nodes.iter().enumerate() {
            match &n.action {
                Action::Instr(Instr::Halt) => return Err(GraphError::HaltInstruction(i)),
                Action::Call(c) => self.check_call(i, c)?,
                Action::Instr(_) => {}
            }
            for t in n.cells().into_iter().flatten() {
                if let Next::Node(j) = t {
                    if j >= self.nodes.len() {
                        return Err(GraphError::DanglingTarget { node: i, target: j });
                    }
                }
            }
        }
        Ok(())
    }

    /// Checks every register the nodes name against a frame of `data` writable registers followed
    /// by `constants` read-only ones.
    pub fn validate_frame(&self, data: usize, constants: usize) -> Result<(), GraphError> {
        let total = data.saturating_add(constants);
        for (i, n) in self.nodes.iter().enumerate() {
            let (written, mut read) = n.action.registers();
            if let Control::Compare { a, b, .. } = &n.control {
                read.extend([*a, *b]);
            }
            if read.iter().chain(&written).any(|r| r.0 >= total) {
                return Err(GraphError::BadRegister(i));
            }
            if written.iter().any(|r| r.0 >= data) {
                return Err(GraphError::WritesConstant(i));
            }
        }
        Ok(())
    }

    /// Whether some node reads memory, itself or by calling an operation that does.
    pub fn reads_memory(&self) -> bool {
        self.nodes.iter().any(|n| match &n.action {
            Action::Instr(i) => matches!(i, Instr::Read { .. }),
            Action::Call(c) => {
                (self.operations.get(c.operation)).is_some_and(|o| o.memory != Memory::None)
            }
        })
    }

    /// Whether some node writes memory itself (no operation may).
    pub fn writes_memory(&self) -> bool {
        self.nodes.iter().any(|n| {
            let to_memory = |t: &Target| matches!(t, Target::Mem(_));
            matches!(&n.action, Action::Instr(Instr::Write { target, .. }) if to_memory(target))
        })
    }

    /// Whether some node calls an operation.
    pub fn has_calls(&self) -> bool {
        self.nodes
            .iter()
            .any(|n| matches!(n.action, Action::Call(_)))
    }

    /// The equivalent rule set (start label `start`). Empty cells give no rule. A graph with calls
    /// has none ([`GraphError::HasCalls`]); [`crate::exec`] runs it.
    pub fn to_rules(&self) -> Result<Vec<Rule>, GraphError> {
        self.validate()?;
        let instrs: Vec<Instr> = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| match &n.action {
                Action::Instr(instr) => Ok(instr.clone()),
                Action::Call(_) => Err(GraphError::HasCalls(i)),
            })
            .collect::<Result<_, _>>()?;
        let step = |next: Next| -> (Instr, String) {
            match next {
                Next::Halt => (Instr::Halt, "halt".to_string()),
                Next::Node(j) => (instrs[j].clone(), label(j)),
            }
        };
        let mut rules = vec![Rule {
            label: "start".into(),
            tests: vec![],
            instr: instrs[0].clone(),
            next: label(0),
        }];
        for (i, n) in self.nodes.iter().enumerate() {
            match &n.control {
                Control::Always(Some(t)) => {
                    let (instr, next) = step(*t);
                    rules.push(Rule {
                        label: label(i),
                        tests: vec![],
                        instr,
                        next,
                    });
                }
                Control::Always(None) => {}
                Control::Compare { a, b, cells } => {
                    for (rel, cell) in RELS.iter().zip(cells) {
                        if let Some(t) = cell {
                            let (instr, next) = step(*t);
                            let test = Test {
                                a: Operand::Reg(*a),
                                rel: *rel,
                                b: Operand::Reg(*b),
                            };
                            rules.push(Rule {
                                label: label(i),
                                tests: vec![test],
                                instr,
                                next,
                            });
                        }
                    }
                }
            }
        }
        Ok(rules)
    }
}

impl Action {
    /// The machine steps the action takes: one for an instruction; for a call, one per result (each
    /// is written by one `WRITE`).
    pub fn steps(&self) -> u64 {
        match self {
            Action::Instr(_) => 1,
            Action::Call(c) => c.dsts.len() as u64,
        }
    }

    /// The registers written (none, one, or a call's destinations) and the registers read (a call's
    /// arguments, then its window's).
    pub fn registers(&self) -> (Vec<Reg>, Vec<Reg>) {
        let reg = |o: &Operand| match o {
            Operand::Reg(r) => Some(*r),
            Operand::Lit(_) => None,
        };
        match self {
            Action::Call(c) => {
                let window = c.window.map(|w| [w.base, w.stride, w.len]);
                let read = c.args.iter().copied().chain(window.into_iter().flatten());
                (c.dsts.clone(), read.collect())
            }
            Action::Instr(Instr::Apply { dst, args, .. }) => {
                (vec![*dst], args.iter().filter_map(reg).collect())
            }
            Action::Instr(Instr::Read { dst, addr }) => {
                (vec![*dst], reg(addr).into_iter().collect())
            }
            Action::Instr(Instr::Write { target, src }) => {
                let (dst, addr) = match target {
                    Target::Reg(r) => (vec![*r], None),
                    Target::Mem(a) => (vec![], reg(a)),
                };
                (dst, addr.into_iter().chain(reg(src)).collect())
            }
            Action::Instr(Instr::Halt) => (vec![], vec![]),
        }
    }
}

impl GraphNode {
    /// Cell `c` (0 for `Always`; 0, 1, 2 for `<`, `=`, `>` of `Compare`), if it exists.
    pub fn cell(&self, c: usize) -> Option<Next> {
        match &self.control {
            Control::Always(t) if c == 0 => *t,
            Control::Compare { cells, .. } => cells.get(c).copied().flatten(),
            Control::Always(_) => None,
        }
    }

    /// The node's cells, in order (one for `Always`, three for `Compare`).
    pub fn cells(&self) -> Vec<Option<Next>> {
        match &self.control {
            Control::Always(t) => vec![*t],
            Control::Compare { cells, .. } => cells.to_vec(),
        }
    }
}
