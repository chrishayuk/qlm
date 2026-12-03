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
//! [`ProgramGraph::to_rules`] gives the rule set that the rule executor runs (for graphs without
//! calls; [`crate::exec`] runs any graph). Labels are derived
//! from node positions only (`start`, `n0`, `n1`, ...): they carry no meaning. Node `i`'s cell
//! for relation `r` becomes `IF n<i> [a r b] THEN <instruction of the cell's node> GOTO n<that>`
//! (or `HALT`). Nothing here knows any task or algorithm.

use crate::{Rel, Rule, Test};
use qlm_alu::Value;
use qlm_step::{Instr, Operand};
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

/// `dst := operations[operation](args)`: one step of the caller.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Call {
    pub operation: usize,
    pub dst: Reg,
    pub args: Vec<Reg>,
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

/// A program promoted to an operation: its graph, its own register frame (`data` writable
/// registers, zero unless they receive an argument, then read-only `constants`), the registers that
/// receive the arguments, the register holding the result when it halts, and its step allowance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Operation {
    pub graph: ProgramGraph,
    pub data: usize,
    pub constants: Vec<Value>,
    pub inputs: Vec<Reg>,
    pub output: Reg,
    pub steps: StepBound,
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
    /// A call names an operation that does not exist, or passes the wrong number of arguments.
    BadCall(usize),
    /// An operation is malformed (its own graph, or an interface register outside its frame).
    BadOperation(usize),
    /// The rule form has no calls ([`ProgramGraph::to_rules`]).
    HasCalls(usize),
}

const RELS: [Rel; 3] = [Rel::Lt, Rel::Eq, Rel::Gt];

fn label(i: usize) -> String {
    format!("n{i}")
}

impl Operation {
    /// Whether the operation is well formed: a valid graph, and its interface registers are data
    /// registers of its frame.
    pub fn is_valid(&self) -> bool {
        self.graph.validate().is_ok()
            && self.output.0 < self.data
            && self.inputs.iter().all(|r| r.0 < self.data)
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
        if self.nodes.is_empty() {
            return Err(GraphError::Empty);
        }
        if let Some(j) = self.operations.iter().position(|o| !o.is_valid()) {
            return Err(GraphError::BadOperation(j));
        }
        for (i, n) in self.nodes.iter().enumerate() {
            match &n.action {
                Action::Instr(Instr::Halt) => return Err(GraphError::HaltInstruction(i)),
                Action::Call(c)
                    if self
                        .operations
                        .get(c.operation)
                        .is_none_or(|o| o.inputs.len() != c.args.len()) =>
                {
                    return Err(GraphError::BadCall(i))
                }
                _ => {}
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
