//! Program graphs: the node-and-table form in which programs are acquired, and its exact
//! correspondence with rules.
//!
//! A program is a list of nodes. Node `i` executes one instruction (any [`Instr`] except `HALT`),
//! then chooses its successor by its [`Control`]: always the same successor, or a comparison of
//! two registers whose three outcomes (`<`, `=`, `>`) each have a cell. A cell names a node or
//! halts. A cell may be EMPTY: the case was never observed, and reaching it is an error (no
//! rule), never a guess. Execution starts at node 0.
//!
//! [`ProgramGraph::to_rules`] gives the rule set that the rule executor runs. Labels are derived
//! from node positions only (`start`, `n0`, `n1`, ...): they carry no meaning. Node `i`'s cell
//! for relation `r` becomes `IF n<i> [a r b] THEN <instruction of the cell's node> GOTO n<that>`
//! (or `HALT`). Nothing here knows any task or algorithm.

use crate::{Rel, Rule, Test};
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

/// One node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphNode {
    pub instr: Instr,
    pub control: Control,
}

/// A program graph.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct ProgramGraph {
    pub nodes: Vec<GraphNode>,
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
}

const RELS: [Rel; 3] = [Rel::Lt, Rel::Eq, Rel::Gt];

fn label(i: usize) -> String {
    format!("n{i}")
}

impl ProgramGraph {
    /// Checks the structure (not behaviour).
    pub fn validate(&self) -> Result<(), GraphError> {
        if self.nodes.is_empty() {
            return Err(GraphError::Empty);
        }
        for (i, n) in self.nodes.iter().enumerate() {
            if n.instr == Instr::Halt {
                return Err(GraphError::HaltInstruction(i));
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

    /// The equivalent rule set (start label `start`). Empty cells give no rule.
    pub fn to_rules(&self) -> Result<Vec<Rule>, GraphError> {
        self.validate()?;
        let step = |next: Next| -> (Instr, String) {
            match next {
                Next::Halt => (Instr::Halt, "halt".to_string()),
                Next::Node(j) => (self.nodes[j].instr.clone(), label(j)),
            }
        };
        let mut rules = vec![Rule {
            label: "start".into(),
            tests: vec![],
            instr: self.nodes[0].instr.clone(),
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
