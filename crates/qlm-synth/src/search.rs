//! Exact-execution search for a [`ProgramGraph`] consistent with every example.
//!
//! The search runs the examples themselves on a PARTIAL graph (one whose cells may be empty) and
//! makes a choice only when an execution reaches something undefined:
//! - entering a node that does not exist yet: choose its instruction and control (from
//!   [`Space`]); nodes are therefore created in order of first use, which removes relabellings;
//! - reaching an empty cell: choose its successor: `HALT` (only if the output register already
//!   holds the example's answer), an existing node, or a new node (while fewer than
//!   `max_nodes` exist).
//!
//! Cells and nodes that no example reaches stay empty: the program says nothing about cases it
//! has not observed. An example fails when an instruction is undefined on it, when it halts with
//! the wrong answer, or when it exceeds its step budget; the search then backtracks. Examples are
//! taken in order: once one is reproduced, later choices only define parts it never used, so it
//! stays reproduced. A comparison whose three cells end up identical is skipped (`Always` with that
//! successor is the same program, and is searched).
//!
//! Choices are tried in a fixed order, so the search is deterministic. It stops at the first
//! program found, when the expansion budget is spent, or when `cancel` is set.

use crate::eval;
use crate::space::Space;
use crate::task::{Example, Task};
use qlm_program::graph::{Control, GraphNode, Next, ProgramGraph};
use std::sync::atomic::{AtomicBool, Ordering};

/// Search limits, all supplied by the caller.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub max_nodes: usize,
    /// Choices tried (a deterministic budget).
    pub max_expansions: u64,
}

/// How a search ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Found,
    /// Every program with at most `max_nodes` nodes was ruled out.
    Exhausted,
    OutOfBudget,
    Cancelled,
}

/// Counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub expansions: u64,
    pub steps: u64,
}

#[derive(Clone)]
struct Run {
    regs: Vec<i64>,
    at: usize,
    steps: u64,
}

struct Searcher<'a> {
    task: &'a Task,
    space: &'a Space,
    examples: &'a [Example],
    config: Config,
    cancel: Option<&'a AtomicBool>,
    graph: ProgramGraph,
    stats: Stats,
    end: Option<Status>,
    found: Option<ProgramGraph>,
}

/// Searches for a graph reproducing every example: the outcome, the graph if found, counters.
pub fn search(
    task: &Task,
    space: &Space,
    examples: &[Example],
    config: Config,
    cancel: Option<&AtomicBool>,
) -> (Status, Option<ProgramGraph>, Stats) {
    let mut s = Searcher {
        task,
        space,
        examples,
        config,
        cancel,
        graph: ProgramGraph::default(),
        stats: Stats::default(),
        end: None,
        found: None,
    };
    s.next_example(0);
    (s.end.unwrap_or(Status::Exhausted), s.found, s.stats)
}

/// The cell of `control` taken in state `regs`.
fn cell(control: &Control, regs: &[i64]) -> usize {
    match control {
        Control::Always(_) => 0,
        Control::Compare { a, b, .. } => eval::cell(regs[a.0], regs[b.0]),
    }
}

/// The cells of `control`, mutably.
fn cells_mut(control: &mut Control) -> &mut [Option<Next>] {
    match control {
        Control::Always(t) => std::slice::from_mut(t),
        Control::Compare { cells, .. } => cells,
    }
}

impl Searcher<'_> {
    /// Counts one choice; false when the search must stop.
    fn expand(&mut self) -> bool {
        if self.end.is_some() {
            return false;
        }
        self.stats.expansions += 1;
        if self.stats.expansions > self.config.max_expansions {
            self.end = Some(Status::OutOfBudget);
        } else if self.stats.expansions.is_multiple_of(4096)
            && self.cancel.is_some_and(|c| c.load(Ordering::Relaxed))
        {
            self.end = Some(Status::Cancelled);
        }
        self.end.is_none()
    }

    fn next_example(&mut self, i: usize) {
        if i == self.examples.len() {
            self.found = Some(self.graph.clone());
            self.end = Some(Status::Found);
            return;
        }
        let regs = self.examples[i].registers(&self.task.frame);
        self.explore(
            i,
            Run {
                regs,
                at: 0,
                steps: 0,
            },
        );
    }

    /// Continues example `i` from `run` until it ends or a choice is needed.
    fn explore(&mut self, i: usize, mut run: Run) {
        let ex = &self.examples[i];
        loop {
            if run.at == self.graph.nodes.len() {
                return self.define_node(i, run);
            }
            let node = &self.graph.nodes[run.at];
            if eval::execute(&node.instr, &mut run.regs, &ex.memory).is_none() {
                return;
            }
            run.steps += 1;
            self.stats.steps += 1;
            if run.steps > ex.budget {
                return;
            }
            let c = cell(&node.control, &run.regs);
            match node.cell(c) {
                Some(Next::Halt) => {
                    if run.regs[self.task.output] == ex.output {
                        self.next_example(i + 1);
                    }
                    return;
                }
                Some(Next::Node(j)) => run.at = j,
                None => return self.choose_cell(i, run, c),
            }
        }
    }

    fn define_node(&mut self, i: usize, run: Run) {
        let space = self.space;
        for instr in &space.instrs {
            for control in &space.controls {
                if !self.expand() {
                    return;
                }
                let node = GraphNode {
                    instr: instr.clone(),
                    control: control.clone(),
                };
                self.graph.nodes.push(node);
                self.explore(i, run.clone());
                self.graph.nodes.pop();
            }
        }
    }

    fn choose_cell(&mut self, i: usize, run: Run, c: usize) {
        let at = run.at;
        let halts = run.regs[self.task.output] == self.examples[i].output;
        let n = self.graph.nodes.len();
        let fresh = usize::from(n < self.config.max_nodes);
        let targets = halts
            .then_some(Next::Halt)
            .into_iter()
            .chain((0..n + fresh).map(Next::Node));
        for t in targets {
            let control = &mut self.graph.nodes[at].control;
            let compare = matches!(control, Control::Compare { .. });
            let others = cells_mut(control)
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != c);
            if compare && others.clone().all(|(_, x)| *x == Some(t)) {
                continue; // the same program as `Always(t)`, which is searched
            }
            if !self.expand() {
                return;
            }
            cells_mut(&mut self.graph.nodes[at].control)[c] = Some(t);
            match t {
                Next::Halt => self.next_example(i + 1),
                Next::Node(j) => self.explore(
                    i,
                    Run {
                        at: j,
                        ..run.clone()
                    },
                ),
            }
            if self.end.is_some() {
                return;
            }
            cells_mut(&mut self.graph.nodes[at].control)[c] = None;
        }
    }
}
