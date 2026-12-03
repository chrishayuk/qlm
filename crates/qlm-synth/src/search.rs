//! Exact-execution search for a [`ProgramGraph`] consistent with every example.
//!
//! The search runs the examples themselves on a PARTIAL graph (one whose cells may be empty) and
//! makes a choice only when an execution reaches something undefined:
//! - entering a node that does not exist yet: choose its action (from [`Space`]: an instruction,
//!   or a call of an operation the caller supplied), or a copy of
//!   a previously acquired program (a library block, see [`crate::library`]); a new node's
//!   control stays undecided, as the set of controls consistent with what examples do there
//!   ([`crate::partial`]); nodes are created in order of first use, which removes relabellings;
//! - leaving a node whose surviving controls do not determine the successor: choose it: `HALT`
//!   (only if the output register already holds that example's answer), an existing node, or a
//!   new node (while fewer than `max_nodes` exist); controls that contradict it are dropped.
//!
//! After EVERY choice all examples are advanced as far as the partial graph allows ([`crate::run`]),
//! and the choice is abandoned as soon as any example fails (an undefined instruction, the wrong
//! answer at `HALT`, its step budget exceeded). The next choice is the one the first blocked
//! example needs. Cells and nodes that no example reaches stay empty: the program says nothing
//! about cases it has not observed.
//!
//! Choices are tried in a fixed order, so the search is deterministic. It stops at the first
//! program found, when the expansion budget is spent, or when `cancel` is set.

use crate::cache::{CallStats, Calls};
use crate::partial::PartialNode;
use crate::run::{advance, follow, Blocked, Progress, Run};
use crate::space::Space;
use crate::task::{Example, InputError, Task};
use qlm_program::exec::Work;
use qlm_program::graph::{Next, ProgramGraph};
use std::sync::atomic::{AtomicBool, Ordering};

/// The order in which an open successor's candidates are tried: the learner's prior over
/// programs consistent with the same examples (it decides which one is found first).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// `HALT` (when the answer is already there), then existing nodes, then a new node.
    HaltFirst,
    /// A successor this node already uses (fewer distinct transitions: a shorter description),
    /// then `HALT`, then other existing nodes, then a new node.
    ReuseFirst,
}

/// Search limits and prior, all supplied by the caller.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub max_nodes: usize,
    /// Choices tried (a deterministic budget).
    pub max_expansions: u64,
    /// Steps executed, those inside calls included (a deterministic bound on the work: a choice
    /// that calls operations can cost far more than one that does not).
    pub max_steps: u64,
    pub order: Order,
    /// Calls remembered during the search (see [`crate::cache`]; 0: none). Changes no outcome.
    pub call_slots: usize,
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
    pub calls: CallStats,
}

struct Searcher<'a> {
    task: &'a Task,
    space: &'a Space,
    examples: &'a [Example],
    config: Config,
    cancel: Option<&'a AtomicBool>,
    nodes: Vec<PartialNode>,
    /// How many of `nodes` were copied from library blocks (not counted against `max_nodes`).
    copied: usize,
    stats: Stats,
    work: Work,
    calls: Calls,
    end: Option<Status>,
    found: Option<ProgramGraph>,
}

/// Searches for a graph reproducing every example: the outcome, the graph if found, counters. A
/// task or example that does not fit its frame is refused.
pub fn search(
    task: &Task,
    space: &Space,
    examples: &[Example],
    config: Config,
    cancel: Option<&AtomicBool>,
) -> Result<(Status, Option<ProgramGraph>, Stats), InputError> {
    task.check_all(examples, &[])?;
    let mut s = Searcher {
        task,
        space,
        examples,
        config,
        cancel,
        nodes: Vec::new(),
        copied: 0,
        stats: Stats::default(),
        work: Work::new(config.max_steps),
        calls: Calls::new(config.call_slots),
        end: None,
        found: None,
    };
    let runs = examples.iter().map(|e| Run::start(task, e)).collect();
    s.solve(runs);
    s.stats.steps = s.work.used;
    s.stats.calls = s.calls.stats;
    // a run cut short by the limit is not a refutation: nothing is ruled out
    let spent = s.work.used >= s.work.limit && s.found.is_none();
    let end = match s.end {
        None if spent => Status::OutOfBudget,
        end => end.unwrap_or(Status::Exhausted),
    };
    Ok((end, s.found, s.stats))
}

impl Searcher<'_> {
    /// Counts one choice; false when the search must stop.
    fn expand(&mut self) -> bool {
        if self.end.is_some() {
            return false;
        }
        self.stats.expansions += 1;
        if self.stats.expansions > self.config.max_expansions || self.work.used >= self.work.limit {
            self.end = Some(Status::OutOfBudget);
        } else if self.cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            self.end = Some(Status::Cancelled);
        }
        self.end.is_none()
    }

    /// Advances every example under the current partial program and makes the next choice.
    fn solve(&mut self, mut runs: Vec<Run>) {
        match advance(
            self.task,
            &self.space.operations,
            &self.nodes,
            self.examples,
            &mut runs,
            &mut self.work,
            &mut self.calls,
        ) {
            Progress::Failed => {}
            Progress::Done => {
                let nodes = self.nodes.iter().map(PartialNode::resolve).collect();
                self.found = Some(ProgramGraph {
                    nodes,
                    operations: self.space.operations.clone(),
                });
                self.end = Some(Status::Found);
            }
            Progress::Blocked {
                on: Blocked::NewNode,
                ..
            } => self.define_node(&runs),
            Progress::Blocked {
                example,
                on: Blocked::Successor { node },
            } => self.choose_successor(&runs, example, node),
        }
    }

    fn define_node(&mut self, runs: &[Run]) {
        let space = self.space;
        for action in &space.actions {
            if !self.expand() {
                return;
            }
            self.nodes
                .push(PartialNode::new(action.clone(), &space.controls));
            self.solve(runs.to_vec());
            self.nodes.pop();
            if self.end.is_some() {
                return;
            }
        }
        for block in &space.blocks {
            if !self.expand() {
                return;
            }
            let base = self.nodes.len();
            let placed = block.place(base);
            let len = placed.len();
            self.nodes.extend(
                placed
                    .into_iter()
                    .map(|n| PartialNode::new(n.action, &[n.control])),
            );
            self.copied += len;
            self.solve(runs.to_vec());
            self.copied -= len;
            self.nodes.truncate(base);
            if self.end.is_some() {
                return;
            }
        }
    }

    /// Chooses where example `i`, waiting at node `at`, goes next.
    fn choose_successor(&mut self, runs: &[Run], i: usize, at: usize) {
        let (ex, regs) = (&self.examples[i], &runs[i].regs);
        let halts = regs[self.task.output] == ex.output;
        let n = self.nodes.len();
        let fresh = usize::from(n - self.copied < self.config.max_nodes);
        let mut targets = match self.config.order {
            Order::HaltFirst => Vec::new(),
            Order::ReuseFirst => self.nodes[at].used(),
        };
        let rest = halts
            .then_some(Next::Halt)
            .into_iter()
            .chain((0..n + fresh).map(Next::Node));
        for t in rest {
            if !targets.contains(&t) {
                targets.push(t);
            }
        }
        targets.retain(|t| *t != Next::Halt || halts);
        for t in targets {
            let saved = self.nodes[at].clone();
            if self.nodes[at].commit(regs, t) {
                if !self.expand() {
                    return;
                }
                let mut next = runs.to_vec();
                if follow(self.task, ex, &mut next[i], t) {
                    self.solve(next);
                }
            }
            if self.end.is_some() {
                return;
            }
            self.nodes[at] = saved;
        }
    }
}
