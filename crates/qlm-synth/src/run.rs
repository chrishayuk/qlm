//! Running every example on a PARTIAL program (nodes whose controls may be undecided, see
//! [`crate::partial`]) as far as it is determined.
//!
//! Each example keeps its own execution (registers, current node, steps used). [`advance`] runs
//! every unfinished example until it halts, fails, or reaches something undefined, and reports the
//! first example (in caller order) that is blocked and on what. Because all examples are advanced
//! after every choice, a choice is refuted by ANY example as soon as that example's execution
//! contradicts it, not only after the earlier examples have been completed.

use crate::cache::Calls;
use crate::eval;
use crate::partial::{Decision, PartialNode};
use crate::task::{Example, Task};
use qlm_program::exec::Work;
use qlm_program::graph::{Control, Next, Operation};

/// One example's execution.
#[derive(Clone, Debug)]
pub struct Run {
    pub regs: Vec<i64>,
    /// The node to execute next (== number of nodes: a node not yet defined).
    pub at: usize,
    pub steps: u64,
    pub done: bool,
    /// Waiting for the successor of node `at`, whose instruction has already executed.
    pub pending: bool,
}

impl Run {
    pub fn start(task: &Task, example: &Example) -> Run {
        Run {
            regs: example.registers(&task.frame),
            at: 0,
            steps: 0,
            done: false,
            pending: false,
        }
    }
}

/// What an example is waiting for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blocked {
    /// A node that does not exist yet.
    NewNode,
    /// The successor of node `node`, which the node's surviving controls do not determine.
    Successor { node: usize },
}

/// The state of all examples after advancing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Progress {
    /// Every example halted with its answer.
    Done,
    /// Some example failed: the partial program cannot be completed.
    Failed,
    /// Example `example` waits for `on` (the first blocked example).
    Blocked { example: usize, on: Blocked },
}

/// The cell of `control` taken in state `regs`.
pub fn cell(control: &Control, regs: &[i64]) -> usize {
    match control {
        Control::Always(_) => 0,
        Control::Compare { a, b, .. } => eval::cell(regs[a.0], regs[b.0]),
    }
}

/// Advances one example; `Ok(None)` when it halted correctly, `Ok(Some(b))` when blocked on `b`,
/// `Err(())` when it failed. Counts executed steps in `work`, those inside
/// calls included; fails when it is spent.
fn advance_one(
    task: &Task,
    operations: &[Operation],
    nodes: &[PartialNode],
    ex: &Example,
    run: &mut Run,
    work: &mut Work,
    calls: &mut Calls,
) -> Result<Option<Blocked>, ()> {
    loop {
        if !run.pending {
            let Some(node) = nodes.get(run.at) else {
                return Ok(Some(Blocked::NewNode));
            };
            eval::perform(
                &node.action,
                &mut run.regs,
                &ex.memory,
                operations,
                work,
                calls,
            )
            .ok_or(())?;
            run.steps += node.action.steps();
            if run.steps > ex.budget {
                return Err(());
            }
        }
        run.pending = false;
        match nodes[run.at].decide(&run.regs) {
            Decision::Follow(t) if follow(task, ex, run, t) => {}
            Decision::Follow(_) => return Err(()),
            Decision::Open => {
                run.pending = true;
                return Ok(Some(Blocked::Successor { node: run.at }));
            }
        }
        if run.done {
            return Ok(None);
        }
    }
}

/// Moves `run` to `t`; false when `t` is `HALT` without every answer of the example (a failure).
pub fn follow(task: &Task, ex: &Example, run: &mut Run, t: Next) -> bool {
    match t {
        Next::Halt if task.answered(ex, &run.regs) => run.done = true,
        Next::Halt => return false,
        Next::Node(j) => run.at = j,
    }
    run.pending = false;
    true
}

/// Advances every unfinished example (see the module documentation); `operations` are those the
/// nodes' calls refer to.
pub fn advance(
    task: &Task,
    operations: &[Operation],
    nodes: &[PartialNode],
    examples: &[Example],
    runs: &mut [Run],
    work: &mut Work,
    calls: &mut Calls,
) -> Progress {
    let mut first = None;
    for (i, (ex, run)) in examples.iter().zip(runs.iter_mut()).enumerate() {
        if run.done {
            continue;
        }
        match advance_one(task, operations, nodes, ex, run, work, calls) {
            Err(()) => return Progress::Failed,
            Ok(Some(on)) if first.is_none() => first = Some(Progress::Blocked { example: i, on }),
            Ok(_) => {}
        }
    }
    first.unwrap_or(Progress::Done)
}
