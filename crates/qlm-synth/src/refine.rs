//! Counterexample-guided refinement with an Occam order.
//!
//! Search on the current examples with at most `k` nodes, starting from `k = 1`; when no program
//! of that size is found (ruled out, or the query's budget is spent), allow one more node. When a
//! program is found, check it exactly on the caller's pool; if it fails anywhere, add the
//! smallest failing example (by the caller's `size`) and search again. Every query is logged.

use crate::cache::CallStats;
use crate::exact;
use crate::search::{search, Config, Order, Stats, Status};
use crate::space::Space;
use crate::task::{check_limits, Example, InputError, Task};
use qlm_alu::Limits;
use qlm_program::exec::Work;
use qlm_program::graph::ProgramGraph;
use std::sync::atomic::AtomicBool;

/// Limits of an acquisition, all supplied by the caller.
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub max_nodes: usize,
    pub max_expansions_per_query: u64,
    /// Steps executed per query, those inside calls included (see [`Config`]).
    pub max_steps_per_query: u64,
    pub max_rounds: usize,
    /// ALU limits for exact acceptance.
    pub limits: Limits,
    /// The search's prior over consistent programs.
    pub order: Order,
    /// Calls remembered during each query (0: none). Changes no outcome.
    pub call_slots: usize,
}

/// One search query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Query {
    pub nodes: usize,
    pub examples: usize,
    pub status: Status,
    pub stats: Stats,
}

/// The result of an acquisition.
#[derive(Clone, Debug)]
pub struct Acquisition {
    /// A program reproducing every example used AND every pool example, if one was found.
    pub program: Option<ProgramGraph>,
    pub examples_used: Vec<Example>,
    pub queries: Vec<Query>,
}

/// Acquires a program for `task` from `initial` examples, refined against `pool`. A task or
/// example that does not fit its frame is refused.
pub fn acquire(
    task: &Task,
    space: &Space,
    initial: &[Example],
    pool: &[Example],
    plan: Plan,
    cancel: Option<&AtomicBool>,
) -> Result<Acquisition, InputError> {
    task.check_all(initial, pool)?;
    check_limits(plan.limits)?;
    let mut used = initial.to_vec();
    let mut queries = Vec::new();
    let mut k = 1;
    let mut rounds = 0;
    while k <= plan.max_nodes && rounds < plan.max_rounds {
        let config = Config {
            max_nodes: k,
            max_expansions: plan.max_expansions_per_query,
            max_steps: plan.max_steps_per_query,
            order: plan.order,
            call_slots: plan.call_slots,
        };
        let (status, found, stats) = search(task, space, &used, config, cancel)?;
        queries.push(Query {
            nodes: k,
            examples: used.len(),
            status,
            stats,
        });
        match (status, found) {
            (Status::Found, Some(program)) => {
                let mut work = Work::new(plan.max_steps_per_query);
                let mut failing: Option<&Example> = None;
                for e in pool.iter().chain(used.iter()) {
                    match exact::reproduces(task, &program, e, plan.limits, &mut work) {
                        Ok(true) => {}
                        Ok(false) if failing.is_some_and(|f| f.size <= e.size) => {}
                        Ok(false) => failing = Some(e),
                        Err(exact::WorkSpent) => {
                            // not judged: neither accepted nor refuted
                            queries.push(Query {
                                nodes: k,
                                examples: used.len(),
                                status: Status::OutOfBudget,
                                stats: Stats {
                                    expansions: 0,
                                    steps: work.used,
                                    calls: CallStats::default(),
                                },
                            });
                            return Ok(Acquisition {
                                program: None,
                                examples_used: used,
                                queries,
                            });
                        }
                    }
                }
                match failing {
                    None => {
                        return Ok(Acquisition {
                            program: Some(program),
                            examples_used: used,
                            queries,
                        })
                    }
                    Some(e) => used.push(e.clone()),
                }
                rounds += 1;
            }
            (Status::Cancelled, _) => break,
            _ => k += 1,
        }
    }
    Ok(Acquisition {
        program: None,
        examples_used: used,
        queries,
    })
}
