//! Bottom-up search over [`crate::term`]s: fewest applications first, every kept term's values on all
//! examples retained, so a larger term costs one application.
//!
//! - A term that fails on any example (undefined, an allowance spent, a value beyond 64 bits) is dropped: without
//!   branches it cannot be part of a program consistent with them.
//! - Every application is one expansion; each example it is evaluated on is charged one step, and the steps of the
//!   call it makes ([`crate::cache`] saves physical work, never charged steps).
//! - [`Keep::Distinct`] keeps the first term for each tuple of values ([`crate::observe`]); [`Keep::Every`] keeps all.
//! - Terms of the last size are only compared with the answers, stopping at the first example that
//!   disagrees, and not kept.
//!
//! Operators, sizes and arguments are tried in a fixed order: the search is deterministic.
//!
//! [`acquire`] refines: a term that fits the examples in use is lowered and checked on the exact engine
//! against the whole pool; the smallest failing example is ADDED and the search starts again from
//! the leaves, so terms discarded as equal on fewer examples are reconsidered. One
//! [`Meter`] covers all of it.

use crate::budget::{Meter, Spent};
use crate::cache::{CallStats, Calls, MAX_ARGS};
use crate::eval;
use crate::exact;
use crate::observe::{Seen, Values, SEEN_BYTES};
use crate::space::SpaceError;
use crate::task::{check_limits, Example, InputError, Task};
use crate::term::{callable, lower, operators, Arena, Lowered, Operator, Term, TermId};
use qlm_alu::Limits;
use qlm_program::graph::{Memory, Operation};
use std::sync::atomic::{AtomicBool, Ordering};

/// The most applications in a term, and the most terms kept (limits of the engine).
pub const MAX_APPLICATIONS: usize = 32;
pub const MAX_TERMS: usize = 1 << 28;

/// Which terms are kept for building larger ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keep {
    Every,
    Distinct,
}

/// Limits of a term search, beside its [`Meter`]; all supplied by the caller.
#[derive(Clone, Copy, Debug)]
pub struct TermPlan {
    /// Most applications in a term (never more than the smallest step budget of an example).
    pub max_applications: usize,
    pub keep: Keep,
    /// Most terms kept.
    pub max_terms: usize,
    /// Most bytes held for kept terms, their values and their index.
    pub max_bytes: usize,
    /// Most examples added by refinement.
    pub max_rounds: usize,
    /// ALU limits for exact acceptance.
    pub limits: Limits,
    /// Calls remembered (0: none). Changes no outcome.
    pub call_slots: usize,
}

/// How a term search ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TermStatus {
    Found,
    /// Every term of at most `max_applications` was ruled out.
    Exhausted,
    Spent(Spent),
    /// `max_terms` or `max_bytes` reached.
    Full,
    Rounds,
    Cancelled,
    /// The term fits its examples in the search but not on the exact engine (never expected).
    Disagreed,
}

/// One search query, for the record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TermQuery {
    pub examples: usize,
    pub status: TermStatus,
    pub applications: usize,
    pub kept: usize,
    pub bytes: usize,
    pub expansions: u64,
    pub steps: u64,
    pub calls: CallStats,
}

/// The result of a term acquisition.
#[derive(Clone, Debug)]
pub struct TermAcquisition {
    pub program: Option<Lowered>,
    pub status: TermStatus,
    pub examples_used: Vec<Example>,
    pub queries: Vec<TermQuery>,
}

/// Why a term search is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TermError {
    Input(InputError),
    Space(SpaceError),
    /// The examples do not all give the same input registers, in the same order.
    InputsDiffer,
}

impl From<InputError> for TermError {
    fn from(e: InputError) -> TermError {
        TermError::Input(e)
    }
}

struct Search<'a> {
    task: &'a Task,
    examples: &'a [Example],
    operations: &'a [Operation],
    plan: TermPlan,
    meter: &'a mut Meter,
    cancel: Option<&'a AtomicBool>,
    calls: Calls,
    arena: Arena,
    values: Values,
    seen: Seen,
}

impl Search<'_> {
    fn bytes(&self) -> usize {
        let index = match self.plan.keep {
            Keep::Every => 0,
            Keep::Distinct => self.arena.len() * SEEN_BYTES,
        };
        self.arena.bytes() + self.values.bytes() + index
    }

    fn keep(&mut self, t: TermId, v: &[i64]) {
        self.values.push(v);
        if self.plan.keep == Keep::Distinct {
            self.seen.enter(t, v);
        }
    }

    /// The leaves: the inputs, then the constants.
    fn leaves(&mut self) -> Vec<TermId> {
        let mut out = Vec::new();
        let inputs: Vec<usize> = self.examples[0].inputs.iter().map(|p| p.0).collect();
        let mut all: Vec<(Term, Vec<i64>)> = Vec::new();
        for (i, r) in inputs.into_iter().enumerate() {
            let v = self.examples.iter().map(|e| e.inputs[i].1).collect();
            all.push((Term::Input(r), v));
        }
        for (i, c) in self.task.frame.constants.iter().enumerate() {
            all.push((Term::Constant(i), vec![*c; self.examples.len()]));
        }
        for (t, v) in all {
            if self.plan.keep == Keep::Distinct && self.seen.find(&self.values, &v).is_some() {
                continue;
            }
            let id = self.arena.leaf(t);
            self.keep(id, &v);
            out.push(id);
        }
        out
    }

    /// The operator's value on example `e`, or `None`; charges its steps.
    fn value(&mut self, op: Operator, args: &[i64], e: usize) -> Option<i64> {
        let work = &mut self.meter.work;
        if !work.step() {
            return None;
        }
        let memory = &self.examples[e].memory;
        match op {
            Operator::Alu(op) => eval::apply(op, args[0], args[1]),
            Operator::Read => eval::read(memory, args[0]),
            Operator::Call(j) => {
                let op = &self.operations[j];
                match op.memory {
                    Memory::None => self
                        .calls
                        .call(j, args, work, |w| eval::call_one(op, args, &[], w)),
                    // the example names the memory the call reads
                    Memory::ReadOnly if args.len() < MAX_ARGS => {
                        let mut key = [0; MAX_ARGS];
                        key[..args.len()].copy_from_slice(args);
                        key[args.len()] = e as i64;
                        (self.calls).call(j, &key[..=args.len()], work, |w| {
                            eval::call_one(op, args, memory, w)
                        })
                    }
                    // an operation that needs a window, or has several results, gives none here
                    _ => self
                        .calls
                        .forgotten(|| eval::call_one(op, args, memory, work)),
                }
            }
        }
    }

    /// The term for `op` applied to `args`, if it fits every answer; otherwise its values are left in
    /// `out` (false: it fails on some example, or, with `goal`, disagrees with some answer).
    fn evaluate(&mut self, op: Operator, args: &[TermId], goal: bool, out: &mut Vec<i64>) -> bool {
        out.clear();
        let mut a = [0i64; MAX_ARGS];
        let mut long;
        for e in 0..self.examples.len() {
            let given: &[i64] = if args.len() <= MAX_ARGS {
                for (x, t) in a.iter_mut().zip(args) {
                    *x = self.values.get(*t)[e];
                }
                &a[..args.len()]
            } else {
                long = args
                    .iter()
                    .map(|t| self.values.get(*t)[e])
                    .collect::<Vec<_>>();
                &long
            };
            match self.value(op, given, e) {
                Some(v) if !goal || v == self.examples[e].output => out.push(v),
                _ => return false,
            }
        }
        true
    }

    fn run(&mut self) -> (TermStatus, usize, Option<TermId>) {
        let operators = operators(self.task, self.operations);
        let mut levels = vec![self.leaves()];
        let mut v = Vec::with_capacity(self.examples.len());
        for n in 1..=self.plan.max_applications {
            let goal = n == self.plan.max_applications;
            let mut new = Vec::new();
            for &op in &operators {
                let k = op.arity(self.operations);
                let mut sizes = vec![0; k];
                sizes[k - 1] = n - 1;
                let mut more = true;
                while more {
                    let now = sizes.clone();
                    more = next_split(&mut sizes);
                    let sizes = now;
                    if sizes.iter().any(|s| levels[*s].is_empty()) {
                        continue;
                    }
                    let mut at = vec![0usize; k];
                    let mut args: Vec<TermId> = sizes.iter().map(|s| levels[*s][0]).collect();
                    loop {
                        if let Err(s) = self.meter.expand() {
                            return (TermStatus::Spent(s), n, None);
                        }
                        if self.meter.expansions.is_multiple_of(1024)
                            && self.cancel.is_some_and(|c| c.load(Ordering::Relaxed))
                        {
                            return (TermStatus::Cancelled, n, None);
                        }
                        if self.evaluate(op, &args, goal, &mut v) {
                            if goal || v.iter().zip(self.examples).all(|(x, e)| *x == e.output) {
                                let t = self.arena.apply(op, &args);
                                return (TermStatus::Found, n, Some(t));
                            }
                            if self.plan.keep == Keep::Every
                                || self.seen.find(&self.values, &v).is_none()
                            {
                                if self.arena.len() >= self.plan.max_terms
                                    || self.bytes() >= self.plan.max_bytes
                                {
                                    return (TermStatus::Full, n, None);
                                }
                                let t = self.arena.apply(op, &args);
                                self.keep(t, &v);
                                new.push(t);
                            }
                        }
                        // the next tuple of arguments, last one fastest
                        let mut j = k;
                        while j > 0 {
                            j -= 1;
                            let level = &levels[sizes[j]];
                            at[j] += 1;
                            if at[j] < level.len() {
                                args[j] = level[at[j]];
                                break;
                            }
                            at[j] = 0;
                            args[j] = level[0];
                            if j == 0 {
                                j = usize::MAX;
                                break;
                            }
                        }
                        if j == usize::MAX {
                            break;
                        }
                    }
                }
            }
            levels.push(new);
        }
        (TermStatus::Exhausted, self.plan.max_applications, None)
    }
}

/// The next way of writing the same total as as many sizes, in lexicographic order; false after the last.
/// The first is all zeros, then the total.
fn next_split(s: &mut [usize]) -> bool {
    let k = s.len();
    let mut rest = s[k - 1];
    for i in (0..k - 1).rev() {
        if rest > 0 {
            s[i] += 1;
            s[i + 1..].fill(0);
            s[k - 1] = rest - 1;
            return true;
        }
        rest += s[i];
    }
    false
}

/// Acquires a program for `task` from `initial` examples, refined against `pool`, using calls of
/// `operations`, within `meter` (see the module documentation).
pub fn acquire(
    task: &Task,
    operations: &[Operation],
    initial: &[Example],
    pool: &[Example],
    plan: TermPlan,
    meter: &mut Meter,
    cancel: Option<&AtomicBool>,
) -> Result<TermAcquisition, TermError> {
    task.check_all(initial, pool)?;
    task.one_output()?;
    check_limits(plan.limits)?;
    if let Some(op) = (task.vocabulary.ops.iter()).find(|o| !eval::SUPPORTED.contains(o)) {
        return Err(TermError::Space(SpaceError::Unsupported(*op)));
    }
    if let Some(j) = operations.iter().position(|o| !callable(task, o)) {
        return Err(TermError::Space(SpaceError::BadOperation(j)));
    }
    let regs = |e: &Example| e.inputs.iter().map(|p| p.0).collect::<Vec<_>>();
    if (initial.iter().chain(pool)).any(|e| regs(e) != regs(&initial[0])) {
        return Err(TermError::InputsDiffer);
    }
    // a term of n applications takes at most n steps
    let fewest = (initial.iter().chain(pool).map(|e| e.budget).min()).unwrap_or(0);
    let plan = TermPlan {
        max_applications: plan
            .max_applications
            .min(usize::try_from(fewest).unwrap_or(usize::MAX))
            .min(MAX_APPLICATIONS),
        max_terms: plan.max_terms.min(MAX_TERMS),
        ..plan
    };
    let mut used = initial.to_vec();
    let mut queries = Vec::new();
    let end = |program, status, used, queries| {
        Ok(TermAcquisition {
            program,
            status,
            examples_used: used,
            queries,
        })
    };
    loop {
        let before = *meter;
        let mut s = Search {
            task,
            examples: &used,
            operations,
            plan,
            meter,
            cancel,
            calls: Calls::new(plan.call_slots),
            arena: Arena::default(),
            values: Values::new(used.len()),
            seen: Seen::default(),
        };
        let (status, applications, found) = s.run();
        let record = TermQuery {
            examples: used.len(),
            status,
            applications,
            kept: s.arena.len(),
            bytes: s.bytes(),
            expansions: s.meter.expansions - before.expansions,
            steps: s.meter.work.used - before.work.used,
            calls: s.calls.stats,
        };
        queries.push(record);
        let Some(root) = found else {
            return end(None, status, used, queries);
        };
        let program = lower(task, &s.arena, operations, root)
            .map_err(|_| TermError::Space(SpaceError::BadOperation(0)))?;
        drop(s);
        let host = program.task(task);
        let mut failing: Option<&Example> = None;
        for e in pool.iter().chain(&used) {
            let ok = exact::reproduces(&host, &program.graph, e, plan.limits, &mut meter.work);
            match ok {
                Ok(true) => {}
                Ok(false) if failing.is_some_and(|f| f.size <= e.size) => {}
                Ok(false) => failing = Some(e),
                Err(exact::WorkSpent) => {
                    return end(None, TermStatus::Spent(Spent::Steps), used, queries)
                }
            }
        }
        match failing {
            None => return end(Some(program), TermStatus::Found, used, queries),
            Some(e) if used.contains(e) => {
                return end(None, TermStatus::Disagreed, used, queries);
            }
            Some(_) if used.len() - initial.len() >= plan.max_rounds => {
                return end(None, TermStatus::Rounds, used, queries);
            }
            Some(e) => {
                let e = e.clone();
                used.push(e);
            }
        }
    }
}
