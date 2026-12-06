//! Choosing which capabilities to offer a search, by what they DO on the task's examples: never a name, only
//! executions. A rule scores each capability by the share of the probe examples that some binding of its
//! arguments explains; the best `keep` are selected, ties in the caller's order. Deterministic.
//!
//! - [`Rule::Direct`]: its value on the inputs is the answer.
//! - [`Rule::Pair`]: it is the first or the second of a chain `second(.. first(inputs) ..)` whose value is the
//!   answer, counted until the first example that disagrees; a first operation undefined on some probe is passed over.
//!
//! Every application of an operation to a binding is one expansion of the caller's [`Meter`], and each execution
//! is charged its steps plus one, within `max_steps`. When that is spent before every capability was probed the
//! scores are INCOMPLETE and not used: the caller's order stands, and the selection says so.
//! A rule sees compositions of at most two operations: what is only useful deeper scores by chance.

use crate::budget::{Meter, Spent};
use crate::cache::{Calls, MAX_ARGS};
use crate::eval;
use crate::task::{Example, Task};
use crate::term::callable;
use qlm_program::exec::Work;
use qlm_program::graph::{Memory, Operation};

/// How capabilities are scored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    Direct,
    Pair,
}

/// What to select, all supplied by the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Select {
    pub rule: Rule,
    /// Most capabilities selected.
    pub keep: usize,
    /// Probe examples, spread evenly over the caller's list (first and last included).
    pub probes: usize,
    /// Most steps spent on probing, out of the meter's.
    pub max_steps: u64,
    /// Calls remembered (0: none). Changes no outcome.
    pub call_slots: usize,
}

/// What was selected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection {
    /// Positions of the selected operations, best first.
    pub chosen: Vec<usize>,
    /// Probe examples explained, by position (zero for all if `cut`).
    pub scores: Vec<u32>,
    pub probes: usize,
    /// An allowance was spent before the probing was complete.
    pub cut: Option<Cut>,
    pub expansions: u64,
    pub steps: u64,
}

/// Why probing stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cut {
    /// `max_steps` of [`Select`].
    Allowance,
    /// The caller's meter.
    Meter(Spent),
}

struct Prober<'a> {
    operations: &'a [Operation],
    examples: Vec<&'a Example>,
    meter: &'a mut Meter,
    work: Work,
    calls: Calls,
}

impl Prober<'_> {
    fn expand(&mut self) -> Result<(), Cut> {
        self.meter.expand().map_err(Cut::Meter)?;
        Ok(())
    }

    /// The value of operation `j` on `args` in example `e`; an error when the allowance is spent.
    fn run(&mut self, j: usize, args: &[i64], e: usize) -> Result<Option<i64>, Cut> {
        if !self.work.step() {
            return Err(Cut::Allowance);
        }
        let (op, memory, work) = (
            &self.operations[j],
            &self.examples[e].memory,
            &mut self.work,
        );
        let v = match op.memory {
            Memory::None => (self.calls).call(j, args, work, |w| eval::call_one(op, args, &[], w)),
            Memory::ReadOnly if args.len() < MAX_ARGS => {
                let mut key = [0; MAX_ARGS];
                key[..args.len()].copy_from_slice(args);
                key[args.len()] = e as i64;
                (self.calls).call(j, &key[..=args.len()], work, |w| {
                    eval::call_one(op, args, memory, w)
                })
            }
            // an operation that needs a window, or has several results, gives none here
            _ => (self.calls).forgotten(|| eval::call_one(op, args, memory, work)),
        };
        if v.is_none() && self.work.used >= self.work.limit {
            return Err(Cut::Allowance);
        }
        Ok(v)
    }

    fn inputs(&self, e: usize) -> Vec<i64> {
        self.examples[e].inputs.iter().map(|p| p.1).collect()
    }

    fn direct(&mut self, scores: &mut [u32]) -> Result<(), Cut> {
        let width = self.examples[0].inputs.len();
        for j in 0..self.operations.len() {
            let mut b = Bindings::new(self.operations[j].inputs.len(), width);
            while let Some(binding) = b.next() {
                self.expand()?;
                let mut ok = 0;
                for e in 0..self.examples.len() {
                    let v = self.inputs(e);
                    let args: Vec<i64> = binding.iter().map(|i| v[*i]).collect();
                    ok += u32::from(self.run(j, &args, e)? == Some(self.examples[e].output));
                }
                scores[j] = scores[j].max(ok);
            }
        }
        Ok(())
    }

    fn pair(&mut self, scores: &mut [u32]) -> Result<(), Cut> {
        let width = self.examples[0].inputs.len();
        let n = self.examples.len();
        let mut values: Vec<Vec<i64>> = (0..n).map(|e| self.inputs(e)).collect();
        for first in 0..self.operations.len() {
            let mut b = Bindings::new(self.operations[first].inputs.len(), width);
            while let Some(one) = b.next() {
                self.expand()?;
                let mut defined = true;
                for (e, v) in values.iter_mut().enumerate() {
                    v.truncate(width);
                    let args: Vec<i64> = one.iter().map(|i| v[*i]).collect();
                    match self.run(first, &args, e)? {
                        Some(x) => v.push(x),
                        // the rest is still run and charged: whether it is defined is not known beforehand
                        None => {
                            defined = false;
                            v.push(0);
                        }
                    }
                }
                if !defined {
                    continue;
                }
                for second in 0..self.operations.len() {
                    let mut b2 = Bindings::new(self.operations[second].inputs.len(), width + 1);
                    while let Some(two) = b2.next() {
                        if !two.contains(&width) {
                            continue;
                        }
                        self.expand()?;
                        let mut ok = 0;
                        for (e, v) in values.iter().enumerate() {
                            let args: Vec<i64> = two.iter().map(|i| v[*i]).collect();
                            if self.run(second, &args, e)? != Some(self.examples[e].output) {
                                break;
                            }
                            ok += 1;
                        }
                        scores[first] = scores[first].max(ok);
                        scores[second] = scores[second].max(ok);
                    }
                }
            }
        }
        Ok(())
    }
}

/// Every tuple of `k` positions below `n`, in lexicographic order.
struct Bindings {
    at: Vec<usize>,
    n: usize,
    started: bool,
}

impl Bindings {
    fn new(k: usize, n: usize) -> Bindings {
        Bindings {
            at: vec![0; k],
            n,
            started: false,
        }
    }

    fn next(&mut self) -> Option<&[usize]> {
        if !self.started {
            self.started = true;
            return (self.n > 0).then_some(&self.at);
        }
        for i in (0..self.at.len()).rev() {
            self.at[i] += 1;
            if self.at[i] < self.n {
                return Some(&self.at);
            }
            self.at[i] = 0;
        }
        None
    }
}

/// Why nothing can be selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectError {
    /// No example to probe.
    NoExamples,
    /// `probes` is 0: no probing was asked for (never raised to 1 for the caller).
    NoProbes,
    /// An example that the task refuses, or examples with different input registers.
    Examples,
    /// The task has several outputs: selection scores one value against one answer.
    SeveralOutputs,
    /// The operation at this position is one `task` may not call.
    NotCallable(usize),
}

/// Selects among `operations` for `task` from `examples` (see the module documentation). `probes`
/// above the number of examples means every example; `keep` of 0 selects nothing and `keep` above
/// the number of operations selects them all, ranked.
pub fn select(
    task: &Task,
    operations: &[Operation],
    examples: &[Example],
    select: Select,
    meter: &mut Meter,
) -> Result<Selection, SelectError> {
    if examples.is_empty() {
        return Err(SelectError::NoExamples);
    }
    if select.probes == 0 {
        return Err(SelectError::NoProbes);
    }
    if !task.further.is_empty() {
        return Err(SelectError::SeveralOutputs);
    }
    let regs = |e: &Example| e.inputs.iter().map(|p| p.0).collect::<Vec<_>>();
    if (examples.iter()).any(|e| task.check(e).is_err() || regs(e) != regs(&examples[0])) {
        return Err(SelectError::Examples);
    }
    if let Some(j) = operations.iter().position(|o| !callable(task, o)) {
        return Err(SelectError::NotCallable(j));
    }
    let probes = select.probes.min(examples.len());
    let spread = |i: usize| match probes {
        1 => 0,
        _ => i * (examples.len() - 1) / (probes - 1),
    };
    let (before, limit) = (*meter, meter.steps_left());
    let mut scores = vec![0; operations.len()];
    let mut p = Prober {
        operations,
        examples: (0..probes).map(|i| &examples[spread(i)]).collect(),
        work: Work::new(select.max_steps.min(limit)),
        calls: Calls::new(select.call_slots),
        meter,
    };
    let done = match select.rule {
        Rule::Direct => p.direct(&mut scores),
        Rule::Pair => p.pair(&mut scores),
    };
    let steps = p.work.used;
    meter.charge(0, steps);
    if done.is_err() {
        scores.fill(0);
    }
    let mut chosen: Vec<usize> = (0..operations.len()).collect();
    chosen.sort_by_key(|j| std::cmp::Reverse(scores[*j]));
    chosen.truncate(select.keep);
    Ok(Selection {
        chosen,
        scores,
        probes,
        cut: done.err(),
        expansions: meter.expansions - before.expansions,
        steps,
    })
}
