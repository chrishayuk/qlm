//! Sub-goals and their refutation, from behaviour rows ([`crate::rows`]).
//!
//! A HYPOTHESIS is "the last step of the program is `op(known.., ?, ..known)`": an operator, the
//! position of the argument not yet known, and value vectors (one value per example) for the
//! others. Its SUB-GOAL is, per example, the set of values of the unknown argument for which the
//! operator gives a value the goal allows, read off the operator's rows. An example that allows no
//! value REFUTES the hypothesis within the rows' domain: no term whose values lie in the domain can
//! stand in the free position.
//!
//! A refutation is exact only inside the domain of the rows; with a bounded domain it is a
//! judgement about the values tried, not a proof. So this is an OPTIONAL mechanism: nothing in the
//! acquisition stages calls it, acceptance stays with the exact engine, and a caller that prunes by
//! it has chosen to. What to do with the surviving hypotheses (an order, a selection, a deeper
//! round) is the caller's: none of that is here.
//!
//! **Cost:** one expansion per hypothesis, plus the rows it needs (see [`crate::rows`]), all drawn
//! from the caller's one [`Meter`].

use crate::budget::{Meter, Spent};
use crate::rows::{RowError, Rows};
use crate::term::Operator;

/// What a goal allows on one example.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Allowed {
    One(i64),
    /// Two or more values, ascending and distinct.
    Any(Vec<i64>),
}

impl Allowed {
    /// From any list of values: `None` when it is empty.
    pub fn of(mut values: Vec<i64>) -> Option<Allowed> {
        values.sort_unstable();
        values.dedup();
        match values.len() {
            0 => None,
            1 => Some(Allowed::One(values[0])),
            _ => Some(Allowed::Any(values)),
        }
    }

    pub fn values(&self) -> &[i64] {
        match self {
            Allowed::One(v) => std::slice::from_ref(v),
            Allowed::Any(v) => v,
        }
    }

    pub fn allows(&self, v: i64) -> bool {
        self.values().binary_search(&v).is_ok()
    }
}

/// The goal of a program: its outputs on the examples.
pub fn target(outputs: &[i64]) -> Vec<Allowed> {
    outputs.iter().map(|o| Allowed::One(*o)).collect()
}

/// The sub-goal of one hypothesis: per example what the free argument may be, or `None` when some
/// example allows nothing (refuted). `known` holds one value vector per known argument, in argument
/// order; `memories` one memory per example (used by operators that read memory).
pub fn subgoal(
    rows: &mut Rows<'_>,
    op: Operator,
    position: usize,
    known: &[&[i64]],
    goal: &[Allowed],
    memories: &[&[i64]],
    meter: &mut Meter,
) -> Result<Option<Vec<Allowed>>, RowError> {
    if memories.len() != goal.len() || known.iter().any(|k| k.len() != goal.len()) {
        return Err(RowError::Arguments);
    }
    let mut out = Vec::with_capacity(goal.len());
    let mut fixed = vec![0; known.len()];
    for (e, allowed) in goal.iter().enumerate() {
        for (f, k) in fixed.iter_mut().zip(known) {
            *f = k[e];
        }
        let row = rows.row(op, position, &fixed, (e, memories[e]), meter)?;
        let values = (allowed.values().iter())
            .flat_map(|g| row.giving(*g).iter().copied())
            .collect();
        match Allowed::of(values) {
            None => return Ok(None),
            Some(a) => out.push(a),
        }
    }
    Ok(Some(out))
}

/// A hypothesis that the examples do not refute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hypothesis {
    pub op: Operator,
    pub position: usize,
    /// The known arguments, in argument order, as positions in the caller's list of value vectors.
    pub known: Vec<usize>,
    pub subgoal: Vec<Allowed>,
}

/// How often an operator's hypotheses survive.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Survival {
    pub hypotheses: u64,
    pub survivors: u64,
}

/// Which known value vectors hypotheses may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Known<'a> {
    /// Value vectors, one value per example.
    pub values: &'a [Vec<i64>],
    /// The first `leaves` of them are leaves. An operator with one known argument takes it from
    /// all of `values`; one with more takes them from the leaves only (their combinations grow
    /// as a power of the count).
    pub leaves: usize,
}

/// Every hypothesis for `goal` over `operators`, in a fixed order (operator, free position, known
/// arguments), with its sub-goal if it survives; and per operator how many were made and survived.
pub fn hypotheses(
    rows: &mut Rows<'_>,
    operators: &[(Operator, usize)],
    known: Known<'_>,
    goal: &[Allowed],
    memories: &[&[i64]],
    meter: &mut Meter,
) -> Result<(Vec<Hypothesis>, Vec<Survival>), RowError> {
    if known.leaves > known.values.len() {
        return Err(RowError::Arguments);
    }
    let (mut out, mut survival) = (Vec::new(), vec![Survival::default(); operators.len()]);
    for (o, &(op, arity)) in operators.iter().enumerate() {
        if arity == 0 {
            return Err(RowError::Arguments);
        }
        let pool = if arity == 2 {
            known.values.len()
        } else {
            known.leaves
        };
        for position in 0..arity {
            // every choice of the arity - 1 known arguments from the pool, last varying fastest
            let mut choice = vec![0usize; arity - 1];
            if pool == 0 && arity > 1 {
                continue;
            }
            loop {
                meter.expand().map_err(RowError::Spent)?;
                survival[o].hypotheses += 1;
                let vectors: Vec<&[i64]> =
                    choice.iter().map(|k| known.values[*k].as_slice()).collect();
                if let Some(subgoal) = subgoal(rows, op, position, &vectors, goal, memories, meter)?
                {
                    survival[o].survivors += 1;
                    out.push(Hypothesis {
                        op,
                        position,
                        known: choice.clone(),
                        subgoal,
                    });
                }
                let mut at = choice.len();
                while at > 0 && choice[at - 1] + 1 == pool {
                    choice[at - 1] = 0;
                    at -= 1;
                }
                if at == 0 {
                    break;
                }
                choice[at - 1] += 1;
            }
        }
    }
    Ok((out, survival))
}

/// For a caller that only wants a verdict on one step: whether it is refuted.
pub fn refuted(
    rows: &mut Rows<'_>,
    op: Operator,
    position: usize,
    known: &[&[i64]],
    goal: &[Allowed],
    memories: &[&[i64]],
    meter: &mut Meter,
) -> Result<bool, RowError> {
    subgoal(rows, op, position, known, goal, memories, meter).map(|s| s.is_none())
}

/// A budget error as the stages report it.
pub fn spent(e: RowError) -> Option<Spent> {
    match e {
        RowError::Spent(s) => Some(s),
        _ => None,
    }
}
