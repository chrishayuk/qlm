//! Behaviour rows: what an operator DOES, as a table of its own executions.
//!
//! A [`Row`] is one operator observed with all its arguments but one fixed: for every value `w` of
//! the free argument in a caller-supplied [`Domain`], the output of `op(known.., w, ..known)`,
//! indexed by output. It is an inverse image read off executions: nothing supplies an inverse of
//! any operator, the ALU's included, and a row says nothing about values outside its domain.
//!
//! Rows are generic experimental machinery for mechanisms that reason backwards from a goal (see
//! [`crate::subgoal`]).
//! Nothing in the acquisition stages uses them unless a caller does.
//!
//! **Cost** is drawn from the caller's [`Meter`], like the term search's: each execution is one
//! step plus the steps of the call it makes, and a row is one expansion per
//! [`RowPlan::executions_per_expansion`] executions (rounded up). A row is built once and kept;
//! at most [`RowPlan::max_rows`] rows are kept.

use crate::budget::{Meter, Spent};
use crate::eval;
use crate::term::Operator;
use qlm_program::graph::{Memory, Operation};
use std::collections::{BTreeMap, HashMap};

/// The integers `lo ..= hi` a free argument ranges over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Domain {
    pub lo: i64,
    pub hi: i64,
}

impl Domain {
    /// The number of values (0 when `hi < lo`).
    pub fn len(&self) -> u64 {
        if self.hi < self.lo {
            return 0;
        }
        (self.hi as i128 - self.lo as i128 + 1) as u64
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The widest domain accepted (a limit of the engine).
pub const MAX_DOMAIN: u64 = 1 << 24;

/// Limits of a table of rows; all supplied by the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowPlan {
    pub domain: Domain,
    /// Executions charged as one expansion.
    pub executions_per_expansion: u64,
    /// Most rows kept.
    pub max_rows: usize,
}

/// Why there is no row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowError {
    /// The domain is empty or wider than [`MAX_DOMAIN`], or `executions_per_expansion` is 0.
    Plan,
    /// The operator is not one the search can evaluate, or calls an operation that is not given.
    Operator,
    /// The free position or the number of known arguments does not fit the operator.
    Arguments,
    /// The caller's budget is spent; the row is not kept and what it used stays charged.
    Spent(Spent),
    /// `max_rows` rows are already kept.
    Full,
}

/// One operator with one argument free: for each output, the free argument's values giving it, in
/// ascending order. Values of the free argument on which the operator is undefined are in no entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Row(BTreeMap<i64, Vec<i64>>);

impl Row {
    /// The free argument's values that give `output` (none: the operator never gives it here).
    pub fn giving(&self, output: i64) -> &[i64] {
        self.0.get(&output).map_or(&[], Vec::as_slice)
    }

    /// The outputs observed, ascending, each with the values giving it.
    pub fn outputs(&self) -> impl Iterator<Item = (i64, &[i64])> {
        self.0.iter().map(|(o, w)| (*o, w.as_slice()))
    }

    /// The number of values of the free argument on which the operator is defined.
    pub fn defined(&self) -> usize {
        self.0.values().map(Vec::len).sum()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Key {
    op: Operator,
    position: usize,
    known: Vec<i64>,
    /// Which memory, for an operator that reads memory.
    memory: Option<usize>,
}

/// What a table has cost so far (also charged to the meter).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowStats {
    pub rows: usize,
    pub executions: u64,
    pub expansions: u64,
    pub steps: u64,
}

/// Rows of the operators over `operations`, built on demand and kept.
pub struct Rows<'a> {
    operations: &'a [Operation],
    plan: RowPlan,
    rows: HashMap<Key, Row>,
    stats: RowStats,
}

impl<'a> Rows<'a> {
    pub fn new(operations: &'a [Operation], plan: RowPlan) -> Result<Rows<'a>, RowError> {
        if plan.domain.is_empty()
            || plan.domain.len() > MAX_DOMAIN
            || plan.executions_per_expansion == 0
        {
            return Err(RowError::Plan);
        }
        Ok(Rows {
            operations,
            plan,
            rows: HashMap::new(),
            stats: RowStats::default(),
        })
    }

    pub fn plan(&self) -> RowPlan {
        self.plan
    }

    pub fn stats(&self) -> RowStats {
        self.stats
    }

    /// Whether `op` reads memory (its rows then belong to one memory).
    pub fn reads(&self, op: Operator) -> Result<bool, RowError> {
        match op {
            Operator::Alu(_) => Ok(false),
            Operator::Read => Ok(true),
            Operator::Call(j) => (self.operations.get(j))
                .map(|o| o.memory != Memory::None)
                .ok_or(RowError::Operator),
        }
    }

    fn arity(&self, op: Operator) -> Result<usize, RowError> {
        match op {
            Operator::Alu(a) if eval::SUPPORTED.contains(&a) => Ok(2),
            Operator::Alu(_) => Err(RowError::Operator),
            Operator::Read => Ok(1),
            // a row is one value per execution on the whole memory: not an operation with several
            // results, nor one that reads only relative to a window
            Operator::Call(j) => (self.operations.get(j))
                .filter(|o| o.outputs.len() == 1 && o.memory != Memory::Window)
                .map(|o| o.inputs.len())
                .ok_or(RowError::Operator),
        }
    }

    /// The row of `op` with its argument number `position` free and the others, in order, `known`.
    /// `memory` is number `example` of the caller's memories; both matter only if `op` reads memory.
    pub fn row(
        &mut self,
        op: Operator,
        position: usize,
        known: &[i64],
        (example, memory): (usize, &[i64]),
        meter: &mut Meter,
    ) -> Result<&Row, RowError> {
        let arity = self.arity(op)?;
        if position >= arity || known.len() + 1 != arity {
            return Err(RowError::Arguments);
        }
        let key = Key {
            op,
            position,
            known: known.to_vec(),
            memory: self.reads(op)?.then_some(example),
        };
        if !self.rows.contains_key(&key) {
            if self.rows.len() >= self.plan.max_rows {
                return Err(RowError::Full);
            }
            let row = self.build(&key, memory, meter)?;
            self.stats.rows += 1;
            self.rows.insert(key.clone(), row);
        }
        Ok(&self.rows[&key])
    }

    fn build(&mut self, key: &Key, memory: &[i64], meter: &mut Meter) -> Result<Row, RowError> {
        let n = self.plan.domain.len();
        let expansions = n.div_ceil(self.plan.executions_per_expansion);
        if meter.expansions_left() < expansions {
            return Err(RowError::Spent(Spent::Expansions));
        }
        meter.expansions += expansions;
        self.stats.expansions += expansions;
        let mut args = key.known.clone();
        args.insert(key.position, 0);
        let mut row = BTreeMap::<i64, Vec<i64>>::new();
        let before = meter.work.used;
        for w in self.plan.domain.lo..=self.plan.domain.hi {
            args[key.position] = w;
            if !meter.work.step() {
                self.stats.steps += meter.work.used - before;
                return Err(RowError::Spent(Spent::Steps));
            }
            self.stats.executions += 1;
            let v = match key.op {
                Operator::Alu(op) => eval::apply(op, args[0], args[1]),
                Operator::Read => eval::read(memory, w),
                Operator::Call(j) => {
                    eval::call_one(&self.operations[j], &args, memory, &mut meter.work)
                }
            };
            if let Some(v) = v {
                row.entry(v).or_default().push(w);
            }
        }
        self.stats.steps += meter.work.used - before;
        // a call cut short by the aggregate limit looks undefined: do not keep such a row
        if meter.steps_left() == 0 {
            return Err(RowError::Spent(Spent::Steps));
        }
        Ok(Row(row))
    }
}
