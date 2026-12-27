//! One member's decision: a pure function of its capability, its symbols, its limits and the Tokens it reads.
//!
//! A member sees the document's Tokens in the order the graph gives them, and nothing else: not the row below, and not
//! another member's decision. It returns what it decided, or that it abstained, with every place it read.
use super::{Limits, Refusal, ABSTAIN, EMIT, END};
use crate::cycle::selection::Visit;
use crate::lexical::Rows;
use crate::occurrence::ReadError;
use qlm_alu::Value as Cell;
use qlm_program::exec::{BitLimits, Failure, Projection, Work};
use qlm_program::graph::Operation;
use qlm_store::Address;
use qlm_wgraph::{basics::NodeId, occurrence::Occurrence, Graph};
use std::cell::{Cell as Slot, RefCell};
use std::collections::BTreeMap;

/// Why a member declined to decide. Its share goes back to the row below.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Abstention {
    /// The program answered the declared outcome [`ABSTAIN`].
    Declined,
    /// The program demanded the word of an occurrence that has no identity: its form was never known or was detached,
    /// or it is a sentence end.
    Unresolved(NodeId),
}

/// What a member decided.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The row of the word it emits.
    Emit(u32),
    /// The document ends: the row of the end.
    End(u32),
    Abstain(Abstention),
}

impl Outcome {
    /// The row decided, if the member decided.
    pub fn decided(&self) -> Option<u32> {
        match self {
            Outcome::Emit(w) | Outcome::End(w) => Some(*w),
            Outcome::Abstain(_) => None,
        }
    }
    /// The declared outcome code.
    pub fn code(&self) -> u32 {
        match self {
            Outcome::Emit(_) => EMIT,
            Outcome::End(_) => END,
            Outcome::Abstain(_) => ABSTAIN,
        }
    }
}

/// One execution of one member, with what it read.
#[derive(Clone, Debug)]
pub struct Decision {
    pub outcome: Outcome,
    /// The symbol it answered with: 0 for the end and an abstention.
    pub symbol: usize,
    /// Every occurrence in order with its symbol, if it has one.
    pub order: Vec<(NodeId, Option<usize>)>,
    /// The places demanded, in the order demanded.
    pub reads: Vec<usize>,
    pub steps: u64,
    pub trace: Vec<qlm_step::StepRecord>,
}

/// A member's own symbols, resolved against the frozen vocabulary at bind.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Symbols {
    /// The row of each declared symbol.
    pub(crate) rows: Vec<u32>,
    /// One-based symbol by vocabulary row. Zero means encounter order determines the symbol.
    pub(crate) by_row: Box<[u32]>,
}

/// What one member decides with: its operation, its symbols and its limits.
pub(crate) struct Member<'a> {
    pub(crate) op: &'a Operation,
    pub(crate) symbols: &'a Symbols,
    pub(crate) limits: Limits,
}

/// The document as every member reads it: the frozen rows and the Tokens in order.
pub(crate) struct Document<'a> {
    pub(crate) g: &'a Graph,
    pub(crate) rows: &'a Rows,
    pub(crate) width: usize,
    pub(crate) tokens: &'a [Occurrence],
}

/// Run one member over the document. A spent limit, the caller's cancellation, a failed execution and an outcome that is
/// not a declared pair refuse; a declined decision and a demand for an occurrence without identity abstain.
pub(crate) fn decide(
    m: &Member<'_>,
    d: &Document<'_>,
    visit: &mut Visit<'_>,
) -> Result<Decision, ReadError> {
    let (g, rows) = (d.g, d.rows);
    let declared = &m.symbols.rows;
    // symbols beyond the declared ones, in the order of first occurrence
    let mut met: Vec<NodeId> = Vec::new();
    let mut symbol_of: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut order = Vec::with_capacity(d.tokens.len());
    for o in d.tokens {
        let symbol = o.form.filter(|_| !o.boundary).map(|form| {
            *symbol_of.entry(form).or_insert_with(|| {
                let row = rows.row(g, form);
                let named =
                    row.and_then(|r| (m.symbols.by_row[r as usize] as usize).checked_sub(1));
                1 + named.unwrap_or_else(|| {
                    met.push(form);
                    declared.len() + met.len() - 1
                })
            })
        });
        order.push((o.token, symbol));
    }
    let mut reads = Vec::new();
    let mut unresolved = None;
    let view = |address: &Address| {
        let Address::Index(i) = address else {
            return None;
        };
        let place = usize::try_from(i).ok()?;
        let &(token, symbol) = order.get(place)?;
        reads.push(place);
        if symbol.is_none() {
            unresolved.get_or_insert(token);
        }
        symbol.map(Cell::int)
    };
    let Limits {
        result_bits,
        work_bits,
        store_bits,
        trace_bits,
    } = m.limits;
    let limits = BitLimits {
        result_bits,
        work_bits,
        store_bits,
    };
    let mut work = Work::new(m.op.steps.max);
    let (visit, stopped) = (RefCell::new(visit), Slot::new(None));
    let stop = || {
        if stopped.get().is_none() {
            stopped.set((visit.borrow_mut())(0, 0).err());
        }
        stopped.get().is_some()
    };
    let failed = |e: String| ReadError::Program(Refusal::Failed(e));
    let done = Projection { limits, trace_bits }
        .call(m.op, &[Cell::int(order.len())], &mut work, view, &stop)
        .map_err(|e| failed(format!("{e:?}")))?;
    if let Some(why) = stopped.get() {
        return Err(ReadError::Program(Refusal::Stopped(why)));
    }
    let (result, trace, steps) = (done.outcome, done.trace, work.used);
    let (outcome, symbol) = match unresolved {
        Some(token) => (Outcome::Abstain(Abstention::Unresolved(token)), 0),
        None => {
            let values = result.map_err(|e| {
                failed(match e {
                    Failure::Execution(e) => format!("{e:?}"),
                    e => format!("{e:?}"),
                })
            })?;
            outcome(&values, &met, m, d)?
        }
    };
    Ok(Decision {
        outcome,
        symbol,
        order,
        reads,
        steps,
        trace,
    })
}

/// The decision a declared pair of results states.
fn outcome(
    values: &[Cell],
    met: &[NodeId],
    m: &Member<'_>,
    d: &Document<'_>,
) -> Result<(Outcome, usize), ReadError> {
    let undeclared = || {
        ReadError::Program(Refusal::Undeclared {
            outcome: values[0].to_string(),
            symbol: values[1].to_string(),
        })
    };
    let number = |v: &Cell| v.to_string().parse::<usize>().ok();
    let pair = number(&values[0]).zip(number(&values[1]));
    let (code, symbol) = pair.ok_or_else(undeclared)?;
    let declared = &m.symbols.rows;
    let known = declared.len();
    let outcome = match (code as u64, symbol) {
        (o, 0) if o == u64::from(END) => Outcome::End(d.width as u32 - 1),
        (o, 0) if o == u64::from(ABSTAIN) => Outcome::Abstain(Abstention::Declined),
        (o, s) if o == u64::from(EMIT) && s > 0 && s <= known => Outcome::Emit(declared[s - 1]),
        (o, s) if o == u64::from(EMIT) && s > known => {
            let form = *met.get(s - 1 - known).ok_or_else(undeclared)?;
            let row = d.rows.row(d.g, form);
            Outcome::Emit(row.ok_or(ReadError::Program(Refusal::NoRow(form)))?)
        }
        _ => return Err(undeclared()),
    };
    Ok((outcome, symbol))
}
