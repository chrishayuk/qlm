//! A capability as the occurrence read's policy: the third form.
//!
//! The policy names one operation of the checkpoint's capability library by content id. The operation reads the
//! document's Tokens in the order the graph's links give them and decides the next word, or that the document ends.
//! What it computes is model data: another program is another id, and nothing here changes.
//!
//! - **Argument:** the number of Tokens. **Memory:** cell `i` is the symbol of the `i`th Token's word, demanded
//!   through the executor's checked projection. Nothing else of the graph is visible.
//! - **Symbols:** `1..=k` are the policy's declared words, in its order. Each other word of the document takes the next
//!   number where it first occurs. A symbol stands for a form node, so two occurrences share one exactly when they
//!   share the form. The order is the sequence's, never the allocation's. An occurrence without a form (its identity
//!   was never known, or was detached) and a sentence end have no symbol: demanding one refuses the read.
//! - **Results:** an outcome ([`EMIT`] or [`END`]) and a symbol, which is 0 exactly when the document ends. Anything
//!   else is refused. A program that stops and one that gives up both answer [`END`]: the read cannot tell them apart.
//! - **Mixing:** the decided word takes `weight` of the mass through the shared proposal, over the row below. The
//!   weight is more than half, and a row in which another word is as likely is refused: a decision is the first word.
//! - **Stopping:** the caller's cancellation is asked before every step, through the reads' shared meter.
//! - **Identity:** a policy cannot change once made, so its content id covers what it decides with: its declaration and,
//!   once bound, the rows its symbols stand for.
use super::reuse::decimal;
use super::witness::sequence;
use super::{ReadError, NAME, RESIDUAL};
use crate::cycle::selection::{EligibilityError, Empty, Visit};
use crate::cycle::{Opens, Operator, Output, Physical, Selection};
use crate::lexical::Rows;
use crate::mix::Floor;
use crate::model_library::ModelLibrary;
use crate::state::{Graph, NodeId};
use qlm_alu::Value as Cell;
use qlm_program::capability::Id;
use qlm_program::exec::{BitLimits, Failure, Projection, Work};
use qlm_program::graph::{Memory, Operation};
use qlm_program::store::Address;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::cell::{Cell as Slot, RefCell};
use std::collections::BTreeMap;
use std::sync::Arc;

pub const VERSION: u32 = 4;
/// What evidence calls this policy form.
pub const FORM: &str = "program";
/// The outcomes a program may give.
pub const END: u32 = 0;
pub const EMIT: u32 = 1;

/// What the engine admits, whatever a policy declares. A read keeps the trace of one execution as its evidence, so its
/// trace may be longer than a scoped call's: 4,096 bits for each of the most steps. It is charged as held memory.
pub const MAX_TOKENS: usize = 512;
pub const MAX_STEPS: u64 = 1 << 17;
pub const MAX_FRAME: usize = 256;
pub const MAX_LIMITS: Limits = Limits {
    result_bits: 1 << 12,
    work_bits: 1 << 13,
    store_bits: 1 << 20,
    trace_bits: 1 << 29,
};
/// Nodes read for one Token: the Token, its predecessor and its form.
const NODES_PER_TOKEN: u64 = 3;
/// Values held for one Token: its place in the order, its form, its symbol and the symbol's row.
const HELD_PER_TOKEN: u64 = 8;

/// The numerical limits of one execution, all declared by the policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    pub result_bits: u64,
    pub work_bits: u64,
    pub store_bits: u64,
    pub trace_bits: u64,
}

impl Limits {
    fn within(&self, most: &Limits) -> bool {
        let pairs = [
            (self.result_bits, most.result_bits),
            (self.work_bits, most.work_bits),
            (self.store_bits, most.store_bits),
            (self.trace_bits, most.trace_bits),
        ];
        pairs.iter().all(|(x, most)| (1..=*most).contains(x))
    }
}

/// Why a program's decision was refused. The row is never the base's in its place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The program demanded the word of an occurrence that has no identity.
    Unresolved(NodeId),
    /// The program failed: a spent budget, an unset cell, an arithmetic error.
    Failed(String),
    /// The outcome and the symbol are not a declared pair.
    Undeclared { outcome: String, symbol: String },
    /// The word decided has no row in this vocabulary.
    NoRow(NodeId),
    /// Another word is as likely as the decided one in the row that would result.
    Outweighed(u32),
    /// The caller's meter stopped the execution: cancelled, or out of budget.
    Stopped(EligibilityError),
}

/// The policy with the frozen model's data it names: made when the sections are loaded, never saved.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Bound {
    library: ModelLibrary,
    pub(crate) rows: Arc<Rows>,
    /// The row of each declared symbol.
    symbols: Vec<u32>,
    /// One-based symbol by vocabulary row. Zero means encounter order determines the symbol.
    by_row: Box<[u32]>,
}

/// Made by [`Program::new`] or read from a section, and not editable: a changed symbol would keep the row it was bound to.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Program {
    version: u32,
    pub(super) text: String,
    pub(super) width: usize,
    pub(super) max_tokens: usize,
    /// The content id of the operation, in the checkpoint's `capabilities` section.
    capability: String,
    /// The words the program names, in the order of its symbols.
    symbols: Vec<String>,
    #[serde(with = "decimal")]
    weight: f64,
    limits: Limits,
    #[serde(skip)]
    pub(crate) bound: Option<Arc<Bound>>,
}

/// One execution, with what it read.
struct Decision {
    word: u32,
    outcome: u32,
    symbol: usize,
    /// Every occurrence in order with its symbol, if it has one.
    order: Vec<(NodeId, Option<usize>)>,
    /// The places demanded, in the order demanded.
    reads: Vec<usize>,
    steps: u64,
    trace: Vec<qlm_program::step::StepRecord>,
}

/// What a caller declares of a program read: everything a [`Program`] saves but its version.
#[derive(Clone, Debug, PartialEq)]
pub struct Policy {
    pub text: String,
    pub width: usize,
    pub max_tokens: usize,
    pub capability: Id,
    pub symbols: Vec<String>,
    pub weight: f64,
    pub limits: Limits,
}

impl Program {
    /// The read a policy declares, if the engine admits it. Its capability is resolved with the sections it is in.
    pub fn new(p: Policy) -> Result<Self, ReadError> {
        let read = Self {
            version: VERSION,
            text: p.text,
            width: p.width,
            max_tokens: p.max_tokens,
            capability: p.capability.to_string(),
            symbols: p.symbols,
            weight: p.weight,
            limits: p.limits,
            bound: None,
        };
        read.check_policy()?;
        Ok(read)
    }

    /// What was declared. A changed policy is another read, made from it and bound anew.
    pub fn policy(&self) -> Option<Policy> {
        Some(Policy {
            text: self.text.clone(),
            width: self.width,
            max_tokens: self.max_tokens,
            capability: self.id()?,
            symbols: self.symbols.clone(),
            weight: self.weight,
            limits: self.limits,
        })
    }

    pub(crate) fn header(value: &Value) -> Option<Self> {
        let read: Self = serde_json::from_value(value.clone()).ok()?;
        // one spelling of each policy: a hashed manifest has no second form
        (serde_json::to_value(&read).ok()? == *value && read.check_policy().is_ok()).then_some(read)
    }

    fn check_policy(&self) -> Result<(), ReadError> {
        let mut seen = std::collections::BTreeSet::new();

        if self.version != VERSION
            || ![crate::TextLayer::DOCUMENT_1, crate::spell::SENTENCES_1].contains(&&*self.text)
            || self.width < 3
            || self.width > u32::MAX as usize
            || !(1..=MAX_TOKENS).contains(&self.max_tokens)
            || !(self.weight > 0.5 && self.weight < 1.0)
            || !self.limits.within(&MAX_LIMITS)
            || !self
                .symbols
                .iter()
                .map(String::as_str)
                .all(|s| !s.is_empty() && s != RESIDUAL && seen.insert(s))
            || self.id().is_none()
        {
            return Err("invalid program policy or limits".into());
        }
        Ok(())
    }

    pub fn check(&self, width: usize) -> Result<(), ReadError> {
        self.check_policy()?;
        if width != self.width {
            return Err("program read width".into());
        }
        Ok(())
    }

    fn id(&self) -> Option<Id> {
        // the canonical spelling only
        let id: Id = self.capability.parse().ok()?;
        (id.to_string() == self.capability).then_some(id)
    }

    /// The operation, if `library` has it and it is one this read can run.
    pub(crate) fn operation<'a>(
        &self,
        library: Option<&'a ModelLibrary>,
    ) -> Result<&'a Operation, ReadError> {
        let op = (self.id().zip(library))
            .and_then(|(id, l)| l.get(id))
            .ok_or("the program read names a capability that is not in the capabilities section")?;
        if op.memory != Memory::ReadOnly
            || !op.graph.operations.is_empty()
            || op.inputs.len() != 1
            || op.outputs.len() != 2
            || op.data.saturating_add(op.constants.len()) > MAX_FRAME
            || !(1..=MAX_STEPS).contains(&op.steps.max)
        {
            return Err("the capability is not a program of the occurrence read".into());
        }
        Ok(op)
    }

    /// Resolve the capability and the symbols against the frozen model.
    pub(crate) fn bind(
        &mut self,
        rows: Arc<Rows>,
        library: Option<&ModelLibrary>,
    ) -> Result<(), ReadError> {
        self.operation(library)?;
        let library = library.ok_or("no capability library")?.clone();
        self.check_policy()?;
        rows.checked(self.width).ok_or("missing row index")?;
        let mut by_row = vec![0; self.width].into_boxed_slice();
        let mut symbols = Vec::with_capacity(self.symbols.len());
        for s in &self.symbols {
            let row = rows.of_word(s).ok_or("a symbol outside the vocabulary")?;
            let slot = by_row.get_mut(row as usize).ok_or("invalid symbol row")?;
            if *slot != 0 {
                return Err("duplicate symbol row".into());
            }
            symbols.push(row);
            *slot = symbols.len() as u32;
        }
        self.bound = Some(Arc::new(Bound {
            library,
            rows,
            by_row,
            symbols,
        }));
        Ok(())
    }

    fn bound(&self) -> Result<(&Bound, &Operation), ReadError> {
        let bound = self.bound.as_deref();
        let bound = bound.ok_or("the program read is not bound to its checkpoint")?;
        Ok((bound, self.operation(Some(&bound.library))?))
    }

    pub(crate) fn library(&self) -> Option<&ModelLibrary> {
        self.bound.as_ref().map(|b| &b.library)
    }

    fn decide(&self, g: &Graph, visit: &mut Visit<'_>) -> Result<Decision, ReadError> {
        let (bound, op) = self.bound()?;
        let rows = (bound.rows.checked(self.width)).ok_or("missing row index")?;
        let tokens = sequence(g, self.width, self.max_tokens)?;
        // symbols beyond the declared ones, in the order of first occurrence
        let mut met: Vec<NodeId> = Vec::new();
        let mut symbol_of: BTreeMap<NodeId, usize> = BTreeMap::new();
        let mut order = Vec::with_capacity(tokens.sources().len());
        for o in tokens.sources() {
            let symbol = o.form.filter(|_| !o.boundary).map(|form| {
                *symbol_of.entry(form).or_insert_with(|| {
                    let row = rows.row(g, form);
                    let declared =
                        row.and_then(|r| (bound.by_row[r as usize] as usize).checked_sub(1));
                    1 + declared.unwrap_or_else(|| {
                        met.push(form);
                        bound.symbols.len() + met.len() - 1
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
                unresolved = Some(token);
            }
            symbol.map(Cell::int)
        };
        let Limits {
            result_bits,
            work_bits,
            store_bits,
            trace_bits,
        } = self.limits;
        let limits = BitLimits {
            result_bits,
            work_bits,
            store_bits,
        };
        let mut work = Work::new(op.steps.max);
        let (visit, stopped) = (RefCell::new(visit), Slot::new(None));
        let stop = || {
            if stopped.get().is_none() {
                stopped.set((visit.borrow_mut())(0, 0).err());
            }
            stopped.get().is_some()
        };
        let failed = |e: String| ReadError::Program(Refusal::Failed(e));
        let done = Projection { limits, trace_bits }
            .call(op, &[Cell::int(order.len())], &mut work, view, &stop)
            .map_err(|e| failed(format!("{e:?}")))?;
        if let Some(why) = stopped.get() {
            return Err(ReadError::Program(Refusal::Stopped(why)));
        }
        if let Some(token) = unresolved {
            return Err(ReadError::Program(Refusal::Unresolved(token)));
        }
        let values = done.outcome.map_err(|e| {
            failed(match e {
                Failure::Execution(e) => format!("{e:?}"),
                e => format!("{e:?}"),
            })
        })?;
        let undeclared = || {
            ReadError::Program(Refusal::Undeclared {
                outcome: values[0].to_string(),
                symbol: values[1].to_string(),
            })
        };
        let number = |v: &Cell| v.to_string().parse::<usize>().ok();
        let pair = number(&values[0]).zip(number(&values[1]));
        let (outcome, symbol) = pair.ok_or_else(undeclared)?;
        let known = bound.symbols.len();
        let (outcome, word) = match (outcome as u64, symbol) {
            (o, 0) if o == u64::from(END) => (END, self.width as u32 - 1),
            (o, s) if o == u64::from(EMIT) && s > 0 && s <= known => (EMIT, bound.symbols[s - 1]),
            (o, s) if o == u64::from(EMIT) && s > known => {
                let form = *met.get(s - 1 - known).ok_or_else(undeclared)?;
                let row = rows.row(g, form);
                let row = row.ok_or(ReadError::Program(Refusal::NoRow(form)))?;
                (EMIT, row)
            }
            _ => return Err(undeclared()),
        };
        Ok(Decision {
            word,
            outcome,
            symbol,
            order,
            reads,
            steps: work.used,
            trace: done.trace,
        })
    }

    fn mix(&self, word: u32, base: &[f64]) -> Result<Vec<f64>, ReadError> {
        // Binding already validated the immutable policy. Only the caller's row can change.
        if base.len() != self.width {
            return Err("program read width".into());
        }
        let decided = std::iter::once((word, 1.0));
        let proposal = crate::copy_read::compute::copy_proposal(self.weight, decided)
            .map_err(ReadError::Selection)?;
        let row = Selection {
            opens: Opens::Always,
            floor: Floor::None,
            empty: Empty::Skip,
        }
        .apply(base, Some(&proposal))
        .map_err(ReadError::Selection)?;
        let decided = row[word as usize];
        let first = (row.iter().enumerate()).all(|(i, &p)| i == word as usize || p < decided);
        first
            .then_some(row)
            .ok_or(ReadError::Program(Refusal::Outweighed(word)))
    }

    /// The row, with nothing to stop the execution but its own limits. A session does not use this: it passes its
    /// caller's cancellation through [`Operator::apply_metered`].
    pub fn predict(&self, g: &Graph, base: &[f64]) -> Result<Vec<f64>, ReadError> {
        self.predict_metered(g, base, &mut |_, _| Ok(()))
    }

    fn predict_metered(
        &self,
        g: &Graph,
        base: &[f64],
        visit: &mut Visit<'_>,
    ) -> Result<Vec<f64>, ReadError> {
        self.mix(self.decide(g, visit)?.word, base)
    }

    /// The row, and the execution that decided it.
    pub(crate) fn evidence(
        &self,
        g: &Graph,
        base: &[f64],
        visit: &mut Visit<'_>,
    ) -> Result<(Vec<f64>, Value), ReadError> {
        let d = self.decide(g, visit)?;
        let row = self.mix(d.word, base)?;
        let terms = json!({"form": FORM, "capability": self.capability, "outcome": d.outcome,
            "symbol": d.symbol, "word": d.word, "occurrences": d.order, "reads": d.reads,
            "steps": d.steps, "trace": Value::Array(d.trace.into_iter().map(|step| Value::String(step.to_string())).collect())});
        Ok((row, terms))
    }

    /// Values held for one execution whatever the document: the frame, and the whole trace the policy allows, in
    /// values of 64 bits. Every record of a step is at least one.
    fn held(&self) -> u64 {
        let op = self.bound().map(|(_, op)| op).ok();
        let trace = self.limits.trace_bits.div_ceil(64);
        // The two packed u32 arrays have separate allocations. Round each to whole values.
        let index = self.bound.as_ref().map_or(0, |b| {
            b.by_row.len().div_ceil(2) + b.symbols.capacity().div_ceil(2)
        });
        op.map_or(0, |op| {
            (op.data + op.constants.len() + index) as u64 + trace
        })
    }
}

impl Operator for Program {
    fn requirements(&self) -> (crate::compose::StepAllowance, u64) {
        let base = crate::compose::StepAllowance::STANDARD;
        let fixed = self.held().div_ceil(self.width as u64);
        let allowance = crate::compose::StepAllowance {
            nodes_per_token: base.nodes_per_token.max(NODES_PER_TOKEN),
            held_per_token: base.held_per_token.max(HELD_PER_TOKEN),
            held_per_width: base.held_per_width.max(2 + fixed),
            ..base
        };
        (allowance, 0)
    }
    fn content(&self) -> Id {
        let rows = self.bound.as_ref().map(|b| &b.symbols);
        let policy = serde_json::to_vec(&(NAME, self, rows)).expect("a plain policy serialises");
        Id::from_bytes(Sha256::digest(policy).into())
    }
    fn apply(&self, g: &Graph, a: NodeId, b: NodeId, row: &[f64]) -> Result<Output, String> {
        self.apply_metered(g, a, b, row, &mut |_, _| Ok(()))
    }
    fn apply_metered(
        &self,
        g: &Graph,
        _: NodeId,
        _: NodeId,
        row: &[f64],
        visit: &mut Visit<'_>,
    ) -> Result<Output, String> {
        Ok(Output {
            row: self.predict_metered(g, row, visit)?,
            work: self.work(),
            counted: self.physical(g),
        })
    }
    fn work(&self) -> u64 {
        let steps = self.bound().map_or(0, |(_, op)| op.steps.max);
        steps + (self.max_tokens + 2 * self.width) as u64
    }
    fn physical(&self, g: &Graph) -> Physical {
        let n = g.token_nodes().len() as u64;
        Physical {
            nodes_read: NODES_PER_TOKEN * n,
            held: HELD_PER_TOKEN * n + 2 * self.width as u64 + self.held(),
        }
    }
}

#[cfg(test)]
#[path = "program_tests.rs"]
mod tests;
