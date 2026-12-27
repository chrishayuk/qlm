//! Capabilities as the occurrence read's policy: the third form.
//!
//! The policy holds one or more members. Each names one operation of the checkpoint's capability library by content
//! id, with its own symbols and limits. Each operation reads the document's Tokens in the order the graph's links give
//! them and decides the next word, that the document ends, or that it declines. What they compute is model data:
//! another program is another id, and nothing here changes. The members are supplied; nothing here acquires a program.
//! Only the weights that mix them can be fitted ([`crate::fit::programs`]).
//!
//! Three things are kept apart:
//! - **A member's decision** ([`member`]): a pure function of its capability, symbols and limits and of the Tokens it
//!   read, returning a decision or a typed abstention with every place it read. No member sees the row below or
//!   another member's decision.
//! - **The weights** ([`Weights`]): `lambda` in (0, 1), and a share `pi_i >= 0` for each member, summing to 1.
//! - **The mixing** ([`mixture`]): `(1 - lambda S) base + lambda sum_i pi_i [w = d_i]` over the members that
//!   decided, with `S` the sum of their shares, through the shared proposal and selection. An abstaining member's share
//!   stays with the row below; when every member abstains the row is the row below.
//!
//! Per member:
//! - **Argument:** the number of Tokens. **Memory:** cell `i` is the symbol of the `i`th Token's word, demanded
//!   through the executor's checked projection. Nothing else of the graph is visible.
//! - **Symbols:** `1..=k` are the member's declared words, in its order. Each other word of the document takes the next
//!   number where it first occurs. A symbol stands for a form node, so two occurrences share one exactly when they
//!   share the form. The order is the sequence's, never the allocation's. An occurrence without a form (its identity
//!   was never known, or was detached) and a sentence end have no symbol: a member that demands one abstains.
//! - **Results:** an outcome and a symbol: [`EMIT`] with a symbol, [`END`] with 0, or [`ABSTAIN`] with 0, the
//!   program having run and declined. Any other pair refuses the row.
//!
//! The row is refused only for a fault: a spent limit or budget, the caller's cancellation (asked before every step
//! through the reads' shared meter), a failed execution, an undeclared pair, or a decided word without a row. Two
//! identical members (capability, symbols and limits) are one computation and are refused, so no program gains weight
//! by being listed twice.
//!
//! **Identity:** a policy cannot change once made, so its content id covers what it decides with: its declaration,
//! its weights and, once bound, the rows its members' symbols stand for.
mod declaration;
mod member;
pub mod mixture;

use declaration::Declared;
pub use declaration::{Limits, Member, Weights, SHARE_TOLERANCE};

pub use member::{Abstention, Decision, Outcome};
use member::{Document, Symbols};
pub use mixture::Mixed;

use super::witness::sequence;
use super::{ReadError, NAME, RESIDUAL};
use crate::cycle::selection::{EligibilityError, Visit};
use crate::cycle::{Operator, Output, Physical};
use crate::lexical::Rows;
use crate::model_library::ModelLibrary;
use qlm_program::capability::Id;
use qlm_program::graph::{Memory, Operation};
use qlm_wgraph::{basics::NodeId, Graph};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::sync::Arc;

/// The section version of this form. 4 was the single-program form, which is refused; 1, 3 and 5 are the other forms'.
pub const VERSION: u32 = 6;
/// What evidence calls this policy form.
pub const FORM: &str = "program";
/// The outcomes a program may give.
pub const END: u32 = 0;
pub const EMIT: u32 = 1;
pub const ABSTAIN: u32 = 2;

/// What the engine admits, whatever a policy declares. A read keeps the trace of each member's execution as its
/// evidence, so a trace may be longer than a scoped call's: 4,096 bits for each of the most steps. Every member's is
/// charged as held memory.
pub const MAX_TOKENS: usize = 512;
pub const MAX_STEPS: u64 = 1 << 17;
pub const MAX_FRAME: usize = 256;
pub const MAX_MEMBERS: usize = 16;
pub const MAX_LIMITS: Limits = Limits {
    result_bits: 1 << 12,
    work_bits: 1 << 13,
    store_bits: 1 << 20,
    trace_bits: 1 << 29,
};
/// Nodes read for one Token: the Token, its predecessor and its form. Read once for every member.
const NODES_PER_TOKEN: u64 = 3;
/// Values one member holds for one Token: its place in the order, its form, its symbol and the symbol's row.
const HELD_PER_TOKEN: u64 = 8;

/// Why the row was refused. The row is never the base's in its place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// A program failed: a spent budget, an unset cell, an arithmetic error.
    Failed(String),
    /// The outcome and the symbol are not a declared pair.
    Undeclared { outcome: String, symbol: String },
    /// The word decided has no row in this vocabulary.
    NoRow(NodeId),
    /// The caller's meter stopped an execution: cancelled, or out of budget.
    Stopped(EligibilityError),
}

/// The policy with the frozen model's data it names: made when the sections are loaded, never saved.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Bound {
    library: ModelLibrary,
    pub(crate) rows: Arc<Rows>,
    /// Each member's symbols, in member order.
    members: Vec<Symbols>,
}

/// Made by [`Program::new`] or read from a section, and not editable: a changed symbol would keep the row it was bound to.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Program {
    version: u32,
    pub(super) text: String,
    pub(super) width: usize,
    pub(super) max_tokens: usize,
    members: Vec<Declared>,
    weights: Weights,
    #[serde(skip)]
    pub(crate) bound: Option<Arc<Bound>>,
}

/// What a caller declares of a program read: everything a [`Program`] saves but its version.
#[derive(Clone, Debug, PartialEq)]
pub struct Policy {
    pub text: String,
    pub width: usize,
    pub max_tokens: usize,
    pub members: Vec<Member>,
    pub weights: Weights,
}

/// The decisions at one position and the row they make.
pub struct Reading {
    pub decisions: Vec<Decision>,
    pub mixed: Mixed,
}

impl Program {
    /// The read a policy declares, if the engine admits it. Its capabilities are resolved with the sections it is in.
    pub fn new(p: Policy) -> Result<Self, ReadError> {
        let members = (p.members.into_iter())
            .map(|m| Declared {
                capability: m.capability.to_string(),
                symbols: m.symbols,
                limits: m.limits,
            })
            .collect();
        let read = Self {
            version: VERSION,
            text: p.text,
            width: p.width,
            max_tokens: p.max_tokens,
            members,
            weights: p.weights,
            bound: None,
        };
        read.check_policy()?;
        Ok(read)
    }

    /// What was declared. A changed policy is another read, made from it and bound anew.
    pub fn policy(&self) -> Option<Policy> {
        let members = (self.members.iter())
            .map(|m| {
                Some(Member {
                    capability: m.id()?,
                    symbols: m.symbols.clone(),
                    limits: m.limits,
                })
            })
            .collect::<Option<_>>()?;
        Some(Policy {
            text: self.text.clone(),
            width: self.width,
            max_tokens: self.max_tokens,
            members,
            weights: self.weights.clone(),
        })
    }

    /// The weights the read mixes with.
    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// How many members the read holds.
    pub fn members(&self) -> usize {
        self.members.len()
    }

    pub(crate) fn header(value: &Value) -> Option<Self> {
        let read: Self = serde_json::from_value(value.clone()).ok()?;
        // one spelling of each policy: a hashed manifest has no second form
        (serde_json::to_value(&read).ok()? == *value && read.check_policy().is_ok()).then_some(read)
    }

    fn check_policy(&self) -> Result<(), ReadError> {
        let symbols = |m: &Declared| {
            let mut seen = std::collections::BTreeSet::new();
            (m.symbols.iter().map(String::as_str))
                .all(|s| !s.is_empty() && s != RESIDUAL && seen.insert(s))
        };
        let member = |m: &Declared| m.limits.within(&MAX_LIMITS) && symbols(m) && m.id().is_some();
        if self.version != VERSION
            || ![crate::TextLayer::DOCUMENT_1, crate::spell::SENTENCES_1].contains(&&*self.text)
            || self.width < 3
            || self.width > u32::MAX as usize
            || !(1..=MAX_TOKENS).contains(&self.max_tokens)
            || !(1..=MAX_MEMBERS).contains(&self.members.len())
            || !self.weights.valid(self.members.len())
            || !self.members.iter().all(member)
        {
            return Err("invalid program policy or limits".into());
        }
        // one computation is one member: listing it twice would count one witness twice
        for (i, m) in self.members.iter().enumerate() {
            if self.members[..i].contains(m) {
                return Err("two identical program read members".into());
            }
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

    /// The operation of every member, if `library` has each and each is one this read can run.
    pub(crate) fn operations<'a>(
        &self,
        library: Option<&'a ModelLibrary>,
    ) -> Result<Vec<&'a Operation>, ReadError> {
        (self.members.iter())
            .map(|m| operation(m, library))
            .collect()
    }

    /// Resolve the capabilities and the symbols against the frozen model.
    pub(crate) fn bind(
        &mut self,
        rows: Arc<Rows>,
        library: Option<&ModelLibrary>,
    ) -> Result<(), ReadError> {
        self.operations(library)?;
        let library = library.ok_or("no capability library")?.clone();
        self.check_policy()?;
        rows.checked(self.width).ok_or("missing row index")?;
        let mut members = Vec::with_capacity(self.members.len());
        for m in &self.members {
            let mut by_row = vec![0; self.width].into_boxed_slice();
            let mut symbols = Vec::with_capacity(m.symbols.len());
            for s in &m.symbols {
                let row = rows.of_word(s).ok_or("a symbol outside the vocabulary")?;
                let slot = by_row.get_mut(row as usize).ok_or("invalid symbol row")?;
                if *slot != 0 {
                    return Err("duplicate symbol row".into());
                }
                symbols.push(row);
                *slot = symbols.len() as u32;
            }
            members.push(Symbols {
                rows: symbols,
                by_row,
            });
        }
        self.bound = Some(Arc::new(Bound {
            library,
            rows,
            members,
        }));
        Ok(())
    }

    fn bound(&self) -> Result<(&Bound, Vec<&Operation>), ReadError> {
        let bound = self.bound.as_deref();
        let bound = bound.ok_or("the program read is not bound to its checkpoint")?;
        Ok((bound, self.operations(Some(&bound.library))?))
    }

    pub(crate) fn library(&self) -> Option<&ModelLibrary> {
        self.bound.as_ref().map(|b| &b.library)
    }

    /// Every member's decision over the document, in member order. Each reads the Tokens alone.
    pub fn decisions(&self, g: &Graph, visit: &mut Visit<'_>) -> Result<Vec<Decision>, ReadError> {
        let (bound, ops) = self.bound()?;
        let rows = (bound.rows.checked(self.width)).ok_or("missing row index")?;
        let tokens = sequence(g, self.width, self.max_tokens)?;
        let document = Document {
            g,
            rows,
            width: self.width,
            tokens: tokens.sources(),
        };
        (self.members.iter().zip(ops).zip(&bound.members))
            .map(|((m, op), symbols)| {
                let member = member::Member {
                    op,
                    symbols,
                    limits: m.limits,
                };
                member::decide(&member, &document, visit)
            })
            .collect()
    }

    /// The decisions and the row they make over `base`.
    pub fn read(
        &self,
        g: &Graph,
        base: &[f64],
        visit: &mut Visit<'_>,
    ) -> Result<Reading, ReadError> {
        // Binding already validated the immutable policy. Only the caller's row can change.
        if base.len() != self.width {
            return Err("program read width".into());
        }
        let decisions = self.decisions(g, visit)?;
        let decided: Vec<Option<u32>> = decisions.iter().map(|d| d.outcome.decided()).collect();
        let mixed = mixture::mix(&self.weights, &decided, base)?;
        Ok(Reading { decisions, mixed })
    }

    /// The row, with nothing to stop the executions but their own limits. A session does not use this: it passes its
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
        Ok(self.read(g, base, visit)?.mixed.row)
    }

    /// The row, and every member's execution with the shares used.
    pub(crate) fn evidence(
        &self,
        g: &Graph,
        base: &[f64],
        visit: &mut Visit<'_>,
    ) -> Result<(Vec<f64>, Value), ReadError> {
        let Reading { decisions, mixed } = self.read(g, base, visit)?;
        let members: Vec<Value> = (self.members.iter().zip(&self.weights.shares).zip(decisions))
            .map(|((m, share), d)| {
                let abstention = match &d.outcome {
                    Outcome::Abstain(Abstention::Declined) => json!("declined"),
                    Outcome::Abstain(Abstention::Unresolved(t)) => json!({"unresolved": t}),
                    Outcome::Emit(_) | Outcome::End(_) => Value::Null,
                };
                let trace = d
                    .trace
                    .into_iter()
                    .map(|step| Value::String(step.to_string()));
                json!({"capability": m.capability, "share": share, "outcome": d.outcome.code(),
                    "word": d.outcome.decided(), "abstention": abstention, "symbol": d.symbol,
                    "occurrences": d.order, "reads": d.reads, "steps": d.steps,
                    "trace": Value::Array(trace.collect())})
            })
            .collect();
        let shares: Vec<Value> = (mixed.shares.iter())
            .map(|(w, s)| json!({"word": w, "share": s}))
            .collect();
        let terms = json!({"form": FORM, "lambda": self.weights.lambda, "members": members,
            "decided": mixed.decided, "shares": shares});
        Ok((mixed.row, terms))
    }

    /// Values held for the executions whatever the document: each member's frame, its symbol index and the whole trace
    /// its limits allow, in values of 64 bits. Every record of a step is at least one.
    fn held(&self) -> u64 {
        let Ok((bound, ops)) = self.bound() else {
            return 0;
        };
        let each = (self.members.iter().zip(ops).zip(&bound.members)).map(|((m, op), s)| {
            // The two packed u32 arrays have separate allocations. Round each to whole values.
            let index = s.by_row.len().div_ceil(2) + s.rows.capacity().div_ceil(2);
            (op.data + op.constants.len() + index) as u64 + m.limits.trace_bits.div_ceil(64)
        });
        each.sum()
    }
}

/// The operation a member names, if `library` has it and it is one this read can run.
fn operation<'a>(
    m: &Declared,
    library: Option<&'a ModelLibrary>,
) -> Result<&'a Operation, ReadError> {
    let op = (m.id().zip(library))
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

impl Operator for Program {
    fn requirements(&self) -> (crate::compose::StepAllowance, u64) {
        let base = crate::compose::StepAllowance::STANDARD;
        let fixed = self.held().div_ceil(self.width as u64);
        let members = self.members.len() as u64;
        let allowance = crate::compose::StepAllowance {
            nodes_per_token: base.nodes_per_token.max(NODES_PER_TOKEN),
            held_per_token: base.held_per_token.max(HELD_PER_TOKEN * members),
            held_per_width: base.held_per_width.max(2 + fixed),
            ..base
        };
        (allowance, 0)
    }
    fn content(&self) -> Id {
        let rows: Option<Vec<&Vec<u32>>> =
            (self.bound.as_ref()).map(|b| b.members.iter().map(|s| &s.rows).collect());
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
        let steps = self
            .bound()
            .map_or(0, |(_, ops)| ops.iter().map(|op| op.steps.max).sum());
        steps + (self.max_tokens + 2 * self.width) as u64
    }
    fn physical(&self, g: &Graph) -> Physical {
        let n = g.token_nodes().len() as u64;
        let members = self.members.len() as u64;
        Physical {
            nodes_read: NODES_PER_TOKEN * n,
            held: HELD_PER_TOKEN * n * members + 2 * self.width as u64 + self.held(),
        }
    }
}

#[cfg(test)]
#[path = "program_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "program_mixture_tests.rs"]
mod mixture_tests;
