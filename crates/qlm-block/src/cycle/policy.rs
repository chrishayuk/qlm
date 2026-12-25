//! The numeric read's derivation policy as the one driver's after-execution hook (T1.2c, delivery ruling (A)): the
//! policy ([`DerivationPolicy`]) scores a depth's derivations after they are executed; [`PolicyHook`] is how the driver
//! calls it ([`super::StepScore::Executed`]), keeping the policy's view (items over the frame's quantity state,
//! records first). The hook is a [`super::Scorer`] (S2.2e-1): the one scorer contract, scoring after execution.
//!
//! A policy must say which policy it is ([`DerivationPolicy::identity`], no default): the engine's own scorer names its
//! checkpoint's `read_policy` section by content id; a caller's policy (a Python callable, a test) says it is one, and
//! a read under it is untracked ([`PolicyIdentity`]).

use super::scorer::{Scored, Scorer, ScorerError};
use super::search::StepScore;
use super::types::{CycleTypes, Partial, Ref};
use crate::invoke::Invocable;
use crate::quantity::graph::QuantityTypes;
use crate::quantity::{Derivation, Operand, QuantityState, Transform};
use qlm_alu::Value;
use qlm_program::capability::Id;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::Graph;
use std::cell::RefCell;
use std::ops::Range;

/// Scores derivations. The engine calls it once per level with every item so far and the range of the new level's
/// items; it returns one score per new item (log-linear: P ∝ exp(score)). The policy is the learned, experimental
/// part; the engine never scores by itself.
pub trait DerivationPolicy {
    fn score(
        &mut self,
        state: &QuantityState,
        items: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, PolicyError>;

    /// Which policy this is. Required, so no policy is untracked by default.
    fn identity(&self) -> PolicyIdentity;
}

/// Which policy scored a read, stated, never defaulted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyIdentity {
    /// Model data, by its own content id: the checkpoint's `read_policy` section, or a fitted capability address table
    /// (`CapabilityAddress::content_id`).
    Section(Id),
    /// A caller's policy (a Python callable, a test policy, parameters given directly): not model data, so a read
    /// under it is untracked.
    Caller,
    /// Derivations read back from the graph. The graph records the Results, not the policy that scored them; S2.2e's
    /// decision record carries the policy.
    NotRecorded,
    /// Nothing is scored: the transform offers one fixed next step (a declared distribution-step chain).
    Fixed,
}

impl PolicyIdentity {
    /// The model data's content id, when there is one.
    pub fn content_id(&self) -> Option<Id> {
        match self {
            PolicyIdentity::Section(id) => Some(*id),
            PolicyIdentity::Caller | PolicyIdentity::NotRecorded | PolicyIdentity::Fixed => None,
        }
    }

    /// The kind, as a name (Python's `Derivations.policy_kind`).
    pub fn kind(&self) -> &'static str {
        match self {
            PolicyIdentity::Section(_) => Self::SECTION,
            PolicyIdentity::Caller => Self::CALLER,
            PolicyIdentity::NotRecorded => Self::NOT_RECORDED,
            PolicyIdentity::Fixed => Self::FIXED,
        }
    }
    pub const SECTION: &'static str = "section";
    pub const CALLER: &'static str = "caller";
    pub const NOT_RECORDED: &'static str = "not_recorded";
    pub const FIXED: &'static str = "fixed";
}

/// Why a derivation policy refused: typed (C5: no free string but a caller's own message).
#[derive(Clone, Debug, PartialEq)]
pub enum PolicyError {
    /// The read policy has no symbol for an operation it is asked to score.
    MissingSymbol { op: String },
    /// It was asked to score before it was given a frame's state.
    NoState,
    /// It was not given every earlier level before this one.
    LevelOrder { start: usize, scored: usize },
    /// A derived operand has no preceding score.
    ExtendsUnscored { item: usize, operand: usize },
    /// The hook could not read a child as the policy's item: the derivation is not what the read built.
    Inconsistent(Inconsistency),
    /// A caller's policy (a Python callable, a test policy) refused; its own message.
    Caller { message: String },
    /// The scorer's evidence of an item is refused (out of its order, or not summing to its score).
    Evidence(crate::quantity::scorer::EvidenceError),
}

/// What the hook found inconsistent in a derivation (each would be an engine fault, reported typed).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Inconsistency {
    ChildWithoutStep,
    StepWithoutResult,
    OpOutsideRead,
    NoSuchRecord(usize),
    OperandStepMissing,
    OperandNotItem(NodeId),
    OperandKind,
    NoValue(NodeId),
    BadSentence(NodeId),
    NoSentence(NodeId),
    SuppliedLibrary,
}

impl std::fmt::Display for PolicyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PolicyError::MissingSymbol { op } => {
                write!(f, "the read policy has no symbol for {op}")
            }
            PolicyError::NoState => write!(f, "the scorer has no state"),
            PolicyError::ExtendsUnscored {item,operand} => write!(f,"item {item} extends unscored operand {operand}"),
            PolicyError::LevelOrder { start, scored } => write!(
                f,
                "the scorer was asked from item {start} but has scored {scored}: it was not given every earlier level"
            ),
            PolicyError::Inconsistent(i) => write!(f, "{i}"),
            PolicyError::Caller { message } => write!(f, "{message}"),
            PolicyError::Evidence(e) => write!(f, "{e}"),
        }
    }
}

impl std::fmt::Display for Inconsistency {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Inconsistency::ChildWithoutStep => write!(f, "a child without a step"),
            Inconsistency::StepWithoutResult => write!(f, "a step without a Result"),
            Inconsistency::OpOutsideRead => write!(f, "an op id outside the read's operations"),
            Inconsistency::NoSuchRecord(i) => write!(f, "no such record: {i}"),
            Inconsistency::OperandStepMissing => {
                write!(f, "an operand step the derivation does not have")
            }
            Inconsistency::OperandNotItem(n) => write!(f, "operand node {n} is not an item"),
            Inconsistency::OperandKind => {
                write!(f, "a derivation reads only records and its own Results")
            }
            Inconsistency::NoValue(n) => write!(f, "node {n} has no value"),
            Inconsistency::BadSentence(n) => write!(f, "record node {n} has a bad sentence"),
            Inconsistency::NoSentence(n) => write!(f, "record node {n} has no sentence"),
            Inconsistency::SuppliedLibrary => {
                write!(f, "the supplied operations could not be built")
            }
        }
    }
}

impl From<Inconsistency> for PolicyError {
    fn from(i: Inconsistency) -> PolicyError {
        PolicyError::Inconsistent(i)
    }
}

impl From<PolicyError> for String {
    fn from(e: PolicyError) -> String {
        e.to_string()
    }
}

/// A derivation policy as the driver's after-execution scorer ([`Scorer`], [`StepScore::Executed`]): it keeps the
/// derivations as the policy's items (records first, then each depth's children in application order) and scores each
/// depth's children in one call. Its state is behind a cell: the driver holds scorers shared.
pub struct PolicyHook<'a> {
    pub(crate) state: &'a QuantityState,
    pub(crate) ops: &'a [Invocable],
    pub(crate) sentences: Vec<usize>,
    pub(crate) inner: RefCell<HookItems<'a>>,
}

/// What the hook accumulates over a read: the policy it calls, and the items it has scored.
pub(crate) struct HookItems<'a> {
    pub(crate) policy: &'a mut dyn DerivationPolicy,
    pub(crate) items: Vec<Derivation>,
    pub(crate) scores: Vec<f64>,
    /// Each item's node, in item order (records: their own nodes).
    pub(crate) nodes: Vec<NodeId>,
}

impl<'a> PolicyHook<'a> {
    /// Which policy this hook calls ([`DerivationPolicy::identity`]).
    pub(crate) fn policy_identity(&self) -> PolicyIdentity {
        self.inner.borrow().policy.identity()
    }

    /// The items, their scores and their nodes, once the read is over.
    pub(crate) fn into_items(self) -> HookItems<'a> {
        self.inner.into_inner()
    }

    /// The records as level-0 items, scored first (as the policy has always been called).
    pub(crate) fn new(
        state: &'a QuantityState,
        policy: &'a mut dyn DerivationPolicy,
        ops: &'a [Invocable],
        g: &Graph,
        t: &QuantityTypes,
        records: &[NodeId],
    ) -> Result<Self, ScorerError> {
        let mut s = PolicyHook {
            state,
            ops,
            sentences: Vec::with_capacity(records.len()),
            inner: RefCell::new(HookItems {
                policy,
                items: Vec::with_capacity(records.len()),
                scores: Vec::new(),
                nodes: records.to_vec(),
            }),
        };
        let h = s.inner.get_mut();
        for (i, &n) in records.iter().enumerate() {
            let sentence = record_sentence(g, t, state, i, n).map_err(PolicyError::from)?;
            s.sentences.push(sentence);
            h.items.push(Derivation {
                value: value(g, t, n).map_err(PolicyError::from)?,
                level: 0,
                op: None,
                operands: vec![Operand::Record(i)],
                used: vec![i],
                last_sentence: sentence,
            });
        }
        let all = 0..h.items.len();
        score_new(h, state, all)?;
        Ok(s)
    }

    /// The child's last step as the policy's item.
    fn item(
        &self,
        h: &HookItems<'_>,
        g: &Graph,
        t: &QuantityTypes,
        child: &Partial,
    ) -> Result<(Derivation, NodeId), PolicyError> {
        let last = child.steps.last().ok_or(Inconsistency::ChildWithoutStep)?;
        let &node = last
            .results
            .first()
            .ok_or(Inconsistency::StepWithoutResult)?;
        let op = self.transform(&last.step.op, g.provenance(node).map(|p| p.op.as_str()))?;
        let mut operands = Vec::with_capacity(last.step.operands.len());
        let (mut used, mut last_sentence) = (Vec::new(), 0);
        for r in &last.step.operands {
            let o = match *r {
                Ref::Input(i) => {
                    used.push(i);
                    last_sentence = last_sentence.max(
                        *self
                            .sentences
                            .get(i)
                            .ok_or(Inconsistency::NoSuchRecord(i))?,
                    );
                    Operand::Record(i)
                }
                Ref::Step { step, output } => {
                    let parent = child
                        .steps
                        .get(step)
                        .ok_or(Inconsistency::OperandStepMissing)?;
                    let &n = parent
                        .results
                        .get(output)
                        .ok_or(Inconsistency::OperandStepMissing)?;
                    // Executed scoring receives every committed child in application
                    // order. A Result can support more than one of those uses.
                    let ix = self
                        .sentences
                        .len()
                        .checked_add(parent.application)
                        .filter(|&i| h.nodes.get(i) == Some(&n))
                        .ok_or(Inconsistency::OperandNotItem(n))?;
                    used.extend_from_slice(&h.items[ix].used);
                    last_sentence = last_sentence.max(h.items[ix].last_sentence);
                    Operand::Derived(ix)
                }
                _ => return Err(Inconsistency::OperandKind.into()),
            };
            operands.push(o);
        }
        used.sort_unstable();
        let d = Derivation {
            value: value(g, t, node)?,
            level: child.depth(),
            op: Some(op),
            operands,
            used,
            last_sentence,
        };
        Ok((d, node))
    }

    /// The transformation an op id names: a supplied operation by its ALU operation, an acquired one by its id.
    fn transform(
        &self,
        id: &qlm_program::capability::Id,
        label: Option<&str>,
    ) -> Result<Transform, PolicyError> {
        let supplied =
            crate::quantity::supplied::set().map_err(|_| Inconsistency::SuppliedLibrary)?;
        let primitive = supplied.op_of(&id.bytes());
        let c = self
            .ops
            .iter()
            .find(|c| &c.id == id && (primitive.is_some() || label == Some(c.name.as_str())))
            .ok_or(Inconsistency::OpOutsideRead)?;
        Ok(primitive.map_or_else(|| c.transform(), Transform::Alu))
    }
}

/// The policy scores items `new` (each depth's in one call, and the records first); their scores join the hook's.
/// Every score passes the one check ([`super::scorer::check_scores`], after execution: as many as items, all
/// finite), the records' included, before it can reach a probability.
fn score_new(
    h: &mut HookItems<'_>,
    state: &QuantityState,
    new: Range<usize>,
) -> Result<Vec<f64>, ScorerError> {
    if new.is_empty() {
        return Ok(Vec::new());
    }
    let s = h.policy.score(state, &h.items, new.clone())?;
    super::scorer::check_scores(&s, new.len(), StepScore::Executed)?;
    h.scores.extend_from_slice(&s);
    Ok(s)
}

impl Scorer for PolicyHook<'_> {
    fn when(&self) -> StepScore {
        StepScore::Executed
    }

    fn score(&self, g: &Graph, t: &CycleTypes, what: Scored<'_>) -> Result<Vec<f64>, ScorerError> {
        let Scored::Executed { children } = what else {
            return Err(ScorerError::WrongCall {
                scores: StepScore::Executed,
                called: what.when(),
            });
        };
        let mut h = self.inner.borrow_mut();
        let start = h.items.len();
        for c in children {
            let (d, n) = self.item(&h, g, &t.quantity, c)?;
            h.items.push(d);
            h.nodes.push(n);
        }
        let end = h.items.len();
        score_new(&mut h, self.state, start..end)
    }

    fn identity(&self) -> PolicyIdentity {
        self.policy_identity()
    }
}

fn value(g: &Graph, t: &QuantityTypes, n: NodeId) -> Result<Value, Inconsistency> {
    g.attr(n, t.value).cloned().ok_or(Inconsistency::NoValue(n))
}

/// Record `i`'s sentence: its node's, or (an addressed record: a mention, or the Result a mention is) the frame's.
fn record_sentence(
    g: &Graph,
    t: &QuantityTypes,
    state: &QuantityState,
    i: usize,
    n: NodeId,
) -> Result<usize, Inconsistency> {
    match g.attr(n, t.sentence) {
        Some(Value::Int(s)) => {
            num_traits::ToPrimitive::to_usize(s).ok_or(Inconsistency::BadSentence(n))
        }
        _ => (state.records.get(i))
            .map(|r| r.sentence)
            .ok_or(Inconsistency::NoSentence(n)),
    }
}
