//! The numeric read's derivation policy as the one driver's after-execution hook (T1.2c, delivery ruling (A)): the
//! policy ([`DerivationPolicy`]) scores a depth's derivations after they are executed; [`PolicyHook`] is how the driver
//! calls it ([`super::StepScore::Executed`]), keeping the policy's view (items over the frame's quantity state,
//! records first). S2.2e's cycle::Scorer generalises this hook to every family, and DerivationPolicy becomes its
//! numeric implementation.
//!
//! A policy must say which policy it is ([`DerivationPolicy::identity`], no default): the engine's own scorer names its
//! checkpoint's `read_policy` section by content id; a caller's policy (a Python callable, a test) says it is one, and
//! a read under it is untracked ([`PolicyIdentity`]).

use super::search::AppliedScorer;
use super::types::{CycleTypes, Partial, Ref};
use crate::invoke::Invocable;
use crate::quantity::graph::QuantityTypes;
use crate::quantity::{Derivation, Operand, QuantityState, Transform};
use qlm_alu::Value;
use qlm_program::capability::Id;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::Graph;
use std::collections::HashMap;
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
    ) -> Result<Vec<f64>, String>;

    /// Which policy this is. Required, so no policy is untracked by default.
    fn identity(&self) -> PolicyIdentity;
}

/// Which policy scored a read, stated, never defaulted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyIdentity {
    /// Model data: the content id of the checkpoint's `read_policy` section.
    Section(Id),
    /// A caller's policy (a Python callable, a test policy, parameters given directly): not model data, so a read
    /// under it is untracked.
    Caller,
    /// Derivations read back from the graph. The graph records the Results, not the policy that scored them; S2.2e's
    /// decision record carries the policy.
    NotRecorded,
}

impl PolicyIdentity {
    /// The model data's content id, when there is one.
    pub fn content_id(&self) -> Option<Id> {
        match self {
            PolicyIdentity::Section(id) => Some(*id),
            PolicyIdentity::Caller | PolicyIdentity::NotRecorded => None,
        }
    }

    /// The kind, as a name (Python's `Derivations.policy_kind`).
    pub fn kind(&self) -> &'static str {
        match self {
            PolicyIdentity::Section(_) => Self::SECTION,
            PolicyIdentity::Caller => Self::CALLER,
            PolicyIdentity::NotRecorded => Self::NOT_RECORDED,
        }
    }
    pub const SECTION: &'static str = "section";
    pub const CALLER: &'static str = "caller";
    pub const NOT_RECORDED: &'static str = "not_recorded";
}

/// A derivation policy as the driver's after-execution hook ([`super::AppliedScorer`]): it keeps the derivations as the policy's items
/// (records first, then each depth's children in application order) and scores each depth's children in one call.
pub struct PolicyHook<'a> {
    pub(crate) state: &'a QuantityState,
    pub(crate) policy: &'a mut dyn DerivationPolicy,
    pub(crate) ops: &'a [Invocable],
    pub(crate) sentences: Vec<usize>,
    pub(crate) items: Vec<Derivation>,
    pub(crate) scores: Vec<f64>,
    /// Each item's node, in item order (records: their own nodes).
    pub(crate) nodes: Vec<NodeId>,
    pub(crate) item_of: HashMap<NodeId, usize>,
}

impl<'a> PolicyHook<'a> {
    /// Which policy this hook calls ([`DerivationPolicy::identity`]).
    pub(crate) fn policy_identity(&self) -> PolicyIdentity {
        self.policy.identity()
    }

    /// The records as level-0 items, scored first (as the policy has always been called).
    pub(crate) fn new(
        state: &'a QuantityState,
        policy: &'a mut dyn DerivationPolicy,
        ops: &'a [Invocable],
        g: &Graph,
        t: &QuantityTypes,
        records: &[NodeId],
    ) -> Result<Self, String> {
        let mut s = PolicyHook {
            state,
            policy,
            ops,
            sentences: Vec::with_capacity(records.len()),
            items: Vec::with_capacity(records.len()),
            scores: Vec::new(),
            nodes: records.to_vec(),
            item_of: HashMap::new(),
        };
        for (i, &n) in records.iter().enumerate() {
            let sentence = record_sentence(g, t, state, i, n)?;
            s.sentences.push(sentence);
            s.items.push(Derivation {
                value: value(g, t, n)?,
                level: 0,
                op: None,
                operands: vec![Operand::Record(i)],
                used: vec![i],
                last_sentence: sentence,
            });
            s.item_of.insert(n, i);
        }
        s.score_new(0..s.items.len())?;
        Ok(s)
    }

    fn score_new(&mut self, new: Range<usize>) -> Result<Vec<f64>, String> {
        if new.is_empty() {
            return Ok(Vec::new());
        }
        let s = self.policy.score(self.state, &self.items, new.clone())?;
        if s.len() != new.len() {
            return Err(format!(
                "the policy gave {} scores for {} items",
                s.len(),
                new.len()
            ));
        }
        self.scores.extend_from_slice(&s);
        Ok(s)
    }

    /// The child's last step as the policy's item.
    fn item(
        &self,
        g: &Graph,
        t: &QuantityTypes,
        child: &Partial,
    ) -> Result<(Derivation, NodeId), String> {
        let last = child.steps.last().ok_or("a child without a step")?;
        let &node = last.results.first().ok_or("a step without a Result")?;
        let op = self.transform(&last.step.op)?;
        let mut operands = Vec::with_capacity(last.step.operands.len());
        let (mut used, mut last_sentence) = (Vec::new(), 0);
        for r in &last.step.operands {
            let o = match *r {
                Ref::Input(i) => {
                    used.push(i);
                    last_sentence =
                        last_sentence.max(*self.sentences.get(i).ok_or("no such record")?);
                    Operand::Record(i)
                }
                Ref::Step { step, output } => {
                    let n = (child.steps.get(step))
                        .and_then(|s| s.results.get(output))
                        .ok_or("an operand step the derivation does not have")?;
                    let &ix = self
                        .item_of
                        .get(n)
                        .ok_or("an operand that is not an item")?;
                    used.extend_from_slice(&self.items[ix].used);
                    last_sentence = last_sentence.max(self.items[ix].last_sentence);
                    Operand::Derived(ix)
                }
                _ => return Err("a derivation reads only records and its own Results".into()),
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
    fn transform(&self, id: &qlm_program::capability::Id) -> Result<Transform, String> {
        let c = (self.ops.iter())
            .find(|c| &c.id == id)
            .ok_or("an op id outside the read's operations")?;
        Ok(match crate::quantity::supplied::set()?.op_of(&id.bytes()) {
            Some(op) => Transform::Alu(op),
            None => c.transform(),
        })
    }
}

impl AppliedScorer for PolicyHook<'_> {
    fn score(
        &mut self,
        g: &Graph,
        t: &CycleTypes,
        children: &[&Partial],
    ) -> Result<Vec<f64>, String> {
        let start = self.items.len();
        for c in children {
            let (d, n) = self.item(g, &t.quantity, c)?;
            self.item_of.insert(n, self.items.len());
            self.items.push(d);
            self.nodes.push(n);
        }
        self.score_new(start..self.items.len())
    }
}

fn value(g: &Graph, t: &QuantityTypes, n: NodeId) -> Result<Value, String> {
    g.attr(n, t.value)
        .cloned()
        .ok_or_else(|| format!("node {n} has no value"))
}

/// Record `i`'s sentence: its node's, or (an addressed record: a mention, or the Result a mention is) the frame's.
fn record_sentence(
    g: &Graph,
    t: &QuantityTypes,
    state: &QuantityState,
    i: usize,
    n: NodeId,
) -> Result<usize, String> {
    match g.attr(n, t.sentence) {
        Some(Value::Int(s)) => {
            num_traits::ToPrimitive::to_usize(s).ok_or_else(|| "bad sentence".into())
        }
        _ => (state.records.get(i))
            .map(|r| r.sentence)
            .ok_or_else(|| format!("record node {n} has no sentence")),
    }
}
