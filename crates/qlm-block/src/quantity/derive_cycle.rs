//! The numeric read's derivations on the one cycle driver (T1.2c): the records are the cycle's inputs, the supplied
//! operations and the acquired capabilities are one operation list (library entries, one identity), bound
//! exhaustively ([`Binding::Exhaustive`]) and scored after execution by the derivation policy
//! ([`Search::EXHAUSTIVE`]). This module is that policy's hook ([`PolicyScorer`]) and the call.
//!
//! The policy still sees the derivations as items over [`QuantityState`], records first (its interface until
//! T1.2c-b reads them from the graph); the items are rebuilt here from the cycle's steps, not enumerated here.

use super::derive::{softmax, Derivation, DerivationPolicy, Derivations, DeriveConfig, Operand};
use super::graph::{link_candidates, QuantityTypes};
use super::transform::Transform;
use super::QuantityState;
use crate::cycle::{
    run_cycle, AppliedScorer, Binding, CycleConfig, CycleTypes, DenseBounds, EffectBounds,
    InvokeBounds, InvokeTransform, Kind, Partial, Ref, ResultBound, Search, Status, StepBounds,
    Verdict,
};
use crate::invoke::{Bindings, Invocable};
use qlm_alu::{Alu, Value};
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, StateBudgets};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Range;

/// The derivation policy as the driver's after-execution hook: it keeps the derivations as the policy's items
/// (records first, then each depth's children in application order) and scores each depth's children in one call.
pub(crate) struct PolicyScorer<'a> {
    state: &'a QuantityState,
    policy: &'a mut dyn DerivationPolicy,
    ops: &'a [Invocable],
    sentences: Vec<usize>,
    items: Vec<Derivation>,
    scores: Vec<f64>,
    /// Each item's node, in item order (records: their own nodes).
    nodes: Vec<NodeId>,
    item_of: HashMap<NodeId, usize>,
}

impl<'a> PolicyScorer<'a> {
    /// The records as level-0 items, scored first (as the policy has always been called).
    fn new(
        state: &'a QuantityState,
        policy: &'a mut dyn DerivationPolicy,
        ops: &'a [Invocable],
        g: &Graph,
        t: &QuantityTypes,
        records: &[NodeId],
    ) -> Result<Self, String> {
        let mut s = PolicyScorer {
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
        Ok(match super::supplied::set()?.op_of(&id.bytes()) {
            Some(op) => Transform::Alu(op),
            None => c.transform(),
        })
    }
}

impl AppliedScorer for PolicyScorer<'_> {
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

/// The derivation search as the driver's data. Work and expansions have no account of their own: the enumeration
/// bounds them (inputs × operations, `depth` steps, `beam` parents), as the caller states. The invoke, effect and
/// dense bounds are unused by exhaustive binding and stated as zero.
fn cycle_config(cfg: &DeriveConfig) -> CycleConfig {
    CycleConfig {
        search: Search::EXHAUSTIVE,
        max_steps: cfg.depth,
        beam: cfg.beam,
        max_branches: 1,
        max_rejected_nodes: 0,
        max_expansions: [u64::MAX; 3],
        max_work: [u64::MAX; 3],
        kind_log_prior: [0.0; 3],
        step: StepBounds {
            // one Result node, its operand edges
            region: StateBudgets {
                max_nodes: 1,
                max_edges: 2,
                max_dense_values: 0,
            },
            invoke: InvokeBounds {
                top_caps: 0,
                max_operands: 0,
                max_bindings: 0,
                bindings: Bindings::Distinct,
            },
            effect: EffectBounds {
                top_effects: 0,
                max_bindings: 0,
                max_versions: 0,
                store_bits: 0,
                work: 0,
                region: StateBudgets {
                    max_nodes: 0,
                    max_edges: 0,
                    max_dense_values: 0,
                },
            },
            dense: DenseBounds {
                top_maps: 0,
                max_operands: 0,
            },
        },
    }
}

/// Derivations over the quantity state held by the graph: the records' Quantity nodes are the cycle's inputs; each
/// derived value is written as a Result node as it is applied, and later steps read it there; the goal is linked to
/// every item (records included) by its probability (softmax over the policy's scores). Returns the derivation set
/// (the policy's view) and each item's node.
#[allow(clippy::too_many_arguments)]
pub fn derive_on_graph(
    state: &QuantityState,
    policy: &mut dyn DerivationPolicy,
    cfg: &DeriveConfig,
    alu: &Alu,
    g: &mut Graph,
    t: &QuantityTypes,
    records: &[NodeId],
    goal: NodeId,
) -> Result<(Derivations, Vec<NodeId>), String> {
    cfg.check()?;
    let supplied = super::supplied::set()?;
    let mut ops = Vec::with_capacity(cfg.ops.len() + cfg.capabilities.len());
    for &op in &cfg.ops {
        let e = (supplied.get(op)).ok_or_else(|| {
            format!(
                "{} is not an operation a derivation can be offered",
                op.name()
            )
        })?;
        ops.push(e.clone());
    }
    ops.extend(cfg.capabilities.iter().cloned());
    let scorer = RefCell::new(PolicyScorer::new(state, policy, &ops, g, t, records)?);
    let mut refused = 0;
    if cfg.depth > 0 {
        // the types every composed session interned at its start: no new type name
        let ct = CycleTypes::intern(g, crate::compose::SESSION_EFFECT_ROLES);
        let tr = InvokeTransform {
            caps: &ops,
            binding: Binding::Exhaustive {
                bound: (cfg.max_abs.clone()).map(|max_abs| ResultBound {
                    max_abs,
                    from_depth: cfg.bound_from,
                }),
                scorer: &scorer,
            },
            alu,
        };
        let depth = cfg.depth;
        // every derivation is a candidate answer (the selection decides among them); extend until the depth bound
        let test =
            move |_: &Graph, _: &CycleTypes, _: &[NodeId], at: &Partial| match at.depth() < depth {
                true => Verdict::Continue,
                false => Verdict::Accept,
            };
        let out = run_cycle(
            g,
            &ct,
            None,
            records,
            &[],
            &[&tr],
            &test,
            &cycle_config(cfg),
            None,
        )?;
        if !matches!(out.status, Status::Reached | Status::Exhausted) {
            return Err(format!("the derivation cycle stopped: {:?}", out.status));
        }
        refused = out.bound_refused_by_kind[Kind::Invoke.index()] as usize;
    }
    let s = scorer.into_inner();
    let probs = softmax(&s.scores);
    let d = Derivations {
        items: s.items,
        scores: s.scores,
        probs,
        refused,
    };
    link_candidates(&d, &s.nodes, goal, g, t).map_err(|e| format!("{e:?}"))?;
    Ok((d, s.nodes))
}
