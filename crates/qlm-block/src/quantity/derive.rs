//! Derivations over quantity state: enumerated and executed by the engine, scored by a policy.

use super::transform::Transform;
use super::QuantityState;
use crate::invoke::Invocable;
use crate::readout::pairwise_sum;
use qlm_alu::{Alu, AluOp, Value};
use std::ops::Range;

/// An operand of a derivation: a record of the state, or an earlier derivation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand {
    Record(usize),
    Derived(usize),
}

/// One derivation: a record (level 0, no operation) or an operation over two operands.
#[derive(Clone, Debug, PartialEq)]
pub struct Derivation {
    pub value: Value,
    pub level: usize,
    pub op: Option<Transform>,
    pub operands: Vec<Operand>,
    /// The records it uses, ascending.
    pub used: Vec<usize>,
    /// The latest sentence among the records it uses.
    pub last_sentence: usize,
}

/// Scores derivations. The engine calls it once per level with every item so far and the range
/// of the new level's items; it returns one score per new item (log-linear: P ∝ exp(score)).
/// The policy is the learned, experimental part; the engine never scores by itself.
pub trait DerivationPolicy {
    fn score(
        &mut self,
        state: &QuantityState,
        items: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, String>;
}

/// Which derivations are enumerated. There are no defaults: the caller states every bound.
#[derive(Clone, Debug)]
pub struct DeriveConfig {
    /// The operations, in enumeration order (binary ALU operations).
    pub ops: Vec<AluOp>,
    /// Deepest level (0: records only).
    pub depth: usize,
    /// Items of a level extended to the next (the best by score; ties in enumeration order).
    pub beam: usize,
    /// Results with |v| above this bound are not items, from level `bound_from` on.
    pub max_abs: Option<Value>,
    pub bound_from: usize,
    /// Acquired capabilities offered after the ALU operations, in this order (empty: ALU only).
    /// Each is binary (two inputs, one output).
    pub capabilities: Vec<Invocable>,
}

impl DeriveConfig {
    pub fn check(&self) -> Result<(), String> {
        if let Some(op) = self.ops.iter().find(|op| op.arity() != 2) {
            return Err(format!("{op} is not a binary operation"));
        }
        for c in &self.capabilities {
            if c.arity() != 2 {
                return Err(format!(
                    "capability {} is not binary with one output",
                    c.name
                ));
            }
            c.check()?;
        }
        if self
            .max_abs
            .as_ref()
            .is_some_and(|m| m.as_rational().is_none())
        {
            return Err("max_abs must be a number".into());
        }
        Ok(())
    }
}

/// Every derivation of a state, its score and its probability.
#[derive(Clone, Debug, PartialEq)]
pub struct Derivations {
    pub items: Vec<Derivation>,
    pub scores: Vec<f64>,
    pub probs: Vec<f64>,
    /// Applications the ALU refused for a caller bound (not counted: invalid ones such as a
    /// zero divisor, which are never derivations).
    pub refused: usize,
}

impl Derivations {
    /// P(value): the probabilities of the derivations of each value, summed in enumeration
    /// order; values in order of first derivation.
    pub fn values(&self) -> Vec<(Value, f64)> {
        let mut out: Vec<(Value, f64)> = Vec::new();
        let mut at: std::collections::HashMap<Value, usize> = std::collections::HashMap::new();
        for (d, &p) in self.items.iter().zip(&self.probs) {
            match at.get(&d.value) {
                Some(&i) => out[i].1 += p,
                None => {
                    at.insert(d.value.clone(), out.len());
                    out.push((d.value.clone(), p));
                }
            }
        }
        out
    }
}

/// Enumerate, execute and score the derivations of `state`, on a working graph of its own.
///
/// There is one derivation path, [`super::graph::derive_on_graph`]: this writes the records and a
/// goal into a graph it creates, derives there and drops the graph, for a caller that wants the
/// set and has no graph to keep it in. That graph is bounded by the enumeration itself (the
/// records, `cfg.depth` and `cfg.beam`), as every caller-stated bound of the derivation.
pub fn derive(
    state: &QuantityState,
    policy: &mut dyn DerivationPolicy,
    cfg: &DeriveConfig,
    alu: &Alu,
) -> Result<Derivations, String> {
    use super::graph::{derive_on_graph, write_records, QuantityOp, QuantityTypes};
    use qlm_wgraph::{Graph, NodeKind, Predict, StateBudgets};
    cfg.check()?;
    let e = |e: qlm_wgraph::StateError| format!("{e:?}");
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: usize::MAX,
        max_edges: usize::MAX,
        max_dense_values: 0,
    });
    let t = QuantityTypes::intern(&mut g);
    let records = write_records(state, &mut g, &t).map_err(e)?;
    let goal = g
        .add_node(NodeKind::Goal, QuantityOp::Question.observed())
        .map_err(e)?;
    Ok(derive_on_graph(state, policy, cfg, alu, &mut g, &t, &records, goal)?.0)
}

/// exp(s − max) / Σ, the sum in numpy's pairwise order.
pub(crate) fn softmax(s: &[f64]) -> Vec<f64> {
    if s.is_empty() {
        return Vec::new();
    }
    let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = s.iter().map(|&x| (x - m).exp()).collect();
    let z = pairwise_sum(&e);
    e.iter().map(|&x| x / z).collect()
}
