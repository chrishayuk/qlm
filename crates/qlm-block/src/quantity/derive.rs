//! Derivations over quantity state: enumerated and executed by the engine, scored by a policy.

use super::transform::Transform;
use super::QuantityState;
use crate::cycle::selection::Reduction;
use crate::cycle::DerivationPolicy;
use crate::invoke::Invocable;
use qlm_alu::{Alu, AluOp, Value};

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
    /// Applications the derivation search may attempt, refused ones included. The read FAILS when this is reached
    /// (the cycle stops Spent): a bound that binds is never a silent truncation. Stated by the caller; at least 1
    /// when `depth` > 0 and an operation is offered (unused otherwise).
    pub max_expansions: u64,
    /// Program execution steps (the unit of `Invocable::work`) the derivation search may spend over all its
    /// applications, refused ones included; the read fails when it is spent. Not the ALU's `work_bits` (a bit size).
    /// Stated by the caller; at least 1 when `depth` > 0 and an operation is offered (unused otherwise).
    pub max_work: u64,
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
            c.check().map_err(|e| e.to_string())?; // DB-2: this caller's own error is a String
        }
        if self
            .max_abs
            .as_ref()
            .is_some_and(|m| m.as_rational().is_none())
        {
            return Err("max_abs must be a number".into());
        }
        // with no operation offered nothing is applied, so the budgets are unused (a section with depth > 0 and no
        // operations loads, as it always has)
        let offered = !self.ops.is_empty() || !self.capabilities.is_empty();
        if self.depth > 0 && offered && (self.max_expansions == 0 || self.max_work == 0) {
            return Err(
                "a derivation search with depth > 0 and operations to offer needs max_expansions and max_work of at \
                 least 1"
                    .into(),
            );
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
    /// Identity of the search configuration, ordered operations and result bound.
    /// Fixed ALU-only searches use v1. Searches with configurable capabilities
    /// use v2, including each offer's name, domain, contract, frame and limits.
    /// The policy and inputs remain separate.
    pub search: qlm_program::capability::Id,
    /// The policy that scored them ([`crate::cycle::DerivationPolicy::identity`]).
    pub policy: crate::cycle::PolicyIdentity,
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
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: usize::MAX,
        max_edges: usize::MAX,
        max_dense_values: 0,
    });
    let t = QuantityTypes::intern(&mut g);
    let records = write_records(state, &mut g, &t).map_err(|x| x.to_string())?;
    let question = crate::cycle::GraphWrite::Node {
        kind: NodeKind::Goal,
        provenance: QuantityOp::Question.observed(),
    };
    let goal = (crate::cycle::apply_writes(&mut g, None, &[question]))
        .map_err(|x| x.to_string())?
        .nodes[0]
        .1;
    Ok(derive_on_graph(state, policy, cfg, alu, &mut g, &t, &records, goal)?.0)
}

/// exp(s − max) / Σ, the sum in numpy's pairwise order. `None` when the scores make no distribution (as
/// [`crate::softmax`]); each caller says what that means.
pub(crate) fn softmax(s: &[f64]) -> Option<Vec<f64>> {
    Reduction::PairwiseProbability.apply(s.to_vec(), [], None)
}

#[cfg(test)]
mod softmax_tests {
    use super::softmax;
    const NEG: f64 = f64::NEG_INFINITY;

    /// The pairwise wrapper refuses as the public one does (no panic on a refused reduction).
    #[test]
    fn scores_without_a_distribution_are_none() {
        assert_eq!(softmax(&[NEG; 2]), None);
        assert_eq!(softmax(&[0.0, f64::NAN]), None);
        assert_eq!(softmax(&[0.0, f64::INFINITY]), None);
        assert_eq!(softmax(&[]), Some(vec![]));
        assert_eq!(softmax(&[NEG, 2.0]), Some(vec![0.0, 1.0]));
    }
}
