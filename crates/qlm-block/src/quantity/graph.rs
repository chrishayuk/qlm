//! Quantity state and derivations on the working graph (graph-native convergence, window 2).
//!
//! Each record becomes a Quantity node with exact attributes (its value, sentence and position;
//! provenance Observed). The question becomes a Goal node. Each derivation beyond level 0 becomes
//! a Result node:
//! - an exact `value` attribute and a `level`;
//! - `derived_from` edges to its operands, which are the Quantity nodes and the earlier Result nodes
//!   it consumed (a later derivation reads an earlier result through the graph);
//! - provenance: Supplied for an ALU operation, Acquired for a capability, with the capability's
//!   content identity as its model reference.
//!
//! The goal's `candidate` edges carry each derivation's probability, so the answer distribution is a
//! read of the graph ([`answer_values`]), identical to [`Derivations::values`].
//!
//! [`derive_on_graph`] makes the graph the substrate: every transformation reads its operands from
//! node attributes and writes its result as a node before the next level reads it.
//!
//! Every write is bounded by the graph's [`StateBudgets`]; nothing here sets them.

use super::derive::derive_with;
use super::transform::Transform;
use super::{Derivation, DerivationPolicy, Derivations, DeriveConfig, Operand, QuantityState};
use qlm_alu::Alu;
use qlm_alu::{BigInt, Value};
use qlm_wgraph::basics::{NodeId, TypeId};
use qlm_wgraph::{Graph, Mode, ModelRef, NodeKind, Provenance, StateError};

/// The attribute and relation types the quantity state uses (interned in the graph).
#[derive(Clone, Copy, Debug)]
pub struct QuantityTypes {
    pub value: TypeId,
    pub sentence: TypeId,
    pub position: TypeId,
    pub level: TypeId,
    pub derived_from: TypeId,
    pub candidate: TypeId,
}

impl QuantityTypes {
    pub fn intern(g: &mut Graph) -> QuantityTypes {
        QuantityTypes {
            value: g.types.id("value"),
            sentence: g.types.id("sentence"),
            position: g.types.id("position"),
            level: g.types.id("level"),
            derived_from: g.types.id("derived_from"),
            candidate: g.types.id("candidate"),
        }
    }
}

fn int(i: usize) -> Value {
    Value::Int(BigInt::from(i))
}

fn prov(mode: Mode, op: &str, by: Option<ModelRef>) -> Provenance {
    Provenance {
        mode,
        by,
        op: op.to_string(),
    }
}

/// Writes one Quantity node per record (in record order) and returns their ids.
pub fn write_records(
    state: &QuantityState,
    g: &mut Graph,
    t: &QuantityTypes,
) -> Result<Vec<NodeId>, StateError> {
    let mut out = Vec::with_capacity(state.records.len());
    for r in &state.records {
        let n = g.add_node(NodeKind::Quantity, prov(Mode::Observed, "record", None))?;
        g.set_attr(n, t.value, r.value.clone())?;
        g.set_attr(n, t.sentence, int(r.sentence))?;
        g.set_attr(n, t.position, int(r.position))?;
        out.push(n);
    }
    Ok(out)
}

/// Writes one derivation: a level-0 item is its record's node; a derived item becomes a Result node
/// (value, level, `derived_from` edges to the nodes it consumed, provenance).
fn write_item(
    item: &Derivation,
    records: &[NodeId],
    nodes: &[NodeId],
    g: &mut Graph,
    t: &QuantityTypes,
) -> Result<NodeId, StateError> {
    let Some(tr) = &item.op else {
        return match item.operands.as_slice() {
            [Operand::Record(i)] => (records.get(*i).copied())
                .ok_or(StateError::Malformed("a record index outside the records")),
            _ => Err(StateError::Malformed("a level-0 item is one record")),
        };
    };
    let (mode, by) = match tr {
        Transform::Alu(_) => (Mode::Supplied, None),
        Transform::Capability { id, .. } => (Mode::Acquired, Some(ModelRef(id.bytes()))),
    };
    let from = (item.operands.iter())
        .map(|o| {
            match *o {
                Operand::Record(i) => records.get(i).copied(),
                Operand::Derived(i) => nodes.get(i).copied(),
            }
            .ok_or(StateError::Malformed("an operand is not yet written"))
        })
        .collect::<Result<Vec<NodeId>, _>>()?;
    let n = write_result(
        g,
        (t.value, t.derived_from),
        item.value.clone(),
        &from,
        prov(mode, &tr.name(), by),
    )?;
    g.set_attr(n, t.level, int(item.level))?;
    Ok(n)
}

/// Writes a computed value as a **Result** node: provenance `prov`, the exact value as attribute `types.0`
/// (`value`), and a `types.1` (`derived_from`) edge to each node in `from`, in order. The one writer of Result
/// nodes for derivations, invoked capabilities and effect queries; a caller adds what is its own (a level, a
/// goal's `candidate` edge) and checks room first when it needs the write to be atomic.
pub fn write_result(
    g: &mut Graph,
    types: (TypeId, TypeId),
    value: Value,
    from: &[NodeId],
    prov: Provenance,
) -> Result<NodeId, StateError> {
    let n = g.add_node(NodeKind::Result, prov)?;
    g.set_attr(n, types.0, value)?;
    for &src in from {
        g.add_edge(n, types.1, src, 1.0)?;
    }
    Ok(n)
}

/// Writes a derivation set computed elsewhere as Result nodes (level-0 items are the records' own
/// nodes), links the goal to every item by its probability, and returns each item's node.
/// [`derive_on_graph`] is the one derivation path; this records a set it returned on another graph (the
/// Python binding `write_quantities`), and derives nothing.
pub fn write_derivations(
    d: &Derivations,
    records: &[NodeId],
    goal: NodeId,
    g: &mut Graph,
    t: &QuantityTypes,
) -> Result<Vec<NodeId>, StateError> {
    let mut nodes: Vec<NodeId> = Vec::with_capacity(d.items.len());
    for item in &d.items {
        let n = write_item(item, records, &nodes, g, t)?;
        nodes.push(n);
    }
    link_candidates(d, &nodes, goal, g, t)?;
    Ok(nodes)
}

fn link_candidates(
    d: &Derivations,
    nodes: &[NodeId],
    goal: NodeId,
    g: &mut Graph,
    t: &QuantityTypes,
) -> Result<(), StateError> {
    for (&n, &p) in nodes.iter().zip(&d.probs) {
        g.add_edge(goal, t.candidate, n, p)?;
    }
    Ok(())
}

/// The working graph as the derivations' state: records are Quantity nodes, every operand value
/// is read from a node's `value` attribute, and each new item is written as a node at once, so a
/// later level reads the earlier result from the graph, not from memory.
pub struct GraphDerivation<'g> {
    pub g: &'g mut Graph,
    pub t: QuantityTypes,
    pub records: Vec<NodeId>,
    /// Each item's node, in item order.
    pub nodes: Vec<NodeId>,
}

impl GraphDerivation<'_> {
    fn value(&self, n: NodeId) -> Result<Value, String> {
        self.g
            .attr(n, self.t.value)
            .cloned()
            .ok_or_else(|| format!("node {n} has no value"))
    }
    pub(super) fn records(&self) -> usize {
        self.records.len()
    }
    /// Record `k`'s value and sentence.
    pub(super) fn record(&self, k: usize) -> Result<(Value, usize), String> {
        let n = *self.records.get(k).ok_or("no such record")?;
        let s = match self.g.attr(n, self.t.sentence) {
            Some(Value::Int(i)) => num_traits::ToPrimitive::to_usize(i).ok_or("bad sentence")?,
            _ => return Err(format!("record node {n} has no sentence")),
        };
        Ok((self.value(n)?, s))
    }
    /// The value of item `ix` (already written by `wrote`).
    pub(super) fn item_value(&self, ix: usize, _: &[Derivation]) -> Result<Value, String> {
        self.value(*self.nodes.get(ix).ok_or("no such item node")?)
    }
    /// A new item, at index `ix`: written as its node.
    pub(super) fn wrote(&mut self, ix: usize, d: &Derivation) -> Result<(), String> {
        debug_assert_eq!(ix, self.nodes.len());
        let n = write_item(d, &self.records, &self.nodes, self.g, &self.t)
            .map_err(|e| format!("{e:?}"))?;
        self.nodes.push(n);
        Ok(())
    }
}

/// Derivations over the quantity state held by the graph: the operands of every transformation
/// are read from the Quantity nodes `records` and from earlier Result nodes, each result is written
/// as it is derived, and the goal is linked to every item by its probability. Returns the
/// derivation set (the policy's view) and each item's node.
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
    let mut src = GraphDerivation {
        g,
        t: *t,
        records: records.to_vec(),
        nodes: Vec::new(),
    };
    let d = derive_with(state, policy, cfg, alu, &mut src)?;
    let nodes = src.nodes;
    link_candidates(&d, &nodes, goal, g, t).map_err(|e| format!("{e:?}"))?;
    Ok((d, nodes))
}

/// The goal's answer distribution, read from the graph: candidate weights summed by value, in the
/// order the candidates were linked (as [`Derivations::values`]).
pub fn answer_values(g: &Graph, goal: NodeId, t: &QuantityTypes) -> Vec<(Value, f64)> {
    let mut out: Vec<(Value, f64)> = Vec::new();
    let mut at: std::collections::HashMap<Value, usize> = std::collections::HashMap::new();
    for e in g.edges(goal, t.candidate) {
        let Some(v) = g.attr(e.dst, t.value) else {
            continue;
        };
        match at.get(v) {
            Some(&i) => out[i].1 += e.weight,
            None => {
                at.insert(v.clone(), out.len());
                out.push((v.clone(), e.weight));
            }
        }
    }
    out
}
