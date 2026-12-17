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
//! **Status, asking and saying** (three separate facts):
//! - status is the selector's choice alone: a Result with `status/committed` was accepted into the computational
//!   state (with every Result it consumed), one with `rejected` (the cycle's existing mark, [`crate::cycle::REJECTED`]) was refused and is still on the graph, one
//!   with neither is a candidate. [`commit_results`] and [`reject_result`] are the only writers;
//! - `asked` runs from what motivated a Result (a Goal here) to the Result the selector chose for it;
//! - saying is written by emission ([`said_writes`], applied by [`crate::cycle::apply_writes`]): the said Token carries the exact value said, `responds_to`
//!   the Goal, and `expresses` every Result on the graph known to have produced that value. Saying never changes a
//!   status, and a committed Result need never be said.
//!
//! Every write is bounded by the graph's [`StateBudgets`]; nothing here sets them.

use super::derive::derive_with;
use super::transform::Transform;
use super::{Derivation, DerivationPolicy, Derivations, DeriveConfig, Operand, QuantityState};
use crate::cycle::{GraphWrite, Place};
use qlm_alu::Alu;
use qlm_alu::{BigInt, Value};
use qlm_wgraph::basics::{NodeId, TypeId};
use qlm_wgraph::{Graph, Mode, ModelRef, NodeKind, Provenance, StateError};

/// What wrote a quantity node: the provenance `op` of the nodes the quantity state writes (one name each).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantityOp {
    /// A record written for one read (a frame's quantity parsed for that read only).
    Record,
    /// A read's Goal (the question it answers).
    Question,
    /// A quantity mention, written once when a read first needs its segment, and addressed thereafter.
    Mention,
}

impl QuantityOp {
    pub fn name(self) -> &'static str {
        match self {
            QuantityOp::Record => "record",
            QuantityOp::Question => "question",
            QuantityOp::Mention => "mention",
        }
    }

    /// The provenance of a node this op writes from the text (observed).
    pub fn observed(self) -> Provenance {
        prov(Mode::Observed, self.name(), None)
    }
}

/// The attribute and relation types the quantity state uses (interned in the graph).
#[derive(Clone, Copy, Debug)]
pub struct QuantityTypes {
    pub value: TypeId,
    pub sentence: TypeId,
    pub position: TypeId,
    pub level: TypeId,
    pub derived_from: TypeId,
    pub candidate: TypeId,
    /// Goal → the Result the selector chose for it (what motivated the Result).
    pub asked: TypeId,
    /// Boolean attribute of a Result: the selector accepted it into the computational state.
    pub committed: TypeId,
    /// Boolean attribute of a Result: the selector rejected it and it is still on the graph (the cycle's mark).
    pub rejected: TypeId,
    /// Boolean attribute of a Result: it was offered for a saying and the offer ended (its expression was said
    /// or passed over). Not a selector's judgement: a Result is never both expired and rejected by this mark.
    pub expired: TypeId,
    /// Said Token → the Goal the saying responds to.
    pub responds_to: TypeId,
    /// Said Token → each Result the saying is known to communicate.
    pub expresses: TypeId,
    /// Attribute of a said Token: the exact value said (not `value`, which marks operands).
    pub said_value: TypeId,
    /// Attribute of a said Token: how many Token nodes the said value spans, from this one.
    pub length: TypeId,
}

/// The names of the quantity graph's types: one constant per name, shared by the writers, the readers and the
/// reconstruction's authority table (`crate::compose::reconstruct::authority`).
pub mod names {
    pub const VALUE: &str = "value";
    pub const SENTENCE: &str = "sentence";
    pub const POSITION: &str = "position";
    pub const LEVEL: &str = "level";
    pub const DERIVED_FROM: &str = "derived_from";
    pub const CANDIDATE: &str = "candidate";
    pub const ASKED: &str = "asked";
    pub const COMMITTED: &str = "status/committed";
    pub const EXPIRED: &str = "status/expired";
    pub const RESPONDS_TO: &str = "responds_to";
    pub const EXPRESSES: &str = "expresses";
    pub const SAID_VALUE: &str = "said_value";
    pub const LENGTH: &str = "length";
}

impl QuantityTypes {
    pub fn intern(g: &mut Graph) -> QuantityTypes {
        QuantityTypes {
            value: g.types.id(names::VALUE),
            sentence: g.types.id(names::SENTENCE),
            position: g.types.id(names::POSITION),
            level: g.types.id(names::LEVEL),
            derived_from: g.types.id(names::DERIVED_FROM),
            candidate: g.types.id(names::CANDIDATE),
            asked: g.types.id(names::ASKED),
            committed: g.types.id(names::COMMITTED),
            rejected: g.types.id(crate::cycle::REJECTED),
            expired: g.types.id(names::EXPIRED),
            responds_to: g.types.id(names::RESPONDS_TO),
            expresses: g.types.id(names::EXPRESSES),
            said_value: g.types.id(names::SAID_VALUE),
            length: g.types.id(names::LENGTH),
        }
    }
}

impl QuantityTypes {
    /// The types as the graph already names them (None before any quantity was written on it).
    pub fn lookup(g: &Graph) -> Option<QuantityTypes> {
        let t = |n: &str| g.types.get(n);
        Some(QuantityTypes {
            value: t(names::VALUE)?,
            sentence: t(names::SENTENCE)?,
            position: t(names::POSITION)?,
            level: t(names::LEVEL)?,
            derived_from: t(names::DERIVED_FROM)?,
            candidate: t(names::CANDIDATE)?,
            asked: t(names::ASKED)?,
            committed: t(names::COMMITTED)?,
            rejected: t(crate::cycle::REJECTED)?,
            expired: t(names::EXPIRED)?,
            responds_to: t(names::RESPONDS_TO)?,
            expresses: t(names::EXPRESSES)?,
            said_value: t(names::SAID_VALUE)?,
            length: t(names::LENGTH)?,
        })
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
    write_records_bound(state, g, t, &[])
}

/// [`write_records`], except that record i is node `bound[i]` where that is given (an existing node carrying the
/// record's value: E7's said Result); `bound` shorter than the records leaves the rest new.
pub fn write_records_bound(
    state: &QuantityState,
    g: &mut Graph,
    t: &QuantityTypes,
    bound: &[Option<NodeId>],
) -> Result<Vec<NodeId>, StateError> {
    let mut out = Vec::with_capacity(state.records.len());
    for (i, r) in state.records.iter().enumerate() {
        if let Some(&Some(n)) = bound.get(i) {
            if g.attr(n, t.value) != Some(&r.value) {
                return Err(StateError::Malformed(
                    "a bound operand without its record's value",
                ));
            }
            out.push(n);
            continue;
        }
        let n = g.add_node(NodeKind::Quantity, QuantityOp::Record.observed())?;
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
        Transform::Alu(op) => {
            let p = (super::supplied::set().ok().and_then(|s| s.get(*op))).ok_or(
                StateError::Malformed("a supplied operation outside the supplied set"),
            )?;
            (Mode::Supplied, Some(ModelRef(p.id.bytes())))
        }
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

/// Marks `n` and every Result it was derived from committed (the selector's choice). A Result marked rejected
/// loses that mark: the two are never both present.
pub fn commit_results(g: &mut Graph, n: NodeId, t: &QuantityTypes) -> Result<(), StateError> {
    let mut todo = vec![n];
    while let Some(n) = todo.pop() {
        if g.kind(n) != Some(NodeKind::Result) || g.attr(n, t.committed) == Some(&Value::Bool(true))
        {
            continue;
        }
        if g.attr(n, t.rejected) == Some(&Value::Bool(true)) {
            g.set_attr(n, t.rejected, Value::Bool(false))?;
        }
        g.set_attr(n, t.committed, Value::Bool(true))?;
        todo.extend(g.edges(n, t.derived_from).iter().map(|e| e.dst));
    }
    Ok(())
}

/// Marks Result `n` rejected. Refused for a committed Result: a selector's acceptance is not withdrawn here.
pub fn reject_result(g: &mut Graph, n: NodeId, t: &QuantityTypes) -> Result<(), StateError> {
    if g.kind(n) != Some(NodeKind::Result) {
        return Err(StateError::Malformed("only a Result has a status"));
    }
    if g.attr(n, t.committed) == Some(&Value::Bool(true)) {
        return Err(StateError::Malformed("a committed Result is not rejected"));
    }
    g.set_attr(n, t.rejected, Value::Bool(true))
}

/// Whether Result `n` is an expired offer.
pub fn result_expired(g: &Graph, n: NodeId, t: &QuantityTypes) -> bool {
    g.attr(n, t.expired) == Some(&Value::Bool(true))
}

/// The status of Result `n`: (committed, rejected). Neither: a candidate.
pub fn result_status(g: &Graph, n: NodeId, t: &QuantityTypes) -> (bool, bool) {
    let is = |a| g.attr(n, a) == Some(&Value::Bool(true));
    (is(t.committed), is(t.rejected))
}

/// The writes that record that `value` was said over `length` Token nodes starting at `at`, in response to `goal`:
/// the value and the length on the Token, `responds_to` the Goal, and `expresses` each of `results`, the Results on
/// the graph known to have produced the said value, each with the weight the sayer gave it when it spoke (for the
/// numeric read, the derivation's probability in that read: a statistic of the read, not evidence of which Result
/// was meant). None is picked among them, none is created, and no status changes. Applied by
/// [`crate::cycle::apply_writes`], which checks room first: a refusal writes nothing.
pub fn said_writes(
    g: &Graph,
    at: Place,
    length: usize,
    value: Value,
    goal: NodeId,
    results: &[(NodeId, f64)],
) -> Result<Vec<GraphWrite>, StateError> {
    let at_token = match at {
        Place::Node(n) => g.kind(n) == Some(NodeKind::Token),
        Place::Token | Place::Earlier(_) => true,
        Place::Entity(_) => false,
    };
    if !at_token || g.kind(goal) != Some(NodeKind::Goal) {
        return Err(StateError::Malformed(
            "a saying runs from a Token to a Goal",
        ));
    }
    if results
        .iter()
        .any(|r| g.kind(r.0) != Some(NodeKind::Result))
    {
        return Err(StateError::Malformed("a saying expresses Results"));
    }
    let attr = |name: &str, value| GraphWrite::Attr {
        at: at.clone(),
        name: name.into(),
        value,
    };
    let edge = |relation: &str, to, weight| GraphWrite::Edge {
        from: at.clone(),
        relation: relation.into(),
        to: Place::Node(to),
        weight,
        replace: false,
    };
    let mut w = vec![
        attr(names::SAID_VALUE, value),
        attr(names::LENGTH, int(length)),
        edge(names::RESPONDS_TO, goal, 1.0),
    ];
    w.extend(results.iter().map(|&(r, p)| edge(names::EXPRESSES, r, p)));
    Ok(w)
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
    /// Each record's sentence in the frame: read where a record's node has none (a bound Result).
    pub sentences: Vec<usize>,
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
            // an addressed record (a mention, or the Result a mention is) has its sentence in this frame only
            _ => *self
                .sentences
                .get(k)
                .ok_or_else(|| format!("record node {n} has no sentence"))?,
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
        sentences: state.records.iter().map(|r| r.sentence).collect(),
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
