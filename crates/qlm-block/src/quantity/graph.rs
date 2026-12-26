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
//!   with neither is a candidate. [`crate::cycle::selection::commit`] and [`reject_result`] are the only writers;
//! - `asked` runs from what motivated a Result (a Goal here) to the Result the selector chose for it;
//! - saying is written by emission ([`said_writes`], applied by [`crate::cycle::apply_writes`]): the said Token carries the exact value said, `responds_to`
//!   the Goal, and `expresses` every Result on the graph known to have produced that value. Saying never changes a
//!   status, and a committed Result need never be said.
//!
//! Every write is bounded by the graph's [`StateBudgets`]; nothing here sets them.

use super::{Derivations, QuantityState};
pub(crate) mod uses;

/// The record count marks a normalized read even when no operand
/// repeats. Keep this ownership after expiry. Direct invocations
/// may chain on their own Goals but cannot extend that distribution.
pub(crate) fn has_numeric_read(g: &Graph, t: &QuantityTypes, goal: NodeId) -> bool {
    g.attr(goal, t.records).is_some()
        || g.types
            .get(uses::PARENTS)
            .is_some_and(|r| g.attr(goal, r).is_some())
}
use crate::cycle::{apply_writes, GraphWrite, Place, WriteRefusal};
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
    /// Attribute of a read's Goal: how many of its first `candidate` edges are the read's records (its inputs). The
    /// candidates after them are what the read derived, whichever read first wrote their nodes (a derivation equal to
    /// held work is that work: constitution rule 4).
    pub records: TypeId,
}

/// The names of the quantity graph's types: one constant per name, shared by the writers, the readers and the
/// reconstruction's authority table (`crate::compose::reconstruct::authority`).
pub mod names {
    pub const VALUE: &str = "value";
    pub const SENTENCE: &str = "sentence";
    pub const POSITION: &str = "position";
    pub const LEVEL: &str = "level";
    // the selection's names (the one contract that commits and expires: crate::cycle::selection)
    pub use crate::cycle::selection::names::{
        ASKED, CANDIDATE, COMMITTED, DERIVED_FROM, EXPIRED, EXPRESSES,
    };
    pub const RESPONDS_TO: &str = "responds_to";
    pub const SAID_VALUE: &str = "said_value";
    pub const LENGTH: &str = "length";
    /// Who holds a quantity: from the quantity mention to the holder's mention Token (S3 §1; [`super::super::holders`]).
    pub const HOLDER: &str = "quantity.holder";
    pub const RECORDS: &str = "records";
}

impl QuantityTypes {
    pub fn intern(g: &mut Graph) -> QuantityTypes {
        Self::declare_in(&mut qlm_wgraph::TypedWrite::direct(g)).expect("static type namespace")
    }

    /// Declare into the caller's transaction so a late name refusal rolls back earlier names.
    pub fn declare_in(g: &mut qlm_wgraph::TypedWrite<'_>) -> Result<Self, qlm_wgraph::StateError> {
        Ok(QuantityTypes {
            value: g.intern(names::VALUE)?,
            sentence: g.intern(names::SENTENCE)?,
            position: g.intern(names::POSITION)?,
            level: g.intern(names::LEVEL)?,
            derived_from: g.intern(names::DERIVED_FROM)?,
            candidate: g.intern(names::CANDIDATE)?,
            asked: g.intern(names::ASKED)?,
            committed: g.intern(names::COMMITTED)?,
            rejected: g.intern(crate::cycle::REJECTED)?,
            expired: g.intern(names::EXPIRED)?,
            responds_to: g.intern(names::RESPONDS_TO)?,
            expresses: g.intern(names::EXPRESSES)?,
            said_value: g.intern(names::SAID_VALUE)?,
            length: g.intern(names::LENGTH)?,
            records: g.intern(names::RECORDS)?,
        })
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
            records: t(names::RECORDS)?,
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
) -> Result<Vec<NodeId>, WriteRefusal> {
    write_records_bound(state, g, t, &[])
}

/// [`write_records`], except that record i is node `bound[i]` where that is given (an existing node carrying the
/// record's value: E7's said Result); `bound` shorter than the records leaves the rest new.
pub fn write_records_bound(
    state: &QuantityState,
    g: &mut Graph,
    t: &QuantityTypes,
    bound: &[Option<NodeId>],
) -> Result<Vec<NodeId>, WriteRefusal> {
    // one list for every new record: checked, budget included, before anything is written (all or nothing)
    let mut w = Vec::new();
    let mut fresh = Vec::new();
    for (i, r) in state.records.iter().enumerate() {
        if let Some(&Some(n)) = bound.get(i) {
            if g.attr(n, t.value) != Some(&r.value) {
                return Err(WriteRefusal::State(StateError::Malformed(
                    "a bound operand without its record's value",
                )));
            }
            continue;
        }
        let at = Place::New(fresh.len());
        fresh.push(i);
        w.push(GraphWrite::Node {
            kind: NodeKind::Quantity,
            provenance: QuantityOp::Record.observed(),
        });
        for (name, value) in [
            (names::VALUE, r.value.clone()),
            (names::SENTENCE, int(r.sentence)),
            (names::POSITION, int(r.position)),
        ] {
            w.push(GraphWrite::Attr {
                at: at.clone(),
                name: name.into(),
                value,
            });
        }
    }
    let applied = apply_writes(g, None, &w)?;
    let mut new = applied.nodes.iter().map(|n| n.1);
    Ok((0..state.records.len())
        .map(|i| match bound.get(i) {
            Some(&Some(n)) => n,
            _ => new.next().expect("one node per new record"),
        })
        .collect())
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
) -> Result<NodeId, WriteRefusal> {
    let applied = apply_writes(g, None, &result_writes(g, types, value, from, prov))?;
    Ok(applied.nodes[0].1)
}

/// The writes of [`write_result`]: the Result node (the list's [`Place::New`] 0), its value, and its `derived_from`
/// edges, for a caller that adds its own writes (a level, a goal's `candidate` edge) to the same list.
pub fn result_writes(
    g: &Graph,
    types: (TypeId, TypeId),
    value: Value,
    from: &[NodeId],
    prov: Provenance,
) -> Vec<GraphWrite> {
    let at = Place::New(0);
    let mut w = vec![
        GraphWrite::Node {
            kind: NodeKind::Result,
            provenance: prov,
        },
        GraphWrite::Attr {
            at: at.clone(),
            name: g.types.name(types.0).to_string(),
            value,
        },
    ];
    let rel = g.types.name(types.1).to_string();
    w.extend(from.iter().map(|&src| GraphWrite::Edge {
        from: at.clone(),
        relation: rel.clone(),
        to: Place::Node(src),
        weight: 1.0,
    }));
    w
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
        // a node this list adds is never a Token (the document adds Tokens)
        Place::New(_) => false,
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
    };
    let mut w = vec![
        attr(names::SAID_VALUE, value),
        attr(names::LENGTH, int(length)),
        edge(names::RESPONDS_TO, goal, 1.0),
    ];
    w.extend(results.iter().map(|&(r, p)| edge(names::EXPRESSES, r, p)));
    Ok(w)
}

/// Links `goal` to each derivation node by its probability (`candidate` edges, in item order), in one checked write.
pub(crate) fn link_candidates(
    d: &Derivations,
    nodes: &[NodeId],
    goal: NodeId,
    g: &mut Graph,
    t: &QuantityTypes,
) -> Result<(), WriteRefusal> {
    let rel = g.types.name(t.candidate).to_string();
    let mut w: Vec<GraphWrite> = (nodes.iter().zip(&d.probs))
        .map(|(&n, &p)| GraphWrite::Edge {
            from: Place::Node(goal),
            relation: rel.clone(),
            to: Place::Node(n),
            weight: p,
        })
        .collect();
    // the boundary between the read's inputs and what it derived (level-0 items are the records)
    let records = d.items.iter().take_while(|i| i.op.is_none()).count();
    w.push(GraphWrite::Attr {
        at: Place::Node(goal),
        name: g.types.name(t.records).to_string(),
        value: int(records),
    });
    uses::record(d, nodes, goal, &mut w);
    apply_writes(g, None, &w)?;
    Ok(())
}

pub use super::derive_cycle::derive_on_graph;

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
