//! The types computation writes on the working graph, and the writes of a computed value as a Result node.
//!
//! A Result node has an exact `value` attribute, a `level`, `derived_from` edges to its operands (the nodes and earlier
//! Results it consumed: a later step reads an earlier result through the graph) and provenance: Supplied for an ALU
//! operation, Acquired for a capability, with the capability's content identity as its model reference.
//!
//! **Status and asking:** a Result with `status/committed` was accepted into the computational state (with every
//! Result it consumed), one with `rejected` ([`crate::cycle::REJECTED`]) was refused and is still on the graph, one
//! with neither is a candidate. [`crate::cycle::selection::commit`] writes the first. `asked` runs from what motivated a
//! Result (a Goal) to the Result the selector chose for it.
//!
//! Every write is bounded by the graph's budgets; nothing here sets them.

#[cfg(test)]
use crate::cycle::{apply_writes, WriteRefusal};
use crate::cycle::{GraphWrite, Place};
use crate::state::{Graph, NodeKind, Provenance};
use crate::state::{NodeId, TypeId};
use qlm_alu::Value;

/// The attribute and relation types computation uses (interned in the graph).
#[derive(Clone, Copy, Debug)]
pub struct QuantityTypes {
    pub value: TypeId,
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
}

/// The names of the quantity graph's types: one constant per name, shared by the writers, the readers and the
/// reconstruction's authority table (`crate::compose::reconstruct::authority`).
pub mod names {
    pub const VALUE: &str = "value";
    pub const LEVEL: &str = "level";
    // the selection's names (the one contract that commits and expires: crate::cycle::selection)
    pub use crate::cycle::selection::names::{
        ASKED, CANDIDATE, COMMITTED, DERIVED_FROM, EXPIRED, EXPRESSES,
    };
}

impl QuantityTypes {
    pub fn intern(g: &mut Graph) -> QuantityTypes {
        Self::declare_in(&mut crate::state::TypedWrite::direct(g)).expect("static type namespace")
    }

    /// Declare into the caller's transaction so a late name refusal rolls back earlier names.
    pub fn declare_in(
        g: &mut crate::state::TypedWrite<'_>,
    ) -> Result<Self, crate::state::StateError> {
        Ok(QuantityTypes {
            value: g.intern(names::VALUE)?,
            level: g.intern(names::LEVEL)?,
            derived_from: g.intern(names::DERIVED_FROM)?,
            candidate: g.intern(names::CANDIDATE)?,
            asked: g.intern(names::ASKED)?,
            committed: g.intern(names::COMMITTED)?,
            rejected: g.intern(crate::cycle::REJECTED)?,
            expired: g.intern(names::EXPIRED)?,
        })
    }
}

impl QuantityTypes {
    /// The types as the graph already names them (None before any quantity was written on it).
    pub fn lookup(g: &Graph) -> Option<QuantityTypes> {
        let t = |n: &str| g.types.get(n);
        Some(QuantityTypes {
            value: t(names::VALUE)?,
            level: t(names::LEVEL)?,
            derived_from: t(names::DERIVED_FROM)?,
            candidate: t(names::CANDIDATE)?,
            asked: t(names::ASKED)?,
            committed: t(names::COMMITTED)?,
            rejected: t(crate::cycle::REJECTED)?,
            expired: t(names::EXPIRED)?,
        })
    }
}

/// The writes of a computed value as a **Result** node (the list's [`Place::New`] 0): provenance `prov`, the exact
/// value as attribute `types.0` (`value`), and a `types.1` (`derived_from`) edge to each node in `from`, in order.
/// A caller adds its own writes (a level, a goal's `candidate` edge) to the same list.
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

/// The status of Result `n`: (committed, rejected). Neither: a candidate.
pub fn result_status(g: &Graph, n: NodeId, t: &QuantityTypes) -> (bool, bool) {
    let is = |a| g.attr(n, a) == Some(&Value::Bool(true));
    (is(t.committed), is(t.rejected))
}

#[cfg(test)]
/// Writes a computed value as a Result node on its own.
pub(crate) fn write_result(
    g: &mut Graph,
    types: (TypeId, TypeId),
    value: Value,
    from: &[NodeId],
    prov: Provenance,
) -> Result<NodeId, WriteRefusal> {
    let writes = result_writes(g, types, value, from, prov);
    Ok(apply_writes(g, None, &writes)?.nodes[0].1)
}
