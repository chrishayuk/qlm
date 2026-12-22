//! Passing a resolved identity to another computation. A reference is an
//! ordinary Result. Its argument is the identified occurrence, so the common
//! write routine pins the identity revision. No address by word or value.
//! Neither operation runs as a side effect of scoring a distribution.
use super::{IdentityReadError, Resolution};
use crate::cycle::selection::{self, EligibilityError};
use crate::cycle::WriteRefusal;
use crate::quantity::graph::named_result_writes;
use qlm_alu::Value;
use qlm_wgraph::{basics::NodeId, Graph, Mode, NodeKind, Provenance};

/// Handles are opt-in. They never join ordinary valued operands by accident.
pub const REFERENCE: &str = "identity.reference";
const BIND: &str = REFERENCE;
const READ: &str = "identity.payload";

#[derive(Debug, PartialEq)]
pub enum Refusal {
    Identity(IdentityReadError),
    Eligibility(EligibilityError),
    /// The original pending scope or all alternatives remain available.
    Unresolved(Resolution),
    Absent(NodeId),
    Ineligible(NodeId),
    InvalidReference(NodeId),
    NoPayload(NodeId),
    Write(WriteRefusal),
}

fn require(g: &Graph, n: NodeId) -> Result<(), Refusal> {
    if g.kind(n).is_none() {
        return Err(Refusal::Absent(n));
    }
    if !crate::slots::is_current(g, n)
        || !selection::is_eligible(g, n).map_err(Refusal::Eligibility)?
    {
        return Err(Refusal::Ineligible(n));
    }
    Ok(())
}

fn supplied(op: &str) -> Provenance {
    Provenance {
        mode: Mode::Supplied,
        by: None,
        op: op.into(),
    }
}

/// Record one use of an already identified occurrence. The caller supplies
/// the owner of the decision, never the chosen endpoint. No payload access.
/// A larger weight does not resolve competing identities. The graph's node
/// and edge budgets include the Result, its dependency and the revision pin.
pub fn bind(g: &mut Graph, owner: NodeId) -> Result<NodeId, Refusal> {
    require(g, owner)?;
    let resolution = super::resolve(g, owner).map_err(Refusal::Identity)?;
    let Resolution::Identified(choices) = &resolution else {
        return Err(Refusal::Unresolved(resolution));
    };
    let [(target, _)] = choices.as_slice() else {
        return Err(Refusal::Unresolved(resolution));
    };
    let target = *target;
    require(g, target)?;
    let value = Value::Ref(g.node_ref(target).ok_or(Refusal::Absent(target))?);
    let writes = named_result_writes(
        (REFERENCE, selection::names::DERIVED_FROM),
        value,
        &[owner],
        supplied(BIND),
    );
    Ok(crate::cycle::apply_writes(g, None, &writes)
        .map_err(Refusal::Write)?
        .nodes[0]
        .1)
}

/// Follow a retained reference without materialising its payload. A literal
/// node number, a copied Ref and an unpinned Result are insufficient.
pub fn target(g: &Graph, use_node: NodeId) -> Result<NodeId, Refusal> {
    require(g, use_node)?;
    let bad = || Refusal::InvalidReference(use_node);
    if g.kind(use_node) != Some(NodeKind::Result) || g.provenance(use_node) != Some(&supplied(BIND))
    {
        return Err(bad());
    }
    let handle = g.types.get(REFERENCE).ok_or_else(bad)?;
    let Some(Value::Ref(r)) = g.attr(use_node, handle) else {
        return Err(bad());
    };
    let to = g.resolve(*r).ok_or_else(bad)?;
    let deps = g.edges(
        use_node,
        g.types
            .get(selection::names::DERIVED_FROM)
            .ok_or_else(bad)?,
    );
    let [owner, pin] = deps.as_slice() else {
        return Err(bad());
    };
    let candidates =
        super::revision_candidates(g, owner.dst, pin.dst).map_err(Refusal::Identity)?;
    if !matches!(candidates.as_slice(), [c] if c.node==to)
        || super::revision(g, owner.dst).map_err(Refusal::Identity)? != Some(pin.dst)
    {
        return Err(bad());
    }
    require(g, to)?;
    Ok(to)
}

/// Materialise only on explicit operand demand. The Result depends on
/// both the reference use and the addressed occurrence. Missing data is
/// refused without trying another candidate or interpreting a token id.
pub fn materialise(g: &mut Graph, use_node: NodeId) -> Result<NodeId, Refusal> {
    let to = target(g, use_node)?;
    use crate::cycle::{apply_writes, GraphWrite, Place};
    use crate::quantity::graph::{names, result_writes};
    let field = g.types.get(names::VALUE).ok_or(Refusal::NoPayload(to))?;
    let payload = g.attr(to, field).ok_or(Refusal::NoPayload(to))?.clone();
    let revision = g.attr_revision(to, field).ok_or(Refusal::NoPayload(to))?;
    let from = g
        .types
        .get(names::DERIVED_FROM)
        .ok_or(Refusal::InvalidReference(use_node))?;
    let mut writes = result_writes(g, (field, from), payload, &[use_node, to], supplied(READ));
    for (name, value) in [
        (
            selection::names::VALUE_SOURCE,
            Value::Ref(g.node_ref(to).ok_or(Refusal::Absent(to))?),
        ),
        (
            selection::names::VALUE_REVISION,
            Value::Int(revision.into()),
        ),
    ] {
        writes.push(GraphWrite::Attr {
            at: Place::New(0),
            name: name.into(),
            value,
        });
    }
    Ok(apply_writes(g, None, &writes)
        .map_err(Refusal::Write)?
        .nodes[0]
        .1)
}
