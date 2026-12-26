//! Mutable boundary of a binding wake. No preflight information can
//! escape this call or be reused on a different graph. Only the
//! identity writer and binding settlement can intervene.
use super::*;
use crate::compose::{
    edit_request::GraphEditError::{self, Mention, Slot},
    graph_edit::{repoint_charged, GraphEdit, MentionEditError},
    slot_edit::SlotEditError,
    StepCosts, StepLimits,
};

#[allow(clippy::too_many_arguments)]
pub(crate) fn repoint(
    g: &mut qlm_wgraph::TypedWrite<'_>,
    writer: &mut crate::cycle::Physical,
    admitted: &mut u64,
    (mention, to): (NodeId, NodeId),
    max: usize,
    limits: StepLimits,
    costs: &mut StepCosts,
    cancel: &dyn Fn() -> bool,
    mut charge: impl FnMut(&mut StepCosts, u64, u64) -> Result<(), MentionEditError>,
) -> Result<GraphEdit, GraphEditError> {
    let refused = |e| {
        if matches!(e, crate::slots::SlotWriteError::Cancelled) {
            return GraphEditError::Cancelled;
        }
        Slot(match e {
            crate::slots::SlotWriteError::Sequence(cause) => SlotEditError::State(cause),
            crate::slots::SlotWriteError::Write(cause) => SlotEditError::Write(cause),
            other => SlotEditError::Version(other),
        })
    };
    let requests =
        affected(g, mention, Some(to), limits, costs, cancel, admitted).map_err(refused)?;
    // The decoded request set stays live through both the identity change
    // and wake. Bound it alongside the inverse records of each writer.
    g.reserve_scratch(requests.held())
        .map_err(|e| refused(Error::Sequence(e)))?;
    let edit = repoint_charged(
        g,
        mention,
        to,
        &mut |reads, held| charge(costs, reads, held),
        writer,
    )
    .map_err(Mention)?;
    let GraphEdit::Repoint { from, .. } = edit else {
        return Err(refused(crate::slots::SlotWriteError::Incomplete));
    };
    resume_edit(
        g,
        (mention, from),
        requests,
        max,
        limits,
        costs,
        cancel,
        writer,
    )
    .map_err(refused)?;
    Ok(edit)
}

/// Scratch for a single mention edit. Only request fields and the
/// original immutable holder of its written version may cross the
/// identity write. Never carry currency, eligibility or resolution.
#[derive(Default)]
pub(super) struct Wake {
    pub(super) ids: Vec<NodeId>,
    pub(super) decoded: Vec<Decoded>,
    pub(super) held: u64,
    // Test a real additional effect in the first binding plan. Ordinary
    // slot writes cannot by themselves replace a mention's identity.
    #[cfg(test)]
    pub(super) first_effects: Vec<GraphWrite>,
}
pub(super) enum Decoded {
    Live(BindingRequest, NodeId),
    Invalidated(NodeId),
}
impl Decoded {
    pub(super) fn id(&self) -> NodeId {
        match self {
            Self::Live(r, _) => r.node,
            Self::Invalidated(n) => *n,
        }
    }
}
impl Wake {
    pub(super) fn held(&self) -> u64 {
        self.ids.len() as u64 + self.held
    }
    pub(super) fn remember(&mut self, request: BindingRequest, holder: NodeId) {
        self.held += request.fields() + 5;
        self.decoded.push(Decoded::Live(request, holder));
    }
}
impl BindingRequest {
    pub(super) fn fields(&self) -> u64 {
        (3 + self.checks.len()
            + self.effects.len()
            + self.withdrawals.len()
            + self.self_bindings.len()) as u64
    }
}
#[cfg(test)]
impl From<Vec<NodeId>> for Wake {
    fn from(ids: Vec<NodeId>) -> Self {
        Self {
            ids,
            ..Self::default()
        }
    }
}

// Request fields are append-only edges in this transaction. Invalidate
// every touched source, including a peer taking over a departed head.
// Never use the absence of a new value as evidence that a check was inert.
// Drop the full record on first invalidation. Keep the id and tag so
// a later peer still pays for the lookup and reads the graph afresh.
pub(super) fn invalidate_sources(decoded: &mut [Decoded], writes: &[GraphWrite]) -> u64 {
    let mut released = 0;
    for write in writes {
        if let GraphWrite::Edge {
            from: Place::Node(n),
            ..
        } = write
        {
            if let Ok(i) = decoded.binary_search_by_key(n, Decoded::id) {
                if let Decoded::Live(r, _) = &decoded[i] {
                    released += r.fields() + 5 - 2;
                    decoded[i] = Decoded::Invalidated(*n);
                }
            }
        }
    }
    released
}

pub(super) fn effect_error(e: crate::cycle::WriteRefusal) -> Error {
    if matches!(
        e,
        crate::cycle::WriteRefusal::Traversal(crate::cycle::selection::EligibilityError::Budget)
    ) {
        Error::Sequence(StateError::Budget("binding effect"))
    } else {
        Error::Write(e)
    }
}
pub(super) fn preserves_chain(writes: &[GraphWrite], chain: &[NodeId], mention: NodeId) -> bool {
    use crate::effects::state::names::VERSION_OF;
    writes.iter().all(|w| match w {
        GraphWrite::Node { .. }
        | GraphWrite::Attr {
            at: Place::New(_), ..
        } => true,
        GraphWrite::Edge {
            from: Place::New(_),
            relation,
            to,
            ..
        } => {
            relation != VERSION_OF
                || matches!(to, Place::New(_))
                || matches!(to,Place::Node(n) if *n != mention && !chain.contains(n))
        }
        GraphWrite::Edge {
            from: Place::Node(_),
            relation,
            ..
        } if matches!(relation.as_str(), DONE | CHECK | WITHDRAWN | ITSELF) => true,
        GraphWrite::RetireSlot(r) => matches!(r.parts().0, Place::New(_)),
        GraphWrite::Edge {
            from: Place::Node(n),
            relation,
            ..
        }
        | GraphWrite::RemoveEdges {
            from: Place::Node(n),
            relation,
        } => *n != mention && !chain.contains(n) && relation.starts_with(super::super::SLOT_PREFIX),
        _ => false,
    })
}
