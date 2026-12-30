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
    g: &mut crate::state::TypedWrite<'_>,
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
            + self.self_bindings.len()
            + usize::from(self.alternative.is_some())) as u64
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
    use crate::slots::versions::names::VERSION_OF;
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

/// The document edge allowance bounds one edit's fan-out. The ordinary
/// version, node and edge limits apply to the resulting writes as well.
pub(super) fn affected(
    g: &Graph,
    mention: NodeId,
    destination: Option<NodeId>,
    limits: crate::compose::StepLimits,
    costs: &mut crate::compose::StepCosts,
    cancel: &dyn Fn() -> bool,
    admitted: &mut u64,
) -> Result<Wake, Error> {
    let mut wake = Wake::default();
    let limit = g.scope_budgets().map_err(Error::Sequence)?.max_edges;
    let roles = [HOLDER, TARGET].map(|name| g.types.get(name));
    if roles == [None, None] {
        return Ok(wake);
    }
    let budget = || Error::Sequence(StateError::Budget("binding readiness"));
    let mut charged = *costs;
    // On refusal the step costs stay untouched. Report the successful
    // reservations up to the refusal separately to the caller.
    let before = costs.nodes_read_bound;
    let mut reserve = |costs: &mut crate::compose::StepCosts, nodes_read, held| {
        if !costs.reserve_within(limits, crate::cycle::Physical { nodes_read, held }) {
            return Err(budget());
        }
        *admitted = costs.nodes_read_bound - before;
        Ok(())
    };
    let mut requests = Vec::new();
    // A single scan for both roles. Charge even a miss. Only the
    // matching incidence list enters scratch or the logical fan-out.
    let mut links = g.arrivals(mention).visits(roles);
    for _ in 0..links.len() {
        if cancel() {
            return Err(Error::Cancelled);
        }
        reserve(&mut charged, 1, requests.len() as u64)?;
        let source = links.next().expect("exact incoming length");
        let keep = source.is_some();
        let held = requests.len() + usize::from(keep);
        if held > limit {
            return Err(Error::Sequence(StateError::Budget("binding wake")));
        }
        reserve(&mut charged, 0, held as u64)?;
        if let Some(source) = source {
            requests.push(source);
        }
    }
    let count = requests.len() as u64;
    requests.sort_unstable();
    requests.dedup();
    // All queries here borrow one immutable graph. Share the status of
    // a version, never its requests. Discard the memo before the edit.
    let mut checked =
        std::collections::BTreeMap::<NodeId, (NodeId, Option<versions::NotCurrentCause>)>::new();
    let mut fields = 0;
    let mut live = 0;
    for i in 0..requests.len() {
        let n = requests[i];

        let (b, previous) = inspect(
            g,
            n,
            |v| checked.get(&v).map(|x| x.0),
            |_, _| {},
            |keep| {
                if !keep && cancel() {
                    return Err(Error::Cancelled);
                }
                fields += u64::from(keep);
                reserve(
                    &mut charged,
                    u64::from(!keep),
                    count + fields + 3 * checked.len() as u64,
                )
            },
        )?
        .ok_or(Error::Incomplete)?;
        if let Some(v) = b.effect {
            let saved = checked.len() as u64;
            let obsolete = if let Some(&(_, status)) = checked.get(&v) {
                status
            } else {
                let status = inactive(g, &b, |scratch| {
                    if cancel() {
                        return Err(Error::Cancelled);
                    }
                    reserve(&mut charged, 1, count + fields + 3 * saved + scratch)
                })?;
                reserve(&mut charged, 0, count + fields + 3 * (saved + 1))?;
                checked.insert(v, (previous.ok_or(Error::Incomplete)?, status));
                status
            };
            // A newer version ends the assertion at this holder. A
            // correction of the original holder can still establish
            // the same observation elsewhere, at its original tick.
            // A retired version cannot: settlement refuses that edit.
            let redirect = matches!(
                obsolete,
                Some(versions::NotCurrentCause::Superseded | versions::NotCurrentCause::Retired)
            ) && b.holder == mention
                && destination.is_some()
                && destination != previous;
            // Only written events have a version walk to share. The
            // event fields were charged while decoding. Add the event
            // ID, class, tick, previous holder and reuse flag.
            let waits = b.alternative.is_some() || b.is_withdrawn();
            if destination.is_some() {
                fields += 5;
                reserve(&mut charged, 0, count + fields + 3 * checked.len() as u64)?;
                wake.remember(b, previous.ok_or(Error::Incomplete)?);
            }
            // One that yielded or was withdrawn can bind again.
            if obsolete.is_some() && !redirect && !waits {
                continue;
            }
        }
        requests[live] = n;
        live += 1;
    }
    requests.truncate(live);
    // Release space for ended requests. The reservation above already
    // allows the original vector plus one id per request field.
    *costs = charged;
    wake.ids = requests.into_boxed_slice().into_vec();
    Ok(wake)
}
