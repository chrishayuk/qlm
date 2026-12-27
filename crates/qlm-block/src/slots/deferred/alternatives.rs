//! Two values said of one holder mention in one observation (LI-15). The later one is what the sentence says, except
//! where it means the holder itself, which binds nothing: there the earlier one stands. Both requests stay on the
//! graph, linked to each other, so an edit of any of their mentions can decide again.
use super::super::referents::Referred;
use super::*;

/// The value that does not bind after an edit, of the two that were said.
pub(super) struct Alternative {
    pub(super) request: BindingRequest,
    /// The Entity it would have bound to itself, if that is why it yields.
    itself: Option<Place>,
    /// Whether it made the latest binding of the two, which the other now replaces.
    pub(super) had_binding: bool,
}

impl Alternative {
    /// Whether an edit of `mention` leaves the binding of `b`, the one that binds, exactly as it is.
    pub(super) fn leaves_unchanged(&self, b: &BindingRequest, mention: NodeId) -> bool {
        !self.had_binding && ![b.holder, b.target].contains(&mention)
    }

    /// The record on it: checked at `rev`, and refused if it is of the holder itself.
    pub(super) fn record(&self, rev: NodeId) -> impl Iterator<Item = GraphWrite> {
        let at = Place::Node(self.request.node);
        let refused = (self.itself.clone()).map(|e| refused_self(at.clone(), e));
        std::iter::once(edge(at, CHECK, Place::Node(rev))).chain(refused)
    }
}

impl peers::Scan<'_, '_> {
    /// Decide between `b` (its latest binding at `at`) and its alternative, by the order in which they were said and
    /// by what their mentions mean now. Returns the one that binds, the holder of the latest binding of either, and
    /// the one that yields. A request without an alternative is returned as it is.
    pub(super) fn choose(
        &mut self,
        b: BindingRequest,
        at: Option<NodeId>,
    ) -> Result<(BindingRequest, Option<NodeId>, Option<Alternative>), Error> {
        let Some(other) = b.alternative else {
            return Ok((b, at, None));
        };
        let (o, o_at) = self.event(other, None, &mut None)?;
        let paired = (o.holder, o.class, o.tick, o.end) == (b.holder, b.class, b.tick, b.end);
        if o.alternative != Some(b.node) || !paired || o.target == b.target {
            return Err(Error::Incomplete);
        }
        // Tokens are in the order of the text, so the later value has the later mention.
        let (first, later) = if b.target < o.target {
            ((b, at), (o, o_at))
        } else {
            ((o, o_at), (b, at))
        };
        let holder = self.current(later.0.holder)?;
        let itself = match holder == self.current(later.0.target)? {
            true => match holder {
                Referred::One(e) => Some(e),
                Referred::Several => None,
            },
            false => None,
        };
        let ((binds, binds_at), (yields, yields_at)) = if itself.is_some() {
            (first, later)
        } else {
            (later, first)
        };
        // Versions are written in order, so the newer effect is the binding that was made last.
        let had_binding = yields.effect > binds.effect;
        let bound_at = if had_binding { yields_at } else { binds_at };
        let yields = Alternative {
            request: yields,
            itself,
            had_binding,
        };
        Ok((binds, bound_at, Some(yields)))
    }
}
