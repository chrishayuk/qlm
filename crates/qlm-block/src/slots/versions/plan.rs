//! The writes that give a slot a new version: a binding, a clearing, and the retirement that makes room.

use super::*;

/// Apply a resolved binding immediately. Revisions must increase per
/// (source,class). The caller declares the maximum retained occurrences.
/// Refuse over budget before changing anything. Use one graph
/// snapshot throughout. Revisions are also recency clocks, so use a
/// common time scale across classes. Raw graph mutations bypass these guarantees.
/// Node ids are not portable between reconstructions.
pub fn commit_binding(
    g: &mut Graph,
    next: Binding,
    max_versions: usize,
) -> Result<(), SlotWriteError> {
    let Binding {
        source,
        class,
        target,
        revision,
    } = next;
    let view = SlotView::of(g);
    view.endpoint(source)?;
    view.endpoint(target)?;
    let writes = view.plan_binding(
        Place::Node(source),
        Some(source),
        class,
        Place::Node(target),
        Retain::Hard(max_versions),
        BindingWrite {
            revision,
            new: 0,
            observed_at: None,
            provenance: Provenance {
                mode: Mode::Supplied,
                by: None,
                op: BINDING.into(),
            },
        },
    )?;
    apply_writes(g, None, &writes)?;
    Ok(())
}

/// The provenance op of a version node an explicit binding wrote.
pub const BINDING: &str = "slot.binding";

/// Where a planned binding is written: the index its version node takes in the list (the list's
/// [`nodes_added`] so far), the observation that retires a version (None outside a push) and the version
/// node's provenance.
pub(crate) struct BindingWrite {
    /// The version's exact revision (its clock).
    pub(crate) revision: u64,
    pub(crate) new: usize,
    pub(crate) observed_at: Option<Place>,
    pub(crate) provenance: Provenance,
}

/// Only a slot plan can authorise a version that holds no value.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotRetirement {
    version: Place,
    reason: RetirementReason,
}

impl SlotRetirement {
    pub(crate) fn parts(&self) -> (&Place, RetirementReason) {
        (&self.version, self.reason)
    }
    /// The same retirement of the version at `version` (a list joined into another).
    pub(crate) fn at(&self, version: Place) -> Self {
        SlotRetirement {
            version,
            reason: self.reason,
        }
    }
}

impl SlotView<'_> {
    /// The writes that empty `source`'s slot `class` at `at.revision`, for an intervention: a new version that holds
    /// no value supersedes the one held, which keeps its value as history. Refused for a slot that holds nothing
    /// ([`SlotWriteError::Incomplete`]) and a revision before the newest version's.
    pub(crate) fn plan_clear(
        &self,
        source: NodeId,
        class: u32,
        at: BindingWrite,
    ) -> Result<Vec<GraphWrite>, SlotWriteError> {
        let head = (self.chain(source, class)?.into_iter().next())
            .filter(|v| v.target.is_some())
            .ok_or(SlotWriteError::Incomplete)?;
        if at.revision < head.revision {
            return Err(SlotWriteError::Revision);
        }
        self.new_head(Place::Node(source), class, Some(head.node), None, at)
    }

    /// The writes of a new version of `from`'s slot `class` holding `to` at `at.revision`: room made under
    /// `retain` (refused before anything is written), the version node, its holder, value, predecessor and
    /// attributes, and the slot edge moved to it. `existing`: `from`'s node when it is on the graph already.
    /// Every binding is planned here, so this is where one of an Entity to itself is refused.
    pub(crate) fn plan_binding(
        &self,
        from: Place,
        existing: Option<NodeId>,
        class: u32,
        to: Place,
        retain: Retain<'_>,
        at: BindingWrite,
    ) -> Result<Vec<GraphWrite>, SlotWriteError> {
        if from == to {
            return Err(SlotWriteError::SelfBinding);
        }
        let revision = at.revision;
        let chain = match existing {
            Some(source) => self.chain(source, class)?,
            None => vec![],
        };
        let live = chain.iter().filter(|v| v.target.is_some()).count();
        let current = chain.first().map(|v| v.node);
        let newest = chain.first().map(|v| v.revision);
        let (max, span, restate, again) = match retain {
            Retain::Hard(max) => (max, None, false, false),
            Retain::Span {
                max,
                pins,
                restate,
                again,
                charge,
            } => (
                max,
                Some((pins, charge)),
                current.is_some_and(|v| restate.contains(&v)),
                again,
            ),
        };
        let follows = |r: u64| if restate { revision >= r } else { revision > r };
        if revision == 0 || newest.is_some_and(|r| !follows(r)) {
            return Err(SlotWriteError::Revision);
        }
        if live > max || (live == max && (span.is_none() || max == 0)) {
            return Err(SlotWriteError::Bound { limit: max });
        }
        let mut writes = Vec::new();
        if live == max {
            let (Some(source), Some((pins, charge))) = (existing, span) else {
                return Err(SlotWriteError::Bound { limit: max });
            };
            let again = again && restate && newest == Some(revision);
            let again = again.then(|| match &to {
                Place::Node(t) if chain[0].target == Some(*t) => Again::Unchanged,
                _ => Again::Corrected,
            });
            let victim = self.victim((source, class), &chain, max, pins, again, charge)?;
            writes.push(GraphWrite::RetireSlot(SlotRetirement {
                version: Place::Node(victim),
                reason: RetirementReason::VersionBudget,
            }));
            if let Some(t) = &at.observed_at {
                writes.push(GraphWrite::Edge {
                    from: Place::Node(victim),
                    relation: RETIRED_AT.into(),
                    to: t.clone(),
                    weight: 1.0,
                });
            }
        }
        writes.extend(self.new_head(from, class, current, Some(to), at)?);
        Ok(writes)
    }

    /// The writes of a new version of `from`'s slot `class` that supersedes `current` and takes its place as the
    /// slot's head: it holds `value`, or none (the slot is emptied by an intervention).
    fn new_head(
        &self,
        from: Place,
        class: u32,
        current: Option<NodeId>,
        value: Option<Place>,
        at: BindingWrite,
    ) -> Result<Vec<GraphWrite>, SlotWriteError> {
        let mut writes = Vec::new();
        let key = slot_key(self.g, class).ok_or(SlotWriteError::Undeclared { class })?;
        let version = Place::New(at.new);
        writes.push(GraphWrite::Node {
            kind: VERSION_KIND,
            provenance: at.provenance,
        });
        writes.push(relation_attr(version.clone(), key));
        writes.push(GraphWrite::Attr {
            at: version.clone(),
            name: REVISION.into(),
            value: Value::Int(at.revision.into()),
        });
        let edge = |from: Place, relation: &str, to: Place| GraphWrite::Edge {
            from,
            relation: relation.into(),
            to,
            weight: 1.0,
        };
        writes.push(edge(version.clone(), STATE_OF, from.clone()));
        writes.push(match value {
            Some(to) => edge(version.clone(), VALUE_OF, to),
            None => GraphWrite::RetireSlot(SlotRetirement {
                version: version.clone(),
                reason: RetirementReason::Intervention,
            }),
        });
        if let Some(c) = current {
            writes.push(supersede(Place::Node(c), version.clone()));
        }
        // the head moves to the new version; the old one stays on the chain (not an overwrite)
        writes.push(GraphWrite::RemoveEdges {
            from: from.clone(),
            relation: slot_relation_name(class),
        });
        writes.push(edge(from, &slot_relation_name(class), version));
        Ok(writes)
    }
}
