//! Identity-bound updates in an existing graph. The active edge remains the
//! ordinary slot edge. Each superseded occurrence moves to a history relation
//! that is never traversed by a current read (including an inverse read).
//! Explicit bindings and opted-in composed spans share this history. Neither a legacy overwrite nor
//! an absence of evidence licenses a claim about a prior version.
use super::{
    relation, retention::retired, Pins, RetirementReason, SlotView, SlotWriteError, Visibility,
};
use crate::cycle::{apply_writes, GraphWrite, Place};
use qlm_alu::Value;
use qlm_wgraph::{basics::NodeId, Edge, Graph, NodeKind};

/// An occurrence is scoped to this graph and identified by source, class
/// and revision. A new revision can legitimately repeat the same target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Binding {
    pub source: NodeId,
    pub class: u32,
    pub target: NodeId,
    pub revision: u64,
}

pub(super) fn history(class: u32) -> String {
    format!("slot/history/{class}")
}
fn count(class: u32) -> String {
    format!("slot/versions/{class}")
}
const MAX_CLOCK: u64 = (1 << 53) - 1;

impl SlotView<'_> {
    fn endpoint(&self, n: NodeId) -> Result<(), SlotWriteError> {
        if self.g.kind(n) != Some(NodeKind::Entity) || self.word(n).is_none() {
            return Err(SlotWriteError::NotEntity(n));
        }
        Ok(())
    }
    pub(crate) fn bound(&self, n: NodeId, class: u32) -> bool {
        self.g
            .types
            .get(&count(class))
            .is_some_and(|t| self.g.attr(n, t).is_some())
    }

    /// Latest version no later than an inclusive revision. Reject damaged
    /// histories and legacy facts whose prior occurrences are unavailable.
    pub fn binding_at(
        &self,
        source: NodeId,
        class: u32,
        at: u64,
    ) -> Result<Option<Binding>, SlotWriteError> {
        match self.visibility_at(source, class, at)? {
            Visibility::Absent => Ok(None),
            Visibility::Live(b) => Ok(Some(b)),
            Visibility::Retired { revision, .. } => Err(SlotWriteError::Retired { revision }),
        }
    }

    /// The latest event no later than the snapshot, including a retirement
    /// marker. Never fall back across a retired interval.
    pub fn visibility_at(
        &self,
        source: NodeId,
        class: u32,
        at: u64,
    ) -> Result<Visibility, SlotWriteError> {
        self.versions(source, class, at).map(|(b, _)| b)
    }

    fn versions(
        &self,
        source: NodeId,
        class: u32,
        at: u64,
    ) -> Result<(Visibility, usize), SlotWriteError> {
        self.endpoint(source)?;
        let edges = |name: String| {
            self.g
                .types
                .get(&name)
                .map(|r| self.g.edges(source, r))
                .unwrap_or_default()
        };
        let canonical = relation(class);
        // Walk accepts any parseable numeric suffix. Never let an alias
        // override the active edge while a snapshot sees a different fact.
        for e in self.g.out_edges(source) {
            let name = self.g.types.name(e.rel);
            if name != canonical
                && name
                    .strip_prefix(super::SLOT_PREFIX)
                    .and_then(|s| s.parse::<u32>().ok())
                    == Some(class)
            {
                return Err(SlotWriteError::Shadowed);
            }
        }
        let active = edges(canonical);
        let old = edges(history(class));
        let gone = self.tombstones(source, class)?;
        if gone.is_empty() && !self.bound(source, class) && active.is_empty() && old.is_empty() {
            return Ok((Visibility::Absent, 0));
        }
        let n = old.len() + 1;
        let expected = Value::Int((n + gone.len()).into());
        if active.len() != 1
            || self
                .g
                .types
                .get(&count(class))
                .and_then(|t| self.g.attr(source, t))
                != Some(&expected)
        {
            return Err(SlotWriteError::Incomplete);
        }
        let mut result = None;
        let mut prev = 0;
        let mut retained = std::collections::BTreeSet::new();
        for Edge { dst, weight, .. } in old.into_iter().chain(active) {
            self.endpoint(dst)?;
            if dst == source {
                return Err(SlotWriteError::SelfBinding);
            }
            let revision = weight as u64;
            if revision <= prev || revision > MAX_CLOCK || revision as f64 != weight {
                return Err(SlotWriteError::Clock);
            }
            if revision <= at {
                result = Some(Binding {
                    source,
                    class,
                    target: dst,
                    revision,
                });
            }
            retained.insert(revision);
            prev = revision;
        }
        let mut latest = result.map_or(0, |b| b.revision);
        let mut visible = result.map_or(Visibility::Absent, Visibility::Live);
        let mut removed = std::collections::BTreeSet::new();
        for marker in gone {
            let r = marker.weight as u64;
            if r == 0
                || r >= prev
                || r as f64 != marker.weight
                || !removed.insert(r)
                || retained.contains(&r)
            {
                return Err(SlotWriteError::Tombstone);
            }
            if r <= at && r > latest {
                latest = r;
                visible = Visibility::Retired {
                    source,
                    class,
                    revision: r,
                    at_token: marker.dst,
                    reason: RetirementReason::VersionBudget,
                };
            }
        }
        Ok((visible, n))
    }
}

/// Apply a resolved binding immediately. Revisions must increase per
/// (source,class). The caller declares the maximum retained occurrences.
/// Refuse over budget before changing the active edge. Use one graph
/// snapshot throughout. Revisions are also recency clocks, so use a
/// common time scale across classes. Apply prepared transitions only to
/// the snapshot they read. Raw graph mutations bypass these guarantees.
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
    view.endpoint(target)?;
    if source == target {
        return Err(SlotWriteError::SelfBinding);
    }
    let writes = view.plan_binding(
        Place::Node(source),
        Some(source),
        class,
        Place::Node(target),
        revision,
        (max_versions, None),
    )?;
    apply_writes(g, None, &writes).map_err(|e| SlotWriteError::Transition(e.to_string()))?;
    Ok(())
}

impl SlotView<'_> {
    // Endpoints were validated by the caller. A newly ensured Entity
    // has no history until this atomic write list is applied.
    pub(super) fn plan_binding(
        &self,
        from: Place,
        existing: Option<NodeId>,
        class: u32,
        to: Place,
        revision: u64,
        policy: (usize, Option<&Pins>),
    ) -> Result<Vec<GraphWrite>, SlotWriteError> {
        let (max_versions, pending) = policy;
        let (prior, n) = match existing {
            Some(source) => self.versions(source, class, u64::MAX)?,
            None => (Visibility::Absent, 0),
        };
        let prior = match prior {
            Visibility::Live(b) => Some(b),
            Visibility::Absent => None,
            Visibility::Retired { .. } => return Err(SlotWriteError::Incomplete),
        };
        if n > max_versions || (n == max_versions && (pending.is_none() || n == 0)) {
            return Err(SlotWriteError::Bound {
                limit: max_versions,
            });
        }
        if revision == 0 || revision > MAX_CLOCK || prior.is_some_and(|b| revision <= b.revision) {
            return Err(SlotWriteError::Revision);
        }
        let mut writes = Vec::new();
        let mut count_after = n + 1;
        if let Some(b) = prior {
            count_after += self.tombstones(b.source, class)?.len();
            if n == max_versions {
                let victim = self.victim(b, max_versions, pending.expect("span retention"))?;
                let name = history(class);
                let old = self
                    .g
                    .types
                    .get(&name)
                    .map(|t| self.g.edges(b.source, t))
                    .unwrap_or_default();
                writes.push(GraphWrite::RemoveEdges {
                    from: from.clone(),
                    relation: name.clone(),
                });
                for e in old.into_iter().filter(|e| e.weight != victim as f64) {
                    writes.push(GraphWrite::Edge {
                        from: from.clone(),
                        relation: name.clone(),
                        to: Place::Node(e.dst),
                        weight: e.weight,
                        replace: false,
                    });
                }
                writes.push(GraphWrite::Edge {
                    from: from.clone(),
                    relation: retired(class),
                    to: Place::Token,
                    weight: victim as f64,
                    replace: false,
                });
                if victim != b.revision {
                    writes.push(GraphWrite::Edge {
                        from: from.clone(),
                        relation: name,
                        to: Place::Node(b.target),
                        weight: b.revision as f64,
                        replace: false,
                    });
                }
            } else {
                writes.push(GraphWrite::Edge {
                    from: from.clone(),
                    relation: history(class),
                    to: Place::Node(b.target),
                    weight: b.revision as f64,
                    replace: false,
                });
            }
        }
        writes.push(GraphWrite::Edge {
            from: from.clone(),
            relation: relation(class),
            to,
            weight: revision as f64,
            replace: true,
        });
        writes.push(GraphWrite::Attr {
            at: from,
            name: count(class),
            value: Value::Int(count_after.into()),
        });
        Ok(writes)
    }
}
