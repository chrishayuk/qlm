//! Identity-bound updates in an existing graph. The active edge remains the
//! ordinary slot edge. Each superseded occurrence moves to a history relation
//! that is never traversed by a current read (including an inverse read).
//! Explicit bindings and opted-in composed spans share this history. Neither a legacy overwrite nor
//! an absence of evidence licenses a claim about a prior version.
use super::{relation, SlotView};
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

fn history(class: u32) -> String {
    format!("slot/history/{class}")
}
fn count(class: u32) -> String {
    format!("slot/versions/{class}")
}
const MAX_CLOCK: u64 = (1 << 53) - 1;

impl SlotView<'_> {
    fn endpoint(&self, n: NodeId) -> Result<(), String> {
        if self.g.kind(n) != Some(NodeKind::Entity) || self.word(n).is_none() {
            return Err("expected a labelled Entity".into());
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
    ) -> Result<Option<Binding>, String> {
        self.versions(source, class, at).map(|(b, _)| b)
    }

    fn versions(
        &self,
        source: NodeId,
        class: u32,
        at: u64,
    ) -> Result<(Option<Binding>, usize), String> {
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
                return Err("noncanonical relation shadows slot version".into());
            }
        }
        let active = edges(canonical);
        let old = edges(history(class));
        if !self.bound(source, class) && active.is_empty() && old.is_empty() {
            return Ok((None, 0));
        }
        let n = old.len() + 1;
        let expected = Value::Int(n.into());
        if active.len() != 1
            || self
                .g
                .types
                .get(&count(class))
                .and_then(|t| self.g.attr(source, t))
                != Some(&expected)
        {
            return Err("slot has no complete version history".into());
        }
        let mut result = None;
        let mut prev = 0;
        for Edge { dst, weight, .. } in old.into_iter().chain(active) {
            self.endpoint(dst)?;
            if dst == source {
                return Err("self binding is not a slot value".into());
            }
            let revision = weight as u64;
            if revision <= prev || revision > MAX_CLOCK || revision as f64 != weight {
                return Err("malformed slot clock".into());
            }
            if revision <= at {
                result = Some(Binding {
                    source,
                    class,
                    target: dst,
                    revision,
                });
            }
            prev = revision;
        }
        Ok((result, n))
    }
}

/// Apply a resolved binding immediately. Revisions must increase per
/// (source,class). The caller declares the maximum retained occurrences.
/// Refuse over budget before changing the active edge. Use one graph
/// snapshot throughout. Revisions are also recency clocks, so use a
/// common time scale across classes. Apply prepared transitions only to
/// the snapshot they read. Raw graph mutations bypass these guarantees.
/// Node ids are not portable between reconstructions.
pub fn commit_binding(g: &mut Graph, next: Binding, max_versions: usize) -> Result<(), String> {
    let Binding {
        source,
        class,
        target,
        revision,
    } = next;
    let view = SlotView::of(g);
    view.endpoint(target)?;
    if source == target {
        return Err("self binding is not a slot value".into());
    }
    let writes = view.plan_binding(
        Place::Node(source),
        Some(source),
        class,
        Place::Node(target),
        revision,
        max_versions,
    )?;
    apply_writes(g, None, &writes).map_err(|e| e.to_string())?;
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
        max_versions: usize,
    ) -> Result<Vec<GraphWrite>, String> {
        let (prior, n) = match existing {
            Some(source) => self.versions(source, class, u64::MAX)?,
            None => (None, 0),
        };
        if n >= max_versions {
            return Err("slot version budget exceeded".into());
        }
        if revision == 0 || revision > MAX_CLOCK || prior.is_some_and(|b| revision <= b.revision) {
            return Err("expected an increasing exact slot revision".into());
        }
        let mut writes = Vec::new();
        if let Some(b) = prior {
            writes.push(GraphWrite::Edge {
                from: from.clone(),
                relation: history(class),
                to: Place::Node(b.target),
                weight: b.revision as f64,
                replace: false,
            });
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
            value: Value::Int((n + 1).into()),
        });
        Ok(writes)
    }
}
