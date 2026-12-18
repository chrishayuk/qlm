//! Identity-bound updates in an existing graph. The active edge remains the
//! ordinary slot edge. Each superseded occurrence moves to a history relation
//! that is never traversed by a current read (including an inverse read).
//! Explicit bindings and opted-in composed spans share this history. Neither a legacy overwrite nor
//! an absence of evidence licenses a claim about a prior version.
use super::{relation, SlotView};
use crate::cycle::{apply_writes, GraphWrite, Place, WriteRefusal};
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
/// How many of the oldest occurrences were retired at the retention bound (the reason: `max_versions`).
fn retired_attr(class: u32) -> String {
    format!("slot/retired/{class}")
}
/// Why a version read or an identity-bound write was refused (a write refused writes nothing).
#[derive(Clone, Debug, PartialEq)]
pub enum VersionError {
    /// An endpoint that is not a labelled Entity node.
    NotEntity(NodeId),
    /// A relation that parses as the same slot class but is not its canonical name.
    Shadowed,
    /// A retirement count that is not a positive integer.
    Retirement,
    /// The active edge, the history and the version count disagree.
    Incomplete,
    /// An entity bound to itself.
    SelfBinding,
    /// A revision that is not an exact, increasing clock within range.
    Clock,
    /// A retention bound of zero.
    NoRetention,
    /// A new revision that does not follow the latest one.
    Revision,
    /// An as-of read before the oldest retained occurrence: a version existed there but was retired at the bound.
    Retired,
    /// The shared write routine refused the binding's list.
    Write(WriteRefusal),
}

impl std::fmt::Display for VersionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VersionError::NotEntity(n) => write!(f, "node {n} is not a labelled Entity"),
            VersionError::Shadowed => f.write_str("noncanonical relation shadows slot version"),
            VersionError::Retirement => f.write_str("malformed slot retirement count"),
            VersionError::Incomplete => f.write_str("slot has no complete version history"),
            VersionError::SelfBinding => f.write_str("self binding is not a slot value"),
            VersionError::Clock => f.write_str("malformed slot clock"),
            VersionError::NoRetention => f.write_str("expected positive max_versions"),
            VersionError::Revision => f.write_str("expected an increasing exact slot revision"),
            VersionError::Retired => f.write_str("slot version retired at the retention bound"),
            VersionError::Write(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for VersionError {}

impl From<VersionError> for String {
    fn from(e: VersionError) -> String {
        e.to_string()
    }
}
const MAX_CLOCK: u64 = (1 << 53) - 1;

impl SlotView<'_> {
    fn endpoint(&self, n: NodeId) -> Result<(), VersionError> {
        if self.g.kind(n) != Some(NodeKind::Entity) || self.word(n).is_none() {
            return Err(VersionError::NotEntity(n));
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
    ) -> Result<Option<Binding>, VersionError> {
        let Some(h) = self.history(source, class)? else {
            return Ok(None);
        };
        let found = h.retained.iter().rev().find(|b| b.revision <= at).copied();
        if found.is_none() && h.retired > 0 {
            return Err(VersionError::Retired);
        }
        Ok(found)
    }

    /// The occurrences still held for `(source, class)`, oldest first (the last is the active edge), and how many
    /// older ones were retired. None: the slot has never been bound with identity.
    fn history(&self, source: NodeId, class: u32) -> Result<Option<History>, VersionError> {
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
                return Err(VersionError::Shadowed);
            }
        }
        let active = edges(canonical);
        let old = edges(history(class));
        if !self.bound(source, class) && active.is_empty() && old.is_empty() {
            return Ok(None);
        }
        let attr = |name: String| {
            (self.g.types.get(&name))
                .and_then(|t| self.g.attr(source, t))
                .cloned()
        };
        let retired = match attr(retired_attr(class)) {
            None => 0,
            Some(Value::Int(k)) => num_traits::ToPrimitive::to_usize(&k)
                .filter(|&k| k > 0)
                .ok_or(VersionError::Retirement)?,
            Some(_) => return Err(VersionError::Retirement),
        };
        let total = old.len() + 1 + retired;
        if active.len() != 1 || attr(count(class)) != Some(Value::int(total)) {
            return Err(VersionError::Incomplete);
        }
        let mut retained = Vec::with_capacity(old.len() + 1);
        let mut prev = 0;
        for Edge { dst, weight, .. } in old.into_iter().chain(active) {
            self.endpoint(dst)?;
            if dst == source {
                return Err(VersionError::SelfBinding);
            }
            let revision = weight as u64;
            if revision <= prev || revision > MAX_CLOCK || revision as f64 != weight {
                return Err(VersionError::Clock);
            }
            retained.push(Binding {
                source,
                class,
                target: dst,
                revision,
            });
            prev = revision;
        }
        Ok(Some(History { retained, retired }))
    }
}

/// A slot's retained occurrences, oldest first (the last is active), and the number retired before them.
struct History {
    retained: Vec<Binding>,
    retired: usize,
}

/// Apply a resolved binding immediately. Revisions must increase per
/// (source,class). The caller declares the maximum retained occurrences.
/// At the bound the oldest retained occurrences are retired (counted, with `max_versions` as the reason). Use one graph
/// snapshot throughout. Revisions are also recency clocks, so use a
/// common time scale across classes. Apply prepared transitions only to
/// the snapshot they read. Raw graph mutations bypass these guarantees.
/// Node ids are not portable between reconstructions.
pub fn commit_binding(
    g: &mut Graph,
    next: Binding,
    max_versions: usize,
) -> Result<(), VersionError> {
    let Binding {
        source,
        class,
        target,
        revision,
    } = next;
    let view = SlotView::of(g);
    view.endpoint(target)?;
    if source == target {
        return Err(VersionError::SelfBinding);
    }
    let writes = view.plan_binding(
        Place::Node(source),
        Some(source),
        class,
        Place::Node(target),
        revision,
        max_versions,
    )?;
    apply_writes(g, None, &writes).map_err(VersionError::Write)?;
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
    ) -> Result<Vec<GraphWrite>, VersionError> {
        let h = match existing {
            Some(source) => self.history(source, class)?,
            None => None,
        };
        let (retained, retired) = h.map_or((vec![], 0), |h| (h.retained, h.retired));
        if max_versions == 0 {
            return Err(VersionError::NoRetention);
        }
        if revision == 0
            || revision > MAX_CLOCK
            || retained.last().is_some_and(|b| revision <= b.revision)
        {
            return Err(VersionError::Revision);
        }
        // Retention: after this write the slot holds at most `max_versions` occurrences (the new active edge and
        // the newest `max_versions - 1` superseded ones). Older ones are retired, and counted, never refused:
        // ordinary text always settles.
        let keep = max_versions - 1;
        let drop = retained.len().saturating_sub(keep);
        let mut writes = Vec::new();
        if drop > 0 {
            writes.push(GraphWrite::RemoveEdges {
                from: from.clone(),
                relation: history(class),
            });
        }
        // without a retirement only the superseded active edge is added to the history
        let skip = if drop > 0 {
            drop
        } else {
            retained.len().saturating_sub(1)
        };
        for b in &retained[skip..] {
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
            at: from.clone(),
            name: count(class),
            value: Value::int(retained.len() + retired + 1),
        });
        if drop > 0 {
            writes.push(GraphWrite::Attr {
                at: from,
                name: retired_attr(class),
                value: Value::int(retired + drop),
            });
        }
        Ok(writes)
    }
}
