//! Retention of committed directed occurrences. A dependency names the
//! source, class and exact revision. It never matches on destination word.
use super::{Binding, SlotView};
use crate::cycle::{GraphWrite, Place};
use qlm_wgraph::{basics::NodeId, Edge, NodeKind, StateError};
use std::collections::BTreeSet;

/// Why a slot version was refused: a read of a damaged or retired history, or an identity-bound write (a refused
/// write writes nothing).
#[derive(Debug, Clone, PartialEq)]
pub enum SlotWriteError {
    /// Every retained occurrence of `source`'s slot `class` is pinned by a live dependency: none can retire.
    AllVersionsRequired {
        source: NodeId,
        class: u32,
        limit: usize,
    },
    /// An endpoint that is not a labelled Entity node.
    NotEntity(NodeId),
    /// A relation that parses as the slot class but is not its canonical name.
    Shadowed,
    /// The active edge, the history, the tombstones and the version count disagree.
    Incomplete,
    /// An entity bound to itself.
    SelfBinding,
    /// A revision that is not an exact, increasing clock within range.
    Clock,
    /// A retirement marker that is not a distinct, earlier, unretained revision on an observation Token.
    Tombstone,
    /// An as-of read of an occurrence that was retired: what it was cannot be claimed.
    Retired { revision: u64 },
    /// An explicit binding over its hard bound (only the span policy retires).
    Bound { limit: usize },
    /// A new revision that does not follow the latest one.
    Revision,
    /// A dependency edge that does not name a retained or retired revision of its source.
    Dependency,
    /// A word-keyed write onto a slot that keeps identity-bound history.
    Unversioned,
    /// The one write routine refused the planned writes (`cycle::apply_writes`): a budget, or a malformed
    /// reference. Kept typed, so resource exhaustion and malformed state stay distinguishable.
    Write(crate::cycle::WriteRefusal),
    /// A refusal from the slot transition that plans this write (its own message).
    Transition(String),
}
impl std::fmt::Display for SlotWriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AllVersionsRequired {
                source,
                class,
                limit,
            } => write!(
                f,
                "slot version budget {limit} exhausted: every occurrence of {source}/{class} is required"
            ),
            Self::NotEntity(n) => write!(f, "node {n} is not a labelled Entity"),
            Self::Shadowed => f.write_str("noncanonical relation shadows slot version"),
            Self::Incomplete => f.write_str("slot has no complete version history"),
            Self::SelfBinding => f.write_str("self binding is not a slot value"),
            Self::Clock => f.write_str("malformed slot clock"),
            Self::Tombstone => f.write_str("malformed retirement history"),
            Self::Retired { revision } => write!(f, "slot occurrence {revision} was retired"),
            Self::Bound { limit } => write!(f, "slot version bound {limit} exceeded"),
            Self::Revision => f.write_str("expected an increasing exact slot revision"),
            Self::Dependency => f.write_str("invalid slot dependency"),
            Self::Unversioned => f.write_str("versioned slot requires an identity-bound write"),
            Self::Write(e) => write!(f, "{e}"),
            Self::Transition(s) => f.write_str(s),
        }
    }
}
impl std::error::Error for SlotWriteError {}
impl From<crate::cycle::WriteRefusal> for SlotWriteError {
    fn from(e: crate::cycle::WriteRefusal) -> Self {
        Self::Write(e)
    }
}
/// The slot transition's own refusals (`slots/mod.rs`) are carried as they are.
impl From<String> for SlotWriteError {
    fn from(s: String) -> Self {
        Self::Transition(s)
    }
}
impl From<SlotWriteError> for String {
    fn from(e: SlotWriteError) -> String {
        e.to_string()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetirementReason {
    VersionBudget,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Visibility {
    Absent,
    Live(Binding),
    Retired {
        source: NodeId,
        class: u32,
        revision: u64,
        at_token: NodeId,
        reason: RetirementReason,
    },
}

pub(super) fn retired(class: u32) -> String {
    format!("slot/retired/budget/{class}")
}
fn requires(class: u32) -> String {
    format!("slot/requires/{class}")
}

/// Dependencies of the observation being planned, before its Token exists.
#[derive(Default)]
pub(crate) struct Pins(BTreeSet<(NodeId, u32, u64)>);
impl Pins {
    /// Record the support on its consumer. A region that retains a
    /// descendant retains this holder through the graph reference closure.
    pub(crate) fn writes(&self, holder: Place) -> impl Iterator<Item = GraphWrite> + '_ {
        self.0
            .iter()
            .map(move |&(source, class, revision)| GraphWrite::Edge {
                from: holder.clone(),
                relation: requires(class),
                to: Place::Node(source),
                weight: revision as f64,
                replace: false,
            })
    }
}

impl SlotView<'_> {
    /// An observation that supports the emitted word can depend on both
    /// edges of a walk. Preserve tied and non-maximal explanations too.
    pub(crate) fn pins(
        &self,
        focus: &[u32],
        cfg: &super::SlotConfig,
        exclude: &[u32],
        word: u32,
    ) -> Result<Pins, String> {
        let (starts, excluded) = self.scope(focus, exclude);
        let mut pins = Pins::default();
        let mut pin = |src: NodeId, e: &Edge| -> Result<(), StateError> {
            let class = self
                .g
                .types
                .name(e.rel)
                .strip_prefix(super::SLOT_PREFIX)
                .and_then(|s| s.parse::<u32>().ok())
                .ok_or(StateError::Malformed("invalid slot class"))?;
            let b = self
                .binding_at(src, class, u64::MAX)
                .map_err(|_| StateError::Malformed("invalid binding"))?
                .ok_or(StateError::Malformed("missing binding"))?;
            if b.target != e.dst || b.revision as f64 != e.weight {
                return Err(StateError::Malformed("slot dependency mismatch"));
            }
            pins.0.insert((src, class, b.revision));
            if pins.0.len() > cfg.slot_of.len().saturating_mul(2) {
                return Err(StateError::Budget("slot dependencies"));
            }
            Ok(())
        };
        Self::walk(&starts, &excluded, cfg)
            .visit_paths(self.g, |p| {
                if self.word(p.destination()) == Some(word) {
                    pin(p.start, p.first.edge)?;
                    if let Some(second) = p.second {
                        pin(p.first.dst(), second.edge)?;
                    }
                }
                Ok(())
            })
            .map_err(|e| format!("slot dependency paths: {e:?}"))?;
        Ok(pins)
    }

    /// Only the ordinary span policy may retire a version. Explicit
    /// commit_binding keeps its original hard bound. A live dependency
    /// protects exactly the occurrence it refers to until removed.
    pub(super) fn victim(
        &self,
        prior: Binding,
        limit: usize,
        pending: &Pins,
    ) -> Result<u64, SlotWriteError> {
        let Binding {
            source,
            class,
            revision,
            ..
        } = prior;
        let mut live = BTreeSet::new();
        if let Some(rel) = self.g.types.get(&requires(class)) {
            for holder in self.g.incoming(source, rel) {
                for e in self
                    .g
                    .edges(holder, rel)
                    .into_iter()
                    .filter(|e| e.dst == source)
                {
                    let r = e.weight as u64;
                    if r == 0 || r as f64 != e.weight || r > revision {
                        return Err(SlotWriteError::Dependency);
                    }
                    live.insert(r);
                }
            }
        }
        let old = self
            .g
            .types
            .get(&super::versions::history(class))
            .map(|t| self.g.edges(source, t))
            .unwrap_or_default();
        let mut candidate = None;
        for r in old.iter().map(|e| e.weight as u64).chain([revision]) {
            if !live.remove(&r) && !pending.0.contains(&(source, class, r)) {
                candidate = candidate.or(Some(r));
            }
        }
        if !live.is_empty() {
            return Err(SlotWriteError::Dependency);
        }
        candidate.ok_or(SlotWriteError::AllVersionsRequired {
            source,
            class,
            limit,
        })
    }

    pub(super) fn tombstones(
        &self,
        source: NodeId,
        class: u32,
    ) -> Result<Vec<Edge>, SlotWriteError> {
        let markers = self
            .g
            .types
            .get(&retired(class))
            .map(|r| self.g.edges(source, r))
            .unwrap_or_default();
        for edge in &markers {
            if self.g.kind(edge.dst) != Some(NodeKind::Token) {
                return Err(SlotWriteError::Tombstone);
            }
        }
        Ok(markers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slots::{commit_binding, SlotConfig};
    use qlm_wgraph::{Graph, Mode, Predict, Provenance, StateBudgets};

    #[test]
    fn retention_charges_only_distinct_supporting_occurrences() {
        let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
        g.set_state_budgets(StateBudgets {
            max_nodes: 16,
            max_edges: 32,
            max_dense_values: 0,
        });
        let label = g.types.id(crate::cycle::ENTITY_WORD);
        let node = |g: &mut Graph, w| {
            let n = g
                .add_node(
                    NodeKind::Entity,
                    Provenance {
                        mode: Mode::Supplied,
                        by: None,
                        op: "fixture".into(),
                    },
                )
                .unwrap();
            g.set_attr(n, label, qlm_alu::Value::int(w)).unwrap();
            n
        };
        for w in 0..5 {
            node(&mut g, w);
        }
        let link = |g: &mut Graph, source, target| {
            commit_binding(
                g,
                Binding {
                    source,
                    class: target as u32,
                    target,
                    revision: 1,
                },
                1,
            )
            .unwrap()
        };
        for mid in [1, 2] {
            link(&mut g, 0, mid);
            for end in [0, 3, 4] {
                link(&mut g, mid, end);
            }
        }
        let cfg = SlotConfig {
            slot_of: (0..5).collect(),
            value: vec![true; 5],
            addressable: vec![true; 5],
            recency: 0.,
            rho: 0.5,
            carry: false,
            consume: false,
        };
        let view = SlotView::of(&g);
        assert_eq!(
            view.pins(&[0], &cfg, &[], 4).unwrap().0,
            BTreeSet::from([(0, 1, 1), (0, 2, 1), (1, 4, 1), (2, 4, 1)])
        );
        assert!(view.pins(&[0], &cfg, &[4], 4).unwrap().0.is_empty());
        for _ in 0..7 {
            let n = node(&mut g, 0);
            link(&mut g, n, 1);
        }
        assert!(
            matches!(SlotView::of(&g).pins(&[0],&cfg,&[],4), Err(s) if s.contains("slot dependencies"))
        );
    }

    #[test]
    fn shared_dependencies_outlive_an_observation_and_either_branch() {
        use crate::cycle::apply_writes;
        let limits = StateBudgets {
            max_nodes: 12,
            max_edges: 8,
            max_dense_values: 0,
        };
        for survivor in [0, 1] {
            let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
            g.set_state_budgets(limits);
            let label = g.types.id(crate::cycle::ENTITY_WORD);
            let node = |g: &mut Graph, kind| {
                g.add_node(
                    kind,
                    Provenance {
                        mode: Mode::Supplied,
                        by: None,
                        op: "fixture".into(),
                    },
                )
                .unwrap()
            };
            for w in 0..3 {
                let n = node(&mut g, NodeKind::Entity);
                g.set_attr(n, label, qlm_alu::Value::int(w)).unwrap();
            }
            let facts = [0, 1].map(|source| Binding {
                source,
                target: source + 1,
                class: 0,
                revision: 1,
            });
            for b in facts {
                commit_binding(&mut g, b, 1).unwrap();
            }
            let cfg = SlotConfig {
                slot_of: vec![0; 3],
                value: vec![true; 3],
                addressable: vec![true; 3],
                recency: 0.,
                rho: 0.5,
                carry: false,
                consume: false,
            };
            let last = g.open_region(limits).unwrap();
            let both = g.open_region(limits).unwrap();
            let initial = g.open_region(limits).unwrap();
            let observation = node(&mut g, NodeKind::Event);
            let shared = node(&mut g, NodeKind::Result);
            let branches = [node(&mut g, NodeKind::Goal), node(&mut g, NodeKind::Goal)];
            let pins = SlotView::of(&g).pins(&[0], &cfg, &[], 2).unwrap();
            let writes: Vec<_> = [observation, shared]
                .into_iter()
                .flat_map(|id| pins.writes(Place::Node(id)))
                .collect();
            apply_writes(&mut g, None, &writes).unwrap();
            let from = g.types.id("derived_from");
            for branch in branches {
                let child = node(&mut g, NodeKind::Result);
                g.add_edge(branch, from, child, 1.).unwrap();
                g.add_edge(child, from, shared, 1.).unwrap();
            }
            let blocked = |g: &Graph| {
                for b in facts {
                    assert!(matches!(
                        SlotView::of(g).victim(b, 1, &Pins::default()),
                        Err(SlotWriteError::AllVersionsRequired { .. })
                    ));
                }
            };
            let map = g.commit_region(&initial, &branches).unwrap();
            assert_eq!(map.get(observation), None);
            blocked(&g);
            g.commit_region(&both, &[map.get(branches[survivor]).unwrap()])
                .unwrap();
            blocked(&g);
            g.discard_region(&last).unwrap();
            for b in facts {
                assert_eq!(SlotView::of(&g).victim(b, 1, &Pins::default()).unwrap(), 1);
            }
        }
    }

    #[test]
    fn no_room_for_retirement_record_preserves_the_active_occurrence() {
        use crate::cycle::{apply_writes, WriteRefusal};
        let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
        g.set_state_budgets(StateBudgets {
            max_nodes: 3,
            max_edges: 1,
            max_dense_values: 0,
        });
        let label = g.types.id(crate::cycle::ENTITY_WORD);
        for w in 0..3 {
            let n = g
                .add_node(
                    NodeKind::Entity,
                    Provenance {
                        mode: Mode::Supplied,
                        by: None,
                        op: "fixture".into(),
                    },
                )
                .unwrap();
            g.set_attr(n, label, qlm_alu::Value::int(w)).unwrap();
        }
        let first = Binding {
            source: 0,
            class: 0,
            target: 1,
            revision: 1,
        };
        commit_binding(&mut g, first, 1).unwrap();
        g.add(0);
        let plan = SlotView::of(&g)
            .plan_binding(
                Place::Node(0),
                Some(0),
                0,
                Place::Node(2),
                2,
                (1, Some(&Pins::default())),
            )
            .unwrap();
        let token = g.token_nodes()[0];
        assert!(matches!(
            apply_writes(&mut g, Some(token), &plan),
            Err(WriteRefusal::Budget(_))
        ));
        let view = SlotView::of(&g);
        assert_eq!(view.binding_at(0, 0, 2).unwrap(), Some(first));
        assert!(view.tombstones(0, 0).unwrap().is_empty());
    }
}
