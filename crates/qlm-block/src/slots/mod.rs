//! **Slots.** A per-document associative memory: keys (tokens) with slots, each slot holding
//! the latest value written to it and the time of the write.
//!
//! - **Store** ([`SlotMemory`]): key -> {slot -> (value, time)}, held in a working graph as Entity
//!   nodes and slot edges. A write overwrites the slot's
//!   value (an update, not an accumulation).
//! - **Transition** ([`SlotMemory::commit`]): one tick of the clock. The subject's slots get every
//!   value token of a span, each in its slot class `slot_of[value]`; every addressable value in
//!   the span gets the subject written back into slot `slot_of[subject]` (the reverse link).
//! - **Read** ([`SlotMemory::weights`]): focus keys address their slots. A value at age a (clock
//!   ticks since the key's newest write) gets weight recency^a (1 with recency 0). Values that
//!   are themselves keys (addressable by data, or present in the store) are read again, a
//!   successive read: their values get weight rho · (first weight) · recency^(age in the second
//!   key). Weights combine by maximum; the focus keys themselves and caller-excluded values are
//!   removed.
//!
//! Which tokens are values, which are addressable and which slot each belongs to are data
//! ([`SlotConfig`]). The memory does not decide what a subject or a focus is: the caller
//! supplies them (the reference's entity heuristics, question routing and label rules stay in
//! the research layer). [`SlotSession`] runs the memory along a document and composes its read
//! with a model's distribution ([`ReadTables`]).
//!
//! Reference: `q-lm-arch/v6/state.py` (`_StS._commit`, `_StS._weights`, `_StS._mix`,
//! `_StS._post`).

pub mod read;
mod retention;
pub(crate) use retention::Pins;
pub use retention::{RetirementReason, SlotWriteError, Visibility};
mod versions;
pub use versions::{commit_binding, Binding};
mod session;

pub use read::ReadTables;
pub use session::SlotSession;

use crate::cycle::{apply_writes, entity, GraphWrite, Place, WriteRefusal, ENTITY_WORD};
use crate::select::{finite_nonneg, hop_weight, Decay};
use qlm_alu::Value;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{shared_graph, Graph, Mode, NodeKind, Provenance, SharedGraph, StateBudgets};
use std::collections::BTreeMap;

/// The memory's data and read parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotConfig {
    /// Slot class of every token.
    pub slot_of: Vec<u32>,
    /// Tokens that can be written as values.
    pub value: Vec<bool>,
    /// Tokens addressable as keys by data (they get reverse links and successive reads).
    pub addressable: Vec<bool>,
    /// Age decay of a read: weight recency^age; 0 turns decay off (every value weight 1).
    pub recency: f64,
    /// Weight of the successive read (values of values); 0 turns it off.
    pub rho: f64,
    /// Read the previous span's focus when the current one is empty.
    pub carry: bool,
    /// Values already read and emitted in the current span are not read again until it ends.
    pub consume: bool,
}

impl SlotConfig {
    pub fn check(&self) -> Result<(), String> {
        let n = self.slot_of.len();
        if n == 0 {
            return Err("an empty vocabulary".into());
        }
        if self.value.len() != n || self.addressable.len() != n {
            return Err(format!(
                "slot_of, value and addressable cover {n}, {} and {} tokens",
                self.value.len(),
                self.addressable.len()
            ));
        }
        finite_nonneg(self.recency, "recency")?;
        finite_nonneg(self.rho, "rho")?;
        Ok(())
    }
    /// The read's age decay ([`Decay::PerStep`]; recency 0 is [`Decay::Off`]).
    pub fn decay(&self) -> Decay {
        if self.recency > 0.0 {
            Decay::PerStep(self.recency)
        } else {
            Decay::Off
        }
    }
    pub(crate) fn is(&self, mask: &[bool], t: u32) -> bool {
        mask.get(t as usize).copied().unwrap_or(false)
    }
}

/// A slot's content: the latest value and the clock time of its write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fact {
    pub value: u32,
    pub time: u64,
}

/// Identity retained until the caller has chosen the observable projection.
/// Weight is the existing maximum over paths to this specific node.
pub(crate) struct Offer {
    pub(crate) node: NodeId,
    pub(crate) word: u32,
    pub(crate) weight: f64,
}

/// Projection only. Offers are ranked by weight. Equal words do not add mass.
pub(crate) fn project(offers: Vec<Offer>) -> Vec<(u32, f64)> {
    let mut out: Vec<_> = offers.into_iter().map(|o| (o.word, o.weight)).collect();
    out.sort_by_key(|x| x.0);
    out.dedup_by_key(|x| x.0);
    out
}

/// key -> {slot -> fact}, with the write clock, held in a working graph: every key or value token
/// is an Entity node (exact attribute `token`), and a slot is an edge `slot/<class>` from the key's
/// node to its value's node, overwritten on write ([`Graph::set_edge`]), whose weight is the clock
/// tick of the write. A key is in the memory when its node has a slot edge.
///
/// The graph is a [`SharedGraph`]: in a composed session it is the document's working graph
/// ([`SlotMemory::on`]), shared with every other mechanism of the document; on its own
/// ([`SlotMemory::new`]) it is a fresh graph. Cloning copies the graph (the clone is detached).
pub struct SlotMemory {
    g: SharedGraph,
    time: u64,
}

impl Clone for SlotMemory {
    fn clone(&self) -> Self {
        SlotMemory {
            g: std::rc::Rc::new(std::cell::RefCell::new(self.g.borrow().clone())),
            time: self.time,
        }
    }
}

impl std::fmt::Debug for SlotMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotMemory")
            .field("time", &self.time)
            .field("entries", &self.entries().collect::<Vec<_>>())
            .finish()
    }
}

impl PartialEq for SlotMemory {
    fn eq(&self, o: &Self) -> bool {
        self.time == o.time && self.entries().eq(o.entries())
    }
}

/// The slot relation of a class, and back (a slot edge's relation is named `slot/<class>`).
pub(crate) fn relation(class: u32) -> String {
    format!("{SLOT_PREFIX}{class}")
}

/// The family of the slot relations (`slot/<class>`).
pub const SLOT_PREFIX: &str = "slot/";

/// The memory as it stands on a graph, read only: every read of the memory is one of these, so a reader holding
/// the graph (an operator of the cycle) and the [`SlotMemory`] handle read the same thing. It keeps nothing.
#[derive(Clone, Copy)]
pub struct SlotView<'a> {
    g: &'a Graph,
}

impl<'a> SlotView<'a> {
    pub fn of(g: &'a Graph) -> Self {
        SlotView { g }
    }
    fn word(&self, n: NodeId) -> Option<u32> {
        match self.g.attr(n, self.g.types.get(ENTITY_WORD)?) {
            Some(Value::Int(i)) => num_traits::ToPrimitive::to_u32(i),
            _ => None,
        }
    }
    /// A node's slots: its edges whose relation is a slot class.
    fn slots_of(&self, n: NodeId) -> BTreeMap<u32, Fact> {
        qlm_wgraph::policies::numbered_edges(self.g, n, SLOT_PREFIX)
            .into_iter()
            .map(|(class, e)| {
                (
                    class,
                    Fact {
                        value: self
                            .word(e.dst)
                            .expect("every memory node carries its token"),
                        time: e.weight as u64,
                    },
                )
            })
            .collect()
    }
    pub fn contains(&self, key: u32) -> bool {
        // Legacy comparison and slots(key) still use this same lexical key.
        entity(self.g, key).is_some_and(|n| {
            !qlm_wgraph::policies::numbered_edges(self.g, n, SLOT_PREFIX).is_empty()
        })
    }

    /// Focus discovery must not project or unwrap a target before validation.
    pub(crate) fn has_source(&self, key: u32) -> bool {
        self.candidates(key)
            .into_iter()
            .any(|n| !qlm_wgraph::policies::numbered_edges(self.g, n, SLOT_PREFIX).is_empty())
    }
    /// One-hop comparison candidates. A comparison asks for the newest
    /// matching value. If several classes point to one value only the newest
    /// time for that value can win. Keep the node identity until after the walk.
    pub(crate) fn timed_values(&self, key: u32) -> Vec<(u32, u64)> {
        use qlm_wgraph::policies::{Combine, EdgeScore, ReadAddress, Relations, Walk};
        let Some(start) = entity(self.g, key) else {
            return vec![];
        };
        let walk = Walk {
            starts: &[start],
            exclude: &[],
            second: None,
            combine: Combine::Max,
            relations: Relations::Numbered(SLOT_PREFIX),
            through: None,
            scoring: EdgeScore::Weight,
        };
        walk.scores(self.g, start)
            .expect("stored edges have finite weights and existing targets")
            .into_iter()
            .map(|(dst, t)| {
                (
                    self.word(dst).expect("every memory node carries its token"),
                    t as u64,
                )
            })
            .collect()
    }

    /// The slots of `key` (None if it was never written).
    pub fn slots(&self, key: u32) -> Option<BTreeMap<u32, Fact>> {
        let s = self.slots_of(entity(self.g, key)?);
        (!s.is_empty()).then_some(s)
    }
    /// Every key and its slots, in key order.
    pub fn entries(&self) -> Vec<(u32, BTreeMap<u32, Fact>)> {
        let mut keys: Vec<(u32, BTreeMap<u32, Fact>)> =
            (self.g.nodes_of(NodeKind::Entity).into_iter())
                .filter_map(|n| Some((self.word(n)?, self.slots_of(n))))
                .filter(|(_, s)| !s.is_empty())
                .collect();
        keys.sort_unstable_by_key(|(k, _)| *k);
        keys
    }

    /// The graph writes of one transition at clock tick `t` (see [`SlotMemory::commit`]), in the order written:
    /// for each (key, slot class, value), the two Entity nodes are ensured and the slot edge replaced.
    pub fn transition(
        &self,
        subject: u32,
        span: &[u32],
        cfg: &SlotConfig,
        t: u64,
    ) -> Result<Vec<GraphWrite>, String> {
        self.plan_transition(subject, span, cfg, t, None)
            .map_err(|e| e.to_string())
    }

    pub(crate) fn plan_transition(
        &self,
        subject: u32,
        span: &[u32],
        cfg: &SlotConfig,
        t: u64,
        limit: Option<(u32, &Pins)>,
    ) -> Result<Vec<GraphWrite>, SlotWriteError> {
        let n = cfg.slot_of.len();
        if subject as usize >= n {
            return Err(format!("subject {subject} outside the vocabulary 0..{n}").into());
        }
        // (key, slot class, value), in the order written
        let mut writes = Vec::new();
        let mut linked = Vec::new();
        for &w in span {
            if w == subject || !cfg.is(&cfg.value, w) {
                continue;
            }
            writes.push((subject, cfg.slot_of[w as usize], w));
            if cfg.is(&cfg.addressable, w) {
                linked.push(w);
            }
        }
        let back = cfg.slot_of[subject as usize];
        writes.extend(linked.into_iter().map(|o| (o, back, subject)));
        // Only the final target of each directed slot becomes visible at
        // span settlement. Preserve entity allocation order for replay.
        let mut final_write = BTreeMap::new();
        if limit.is_some() {
            for (i, &(key, class, _)) in writes.iter().enumerate() {
                final_write.insert((key, class), i);
            }
        }
        let ensure = |word| GraphWrite::Entity {
            word,
            provenance: Provenance {
                mode: Mode::Observed,
                by: None,
                op: "slot".into(),
            },
        };
        let mut list = Vec::with_capacity(3 * writes.len());
        for (i, (key, class, value)) in writes.into_iter().enumerate() {
            // A word-keyed write cannot safely choose a namesake. In
            // particular a Token with the same attribute must not receive it.
            for w in [key, value] {
                let ids = self.candidates(w);
                if ids.len() > 1 || entity(self.g, w) != ids.first().copied() {
                    return Err(
                        format!("slot write requires unambiguous entity for word {w}").into(),
                    );
                }
            }
            if let Some((max, pins)) = limit {
                // Preserve legacy allocation order even for non-final values.
                list.push(ensure(key));
                list.push(ensure(value));
                if final_write[&(key, class)] == i {
                    list.extend(self.plan_binding(
                        Place::Entity(key),
                        entity(self.g, key),
                        class,
                        Place::Entity(value),
                        t,
                        (max as usize, Some(pins)),
                    )?);
                }
                continue;
            }
            if entity(self.g, key).is_some_and(|n| self.bound(n, class)) {
                return Err(SlotWriteError::Unversioned);
            }
            list.push(ensure(key));
            list.push(ensure(value));
            list.push(GraphWrite::Edge {
                from: Place::Entity(key),
                relation: relation(class),
                to: Place::Entity(value),
                weight: t as f64,
                replace: true,
            });
        }
        Ok(list)
    }

    /// Read weights of the values addressed by `focus` (see the module docs), sorted by value;
    /// Excluded values are removed. Empty for no match or an invalid address (as for Address).
    pub fn weights(&self, focus: &[u32], cfg: &SlotConfig, exclude: &[u32]) -> Vec<(u32, f64)> {
        self.checked_weights(focus, cfg, exclude)
            .unwrap_or_default()
    }

    /// Every in-scope Entity matching a display word. A label alone never
    /// chooses among namesakes. No new graph nodes are allocated on a miss.
    pub fn candidates(&self, word: u32) -> Vec<NodeId> {
        let Some(label) = self.g.types.get(ENTITY_WORD) else {
            return vec![];
        };
        self.g
            .with_attr(label, &Value::Int(word.into()))
            .into_iter()
            .filter(|&n| self.g.kind(n) == Some(NodeKind::Entity))
            .collect()
    }

    fn walk<'b>(
        starts: &'b [NodeId],
        excluded: &'b [NodeId],
        cfg: &SlotConfig,
    ) -> qlm_wgraph::policies::Walk<'b> {
        use qlm_wgraph::policies::{Combine, EdgeScore, Relations, Walk};
        Walk {
            starts,
            exclude: excluded,
            second: (cfg.rho > 0.).then(|| hop_weight(cfg.rho, 1)),
            combine: Combine::Max,
            relations: Relations::Numbered(SLOT_PREFIX),
            through: None,
            scoring: EdgeScore::Recency {
                decay: cfg.decay(),
                clock: qlm_wgraph::policies::Clock::EdgeWeight,
            },
        }
    }

    /// Bind a particular entity as the source of an ordinary slot read.
    /// Keep the edges, intermediates and weights before token projection.
    /// For ambiguous focus call separately per candidate. Never cross-exclude
    /// namesakes merely because they share a display word.
    pub fn paths_from(
        &self,
        source: NodeId,
        cfg: &SlotConfig,
        exclude: &[NodeId],
        budget: usize,
    ) -> Result<Vec<qlm_wgraph::policies::WalkPath<'a>>, String> {
        if self.g.kind(source) != Some(NodeKind::Entity) {
            return Err("slot focus must be an entity".into());
        }
        cfg.check()?;
        let mut excluded = vec![source];
        excluded.extend_from_slice(exclude);
        Self::walk(&[source], &excluded, cfg)
            .paths(self.g, budget)
            .map_err(|e| format!("slot address: {e:?}"))
    }

    fn checked_weights(
        &self,
        focus: &[u32],
        cfg: &SlotConfig,
        exclude: &[u32],
    ) -> Result<Vec<(u32, f64)>, String> {
        self.offers(focus, cfg, exclude).map(project)
    }

    fn scope(&self, focus: &[u32], exclude: &[u32]) -> (Vec<NodeId>, Vec<NodeId>) {
        let mut starts: Vec<_> = focus.iter().flat_map(|&k| self.candidates(k)).collect();
        starts.sort_unstable();
        starts.dedup();

        let mut excluded = starts.clone();
        excluded.extend(exclude.iter().flat_map(|&k| self.candidates(k)));
        (starts, excluded)
    }
    /// Common address step for word prediction and settlement. Preserve every
    /// distinct destination until the read explicitly requests word weights.
    pub(crate) fn offers(
        &self,
        focus: &[u32],
        cfg: &SlotConfig,
        exclude: &[u32],
    ) -> Result<Vec<Offer>, String> {
        use qlm_wgraph::policies::ReadAddress;
        let (starts, excluded) = self.scope(focus, exclude);
        let Some(&first) = starts.first() else {
            return Ok(vec![]);
        };
        let walk = Self::walk(&starts, &excluded, cfg);
        let ranked = walk
            .scores(self.g, first)
            .map_err(|e| format!("slot address: {e:?}"))?;
        // The graph bounds traversal. The declared vocabulary width bounds
        // the retained offer row and hence the worst-case settlement fan-out.
        if ranked.len() > cfg.slot_of.len() {
            return Err("slot offer width exceeded".into());
        }
        ranked
            .into_iter()
            .map(|(node, weight)| {
                if self.g.kind(node) != Some(NodeKind::Entity) {
                    return Err("slot target is not an entity".to_string());
                }
                let word = self
                    .word(node)
                    .filter(|&w| (w as usize) < cfg.slot_of.len())
                    .ok_or("missing or invalid slot value")?;
                Ok(Offer { node, word, weight })
            })
            .collect()
    }
}

impl SlotMemory {
    /// An empty memory in a fresh graph that holds at most `budgets.max_nodes` nodes and
    /// `budgets.max_edges` edges per node; a write beyond them is refused.
    pub fn new(budgets: StateBudgets) -> Self {
        Self::on(shared_graph(budgets))
    }
    /// An empty memory in the working graph `g` (its budgets bound the memory's writes).
    pub fn on(g: SharedGraph) -> Self {
        SlotMemory { g, time: 0 }
    }
    /// The working graph holding the memory.
    pub fn graph(&self) -> std::cell::Ref<'_, Graph> {
        self.g.borrow()
    }
    /// Clock ticks so far (one per committed transition).
    pub fn time(&self) -> u64 {
        self.time
    }
    pub fn contains(&self, key: u32) -> bool {
        SlotView::of(&self.g.borrow()).contains(key)
    }
    /// The slots of `key` (None if it was never written).
    pub fn slots(&self, key: u32) -> Option<BTreeMap<u32, Fact>> {
        SlotView::of(&self.g.borrow()).slots(key)
    }
    /// Every key and its slots, in key order.
    pub fn entries(&self) -> impl Iterator<Item = (u32, BTreeMap<u32, Fact>)> + '_ {
        SlotView::of(&self.g.borrow()).entries().into_iter()
    }

    /// One transition: tick the clock, write every value token of `span` (except the subject;
    /// later tokens of a slot overwrite earlier ones) into the subject's slots, then write the
    /// subject back into each addressable value's slot `slot_of[subject]`. Tokens outside the
    /// configuration are not values.
    ///
    /// The writes are a graph-write list ([`SlotView::transition`]) applied by the shared routine
    /// ([`crate::cycle::apply_writes`]): all or nothing, so a refused transition leaves the graph, the slots,
    /// their times and the clock as they were. A slot write is an overwrite, not a new version.
    pub fn commit(&mut self, subject: u32, span: &[u32], cfg: &SlotConfig) -> Result<(), String> {
        let mut g = self.g.borrow_mut();
        let list = SlotView::of(&g).transition(subject, span, cfg, self.time + 1)?;
        apply_writes(&mut g, None, &list).map_err(|e| match e {
            WriteRefusal::Budget(b) => format!("Budget({b:?})"),
            e => e.to_string(),
        })?;
        self.time += 1;
        Ok(())
    }

    /// Read weights of the values addressed by `focus` ([`SlotView::weights`]).
    pub fn weights(&self, focus: &[u32], cfg: &SlotConfig, exclude: &[u32]) -> Vec<(u32, f64)> {
        SlotView::of(&self.g.borrow()).weights(focus, cfg, exclude)
    }
}
