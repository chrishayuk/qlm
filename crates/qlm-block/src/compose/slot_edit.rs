//! Graph edits of the slot memory (entity -> slot class -> value, [`crate::slots`]): set, move and clear one slot,
//! as an experiment's typed interventions between pushes ([`super::graph_edit`]: the same refusals after a failed
//! push or during a read, the same record, node marks and fitting-row refusal).
//!
//! An edit changes exactly the one slot edge it names, through the shared write routine
//! ([`crate::cycle::apply_writes`]: all or nothing, under the graph's budgets). A word always sits in its own slot class
//! (`slot_of[word]`), as a transition writes both a value (subject -> value) and its reverse link (value -> subject).
//! An edit does not maintain reverse links: each is a slot of its own, set, moved or cleared like any other (a
//! counterfactual that changes a value should say what it does with the old value's reverse link).
//! - **Set** writes the slot at the memory's clock (the newest transition's tick), so it reads as the newest fact of
//!   its key. A set to the value a slot already holds is inert (bit-identical reads) only when that fact is already at
//!   the clock; an older fact is made newest, which changes its recency.
//! - An edit that would add a node (an Entity not yet on the graph) is refused while a region is open
//!   ([`NEW_NODE_IN_REGION`]): the node would be the region's and released when it closes.
//! - **Move** relocates a fact to another entity's slot of the same class, keeping its write time.
//! - **Clear** removes the slot.
//!
//! A slot edit is a request of the one graph-edit entry point (`GraphEditRequest::SlotSet`, `SlotMove`, `SlotClear`:
//! [`super::ComposedSession::apply_graph_edit`]); its refusals are typed ([`SlotEditError`], wrapped in
//! [`super::edit_request::GraphEditError::Slot`]).

use super::edit_request::GraphEditError;
use super::graph_edit::{GraphEdit, PROVENANCE};
use super::slot_step::SLOT_LAST;
use crate::cycle::{apply_writes, entity, GraphWrite, Place, WriteRefusal};
use crate::slots::{relation, SlotConfig, SlotView};
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, Provenance, StateError};

/// The role of a word a slot edit names (in its refusal's text).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotWord {
    /// The entity whose slot is edited (`key`, `to_key`).
    Entity,
    /// The word a slot is set to.
    Value,
}

impl SlotWord {
    /// The role's name in a refusal's text.
    pub const fn name(self) -> &'static str {
        match self {
            SlotWord::Entity => ENTITY,
            SlotWord::Value => VALUE,
        }
    }
}

/// [`SlotWord::Entity`]'s name.
pub const ENTITY: &str = "entity";
/// [`SlotWord::Value`]'s name.
pub const VALUE: &str = "value";

/// Why a slot edit was refused. Nothing was changed, except after [`SlotEditError::RestoreFailed`] (which ends the
/// session).
#[derive(Clone, Debug, PartialEq)]
pub enum SlotEditError {
    /// The stack has no slot read.
    NoSlotRead,
    /// A word outside the memory's vocabulary (`0..size`).
    OutsideVocabulary {
        word: SlotWord,
        id: u32,
        size: usize,
    },
    /// A slot class outside the memory's (`0..classes`).
    ClassOutside { class: u32, classes: u32 },
    /// An entity as its own value (a transition never writes one).
    OwnValue { entity: u32 },
    /// A value of another slot class than the slot's.
    OtherClass { value: u32, own: u32, class: u32 },
    /// The edit would add a node (the Entity of `entity`) while `open` regions are open ([`NEW_NODE_IN_REGION`]).
    NewNodeInRegion { open: usize, entity: u32 },
    /// A move of an entity's slot to the same entity.
    MoveToItself { entity: u32 },
    /// The entity has no slot of the class.
    EmptySlot { entity: u32, class: u32 },
    /// A word-keyed slot edit on a session that keeps slot history: the edit cannot name which occurrence it
    /// changes (versioned edits go through identity-bound bindings).
    Versioned,
    /// The shared write routine refused the slot's write (nothing written).
    Write(WriteRefusal),
    /// The graph refused to remove the slot (nothing removed).
    State(StateError),
    /// A move's new slot was refused (`write`) and restoring the old one failed (`restore`): the graph was changed,
    /// so the session ends.
    RestoreFailed {
        key: u32,
        class: u32,
        write: WriteRefusal,
        restore: StateError,
    },
}

impl SlotEditError {
    /// Whether the graph was changed anyway (only when undoing a partial move failed).
    pub fn graph_changed(&self) -> bool {
        matches!(self, SlotEditError::RestoreFailed { .. })
    }
}

impl std::fmt::Display for SlotEditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SlotEditError::NoSlotRead => f.write_str("the stack has no slot read"),
            SlotEditError::OutsideVocabulary { word, id, size } => {
                write!(f, "{} {id} outside the vocabulary 0..{size}", word.name())
            }
            SlotEditError::ClassOutside { class, classes } => {
                write!(f, "slot class {class} outside 0..{classes}")
            }
            SlotEditError::OwnValue { entity } => write!(f, "entity {entity} as its own value"),
            SlotEditError::OtherClass { value, own, class } => {
                write!(f, "value {value} belongs to slot class {own}, not {class}")
            }
            SlotEditError::NewNodeInRegion { open, entity } => write!(
                f,
                "{NEW_NODE_IN_REGION} ({open} open; entity {entity} would be released with it)"
            ),
            SlotEditError::MoveToItself { entity } => {
                write!(f, "a move of entity {entity}'s slot to itself")
            }
            SlotEditError::EmptySlot { entity, class } => {
                write!(f, "entity {entity} has no slot {class}")
            }
            SlotEditError::Versioned => {
                f.write_str("a word-keyed slot edit cannot name an occurrence of a versioned slot")
            }
            SlotEditError::Write(e) => write!(f, "{e:?}"),
            SlotEditError::State(e) => write!(f, "{e:?}"),
            SlotEditError::RestoreFailed {
                key,
                class,
                write,
                restore,
            } => write!(
                f,
                "{write:?}; restoring entity {key}'s slot {class} failed: {restore:?}"
            ),
        }
    }
}

impl std::error::Error for SlotEditError {}

/// The memory's clock: the tick of its newest transition (the weight of the newest `slots.last` edge), 0 before any.
pub(crate) fn clock(g: &Graph) -> f64 {
    let Some(last) = g.types.get(SLOT_LAST) else {
        return 0.0;
    };
    (g.token_nodes().iter().rev())
        .find_map(|&t| {
            g.out_edges(t)
                .iter()
                .find(|e| e.rel == last)
                .map(|e| e.weight)
        })
        .unwrap_or(0.0)
}

/// Word `w` is in the memory's vocabulary.
fn word(cfg: &SlotConfig, w: u32, role: SlotWord) -> Result<(), SlotEditError> {
    let n = cfg.slot_of.len();
    match (w as usize) < n {
        true => Ok(()),
        false => Err(SlotEditError::OutsideVocabulary {
            word: role,
            id: w,
            size: n,
        }),
    }
}

/// The value slot `class` of entity `key` holds, and the key's Entity node.
fn held(g: &Graph, key: u32, class: u32) -> Option<(u32, NodeId)> {
    let n = entity(g, key)?;
    let f = SlotView::of(g).slots(key)?.get(&class).copied()?;
    Some((f.value, n))
}

/// The refusal of an edit that would add a node while a region is open: the node would be the region's, released
/// when it closes, leaving a logged edit that no longer exists (and a node id a later node may take).
pub const NEW_NODE_IN_REGION: &str = "an edit that adds a node while a region is open";

/// Refused when a region is open and an Entity of `words` is not on the graph yet (the edit would add it).
fn adds_no_node_in_region(g: &Graph, words: &[u32]) -> Result<(), SlotEditError> {
    let open = g.open_regions();
    match words.iter().find(|&&w| open > 0 && entity(g, w).is_none()) {
        Some(&w) => Err(SlotEditError::NewNodeInRegion { open, entity: w }),
        None => Ok(()),
    }
}

fn ensure(word: u32) -> GraphWrite {
    GraphWrite::Entity {
        word,
        provenance: Provenance {
            // an experimenter's node: neither said by the text nor computed by the model
            mode: Mode::Intervention,
            by: None,
            op: PROVENANCE.into(),
        },
    }
}

fn slot(from: u32, class: u32, to: u32, weight: f64) -> GraphWrite {
    GraphWrite::Edge {
        from: Place::Entity(from),
        relation: relation(class),
        to: Place::Entity(to),
        weight,
        replace: true,
    }
}

/// Slot class `class` is one of the memory's (`0..=max(slot_of)`).
fn class_in(cfg: &SlotConfig, class: u32) -> Result<(), SlotEditError> {
    let n = cfg.slot_of.iter().max().map_or(0, |m| m + 1);
    match class < n {
        true => Ok(()),
        false => Err(SlotEditError::ClassOutside { class, classes: n }),
    }
}

// Word-based interventions cannot pick a namesake or erase a version chain.
fn lexical(g: &Graph, word: u32, class: Option<u32>) -> Result<(), SlotEditError> {
    let view = SlotView::of(g);
    let ids = view.candidates(word);
    if ids.len() > 1
        || entity(g, word) != ids.first().copied()
        || class.is_some_and(|c| ids.first().is_some_and(|&n| view.bound(n, c)))
    {
        return Err(SlotEditError::State(StateError::Malformed(
            "slot edit requires an unambiguous unversioned key",
        )));
    }
    Ok(())
}

/// Sets slot `class` of entity `key` to the word `value` (a value, or a reverse link's subject). Refused for a word
/// outside the vocabulary, a class outside the memory's, a word of another slot class, an entity as its own value (a
/// transition never writes one), and past the graph's budgets (nothing is written).
pub fn set_slot(
    g: &mut Graph,
    cfg: &SlotConfig,
    key: u32,
    class: u32,
    value: u32,
) -> Result<GraphEdit, SlotEditError> {
    word(cfg, key, SlotWord::Entity)?;
    word(cfg, value, SlotWord::Value)?;
    class_in(cfg, class)?;
    if key == value {
        return Err(SlotEditError::OwnValue { entity: key });
    }
    let own = cfg.slot_of[value as usize];
    if own != class {
        return Err(SlotEditError::OtherClass { value, own, class });
    }
    lexical(g, key, Some(class))?;
    lexical(g, value, None)?;
    adds_no_node_in_region(g, &[key, value])?;
    let old = held(g, key, class).map(|h| h.0);
    let writes = [
        ensure(key),
        ensure(value),
        slot(key, class, value, clock(g)),
    ];
    apply_writes(g, None, &writes).map_err(SlotEditError::Write)?;
    let node = entity(g, key).expect("the write ensured the entity");
    Ok(GraphEdit::SlotSet {
        key,
        class,
        old,
        new: value,
        node,
    })
}

/// Moves the value in slot `class` of entity `key` to the same slot of entity `to_key` (replacing what it held),
/// keeping its write time. Refused for a word outside the vocabulary, a class outside the memory's, the same entity,
/// a move onto the value itself, an empty slot, and past the graph's budgets. The old slot is removed first (under its
/// node's own checks), then the new one is written all or nothing; if that is refused the old slot is restored, so a
/// move writes both slots or neither.
pub fn move_slot(
    g: &mut Graph,
    cfg: &SlotConfig,
    key: u32,
    class: u32,
    to_key: u32,
) -> Result<GraphEdit, SlotEditError> {
    word(cfg, key, SlotWord::Entity)?;
    word(cfg, to_key, SlotWord::Entity)?;
    class_in(cfg, class)?;
    if key == to_key {
        return Err(SlotEditError::MoveToItself { entity: key });
    }
    lexical(g, key, Some(class))?;
    lexical(g, to_key, Some(class))?;
    let (value, from) =
        held(g, key, class).ok_or(SlotEditError::EmptySlot { entity: key, class })?;
    if value == to_key {
        return Err(SlotEditError::OwnValue { entity: to_key });
    }
    lexical(g, value, None)?;
    adds_no_node_in_region(g, &[to_key])?;
    let time = SlotView::of(g).slots(key).expect("held")[&class].time as f64;
    let replaced = held(g, to_key, class).map(|h| h.0);
    // the old slot first (its node's own checks), then the new one all or nothing; a refused new slot restores the
    // old one (the edge just removed fits again), so a move writes both slots or neither
    let rel = g.types.id(&relation(class));
    g.remove_edges(from, rel).map_err(SlotEditError::State)?;
    let writes = [ensure(to_key), slot(to_key, class, value, time)];
    if let Err(e) = apply_writes(g, None, &writes) {
        // the edge just removed, re-added on its own node (which held it a moment ago); it comes last among the node's
        // edges, which no read depends on (slots are read by class)
        let target = entity(g, value).expect("the slot's value is an Entity node");
        return Err(match g.add_edge(from, rel, target, time) {
            Ok(()) => SlotEditError::Write(e),
            Err(restore) => SlotEditError::RestoreFailed {
                key,
                class,
                write: e,
                restore,
            },
        });
    }
    let to = entity(g, to_key).expect("the write ensured the entity");
    Ok(GraphEdit::SlotMove {
        key,
        to_key,
        class,
        value,
        replaced,
        nodes: [from, to],
    })
}

/// Empties slot `class` of entity `key`. Refused for a word outside the vocabulary, a class outside the memory's and
/// an empty slot.
pub fn clear_slot(
    g: &mut Graph,
    cfg: &SlotConfig,
    key: u32,
    class: u32,
) -> Result<GraphEdit, SlotEditError> {
    word(cfg, key, SlotWord::Entity)?;
    class_in(cfg, class)?;
    lexical(g, key, Some(class))?;
    let (old, node) = held(g, key, class).ok_or(SlotEditError::EmptySlot { entity: key, class })?;
    let rel = g.types.id(&relation(class));
    g.remove_edges(node, rel).map_err(SlotEditError::State)?;
    Ok(GraphEdit::SlotClear {
        key,
        class,
        old,
        node,
    })
}

impl<M: std::ops::Deref<Target = crate::Model> + Clone> super::ComposedSession<M> {
    /// The stack's slot configuration for a slot edit; refused after a failed push (first, as for every edit) and
    /// without a slot read.
    pub(super) fn slots_to_edit(&self) -> Result<SlotConfig, GraphEditError> {
        self.editable()?;
        if self.versioned_slots() {
            return Err(GraphEditError::Slot(SlotEditError::Versioned));
        }
        (self.slot_config().cloned()).ok_or(GraphEditError::Slot(SlotEditError::NoSlotRead))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each refusal's text, byte for byte the text the slot edits gave before they moved onto the one entry point.
    #[test]
    fn each_refusal_says_what_it_said() {
        let state = StateError::Budget("max_edges");
        let cases = [
            (SlotEditError::NoSlotRead, "the stack has no slot read"),
            (
                SlotEditError::OutsideVocabulary {
                    word: SlotWord::Entity,
                    id: 41,
                    size: 41,
                },
                "entity 41 outside the vocabulary 0..41",
            ),
            (
                SlotEditError::OutsideVocabulary {
                    word: SlotWord::Value,
                    id: 41,
                    size: 41,
                },
                "value 41 outside the vocabulary 0..41",
            ),
            (
                SlotEditError::ClassOutside {
                    class: 3,
                    classes: 3,
                },
                "slot class 3 outside 0..3",
            ),
            (
                SlotEditError::OwnValue { entity: 9 },
                "entity 9 as its own value",
            ),
            (
                SlotEditError::OtherClass {
                    value: 1,
                    own: 1,
                    class: 0,
                },
                "value 1 belongs to slot class 1, not 0",
            ),
            (
                SlotEditError::NewNodeInRegion { open: 1, entity: 4 },
                "an edit that adds a node while a region is open (1 open; entity 4 would be released with it)",
            ),
            (
                SlotEditError::MoveToItself { entity: 7 },
                "a move of entity 7's slot to itself",
            ),
            (
                SlotEditError::EmptySlot {
                    entity: 0,
                    class: 0,
                },
                "entity 0 has no slot 0",
            ),
            (
                SlotEditError::Write(WriteRefusal::Budget("max_nodes")),
                "Budget(\"max_nodes\")",
            ),
            (SlotEditError::State(state.clone()), "Budget(\"max_edges\")"),
            (
                SlotEditError::RestoreFailed {
                    key: 7,
                    class: 2,
                    write: WriteRefusal::Budget("max_nodes"),
                    restore: state,
                },
                "Budget(\"max_nodes\"); restoring entity 7's slot 2 failed: Budget(\"max_edges\")",
            ),
        ];
        for (e, want) in cases {
            assert_eq!(e.to_string(), want);
            assert_eq!(
                e.graph_changed(),
                matches!(e, SlotEditError::RestoreFailed { .. })
            );
        }
        assert_eq!(
            [SlotWord::Entity.name(), SlotWord::Value.name()],
            [ENTITY, VALUE]
        );
    }
}
