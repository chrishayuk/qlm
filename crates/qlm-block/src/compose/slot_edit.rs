//! Graph edits of the slot memory (entity -> slot class -> value, [`crate::slots`]): set, move and clear one slot,
//! as an experiment's typed interventions between pushes ([`super::graph_edit`]: the same refusals after a failed
//! push or during a read, the same record, node marks and fitting-row refusal).
//!
//! An edit changes exactly the one slot edge it names, through the shared write routine
//! ([`crate::cycle::apply_writes`]: all or nothing, under the graph's budgets). A word always sits in its own slot class
//! (`slot_of[word]`), as a transition writes both a value (subject -> value) and its reverse link (value -> subject).
//! An edit does not maintain reverse links: each is a slot of its own, set, moved or cleared like any other (a
//! counterfactual that changes a value should say what it does with the old value's reverse link).
//! - **Set** writes a new version of the slot at the memory's clock (the newest transition's tick, never before the slot's newest version), so it reads as the newest fact of
//!   its key. A set to the value a slot already holds is inert (bit-identical reads) only when that fact is already at
//!   the clock; an older fact is made newest, which changes its recency.
//! - **Move** gives another entity's slot of the same class the value and clears the slot it came from.
//! - **Clear** writes a version of the slot that holds no value.
//!
//! **One lifecycle.** Each of the three supersedes the version it ends, whether or not an observation read it. That
//! version keeps its value and is read as of its revision; an observation derived from it is no longer eligible
//! ([`crate::cycle::selection::ineligibility`] names the version and why). An edit at the version's own tick shares
//! its revision: the old version is then reached by its node, as an as-of read answers the newest of a tick.
//! Every edit adds a version node, so each is refused while a region is open ([`NEW_NODE_IN_REGION`]): the node would
//! be the region's and released when it closes.
//!
//! A slot edit is a request of the one graph-edit entry point (`GraphEditRequest::SlotSet`, `SlotMove`, `SlotClear`:
//! [`super::ComposedSession::apply_graph_edit`]); its refusals are typed ([`SlotEditError`], wrapped in
//! [`super::edit_request::GraphEditError::Slot`]).

use super::edit_request::GraphEditError;
use super::graph_edit::{GraphEdit, PROVENANCE};
use super::slot_step::{clock_at, SLOT_CLOCK};
use crate::cycle::construct::IdentityPolicy;
use crate::cycle::{apply_writes, AppliedWrites, GraphWrite, Place, WriteRefusal};
use crate::slots::referents::{Referents, Referred};
use crate::slots::versions::{BindingWrite, Retain};
use crate::slots::{Pins, SlotConfig, SlotView, SlotWriteError};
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
    /// The slot's version chain refused the edit (a malformed history, a revision before the slot's newest, every
    /// version required, retiring one a consumer depends on): nothing written.
    Version(SlotWriteError),
    /// The shared write routine refused the slot's write (nothing written).
    Write(WriteRefusal),
    /// The graph refused to remove the slot (nothing removed).
    State(StateError),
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
            SlotEditError::Version(e) => write!(f, "{e}"),
            SlotEditError::Write(e) => write!(f, "{e:?}"),
            SlotEditError::State(e) => write!(f, "{e:?}"),
        }
    }
}

impl std::error::Error for SlotEditError {}

/// The memory's clock: the tick of its newest transition (the exact [`SLOT_CLOCK`] of the newest end Token that has
/// one), 0 before any.
pub(crate) fn clock(g: &Graph) -> Result<u64, SlotEditError> {
    let Some(t) = g.types.get(SLOT_CLOCK) else {
        return Ok(0);
    };
    match (g.token_nodes().iter().rev()).find(|&&n| g.attr(n, t).is_some()) {
        Some(&end) => {
            clock_at(g, end).map_err(|e| SlotEditError::Version(SlotWriteError::Transition(e)))
        }
        None => Ok(0),
    }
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
fn held(g: &Graph, key: u32, class: u32) -> Result<Option<(u32, NodeId)>, SlotEditError> {
    let Some(n) = SlotView::of(g)
        .referent(key)
        .map_err(SlotEditError::Version)?
    else {
        return Ok(None);
    };
    let slots = SlotView::of(g).slots(key).map_err(SlotEditError::Version)?;
    Ok(slots.and_then(|s| s.get(&class).map(|f| (f.value, n))))
}

/// The refusal of an edit that would add a node while a region is open: the node would be the region's, released
/// when it closes, leaving a logged edit that no longer exists (and a node id a later node may take).
pub const NEW_NODE_IN_REGION: &str = "an edit that adds a node while a region is open";

/// Refused while a region is open: every slot edit that writes adds a version node of `entity`'s slot.
fn adds_no_node_in_region(g: &Graph, entity: u32) -> Result<(), SlotEditError> {
    match g.open_regions() {
        0 => Ok(()),
        open => Err(SlotEditError::NewNodeInRegion { open, entity }),
    }
}

fn provenance() -> Provenance {
    Provenance {
        // an experimenter's node: neither said by the text nor computed by the model
        mode: Mode::Intervention,
        by: None,
        op: PROVENANCE.into(),
    }
}

/// The writes of a new version of `holder`'s slot `class` holding `value` (both places in the list being planned),
/// restated at the memory's clock (never before the slot's newest version), keeping at most `max_versions` live
/// versions (the oldest unpinned one retires to make room). `new`: the index the version node takes in the list.
fn version(
    g: &Graph,
    max_versions: u32,
    (holder, class, value): (&Place, u32, &Place),
    new: usize,
) -> Result<Vec<GraphWrite>, SlotEditError> {
    let pins = Pins::default();
    let existing = on_graph(holder);
    let (at, head) = restated(g, existing, class, new)?;
    SlotView::of(g)
        .plan_binding(
            holder.clone(),
            existing,
            class,
            value.clone(),
            Retain::Span {
                max: max_versions as usize,
                pins: &pins,
                restate: head.as_slice(),
                again: false,
                // An experimenter's edit by word has no step allowance.
                charge: &mut |_, _| Ok(()),
            },
            at,
        )
        .map_err(SlotEditError::Version)
}

/// Where an edit's version of `holder`'s slot `class` is written: at the memory's clock, never before the slot's
/// newest version, by the experimenter.
fn restated(
    g: &Graph,
    holder: Option<NodeId>,
    class: u32,
    new: usize,
) -> Result<(BindingWrite, Option<NodeId>), SlotEditError> {
    let newest = match holder {
        Some(n) => (SlotView::of(g).chain(n, class))
            .map_err(SlotEditError::Version)?
            .first()
            .copied(),
        None => None,
    };
    Ok((
        BindingWrite {
            revision: clock(g)?.max(newest.map_or(0, |v| v.revision)).max(1),
            new,
            observed_at: None,
            provenance: provenance(),
        },
        newest.map(|v| v.node),
    ))
}

/// The writes that empty `holder`'s slot `class`: a new version that holds no value, restated at the memory's clock.
/// The version it supersedes keeps its value. `new`: the index the version node takes in the list.
fn cleared(
    g: &Graph,
    holder: NodeId,
    class: u32,
    new: usize,
) -> Result<Vec<GraphWrite>, SlotEditError> {
    (SlotView::of(g).plan_clear(holder, class, restated(g, Some(holder), class, new)?.0))
        .map_err(SlotEditError::Version)
}

/// Slot class `class` is one of the memory's (`0..=max(slot_of)`).
fn class_in(cfg: &SlotConfig, class: u32) -> Result<(), SlotEditError> {
    let n = cfg.slot_of.iter().max().map_or(0, |m| m.saturating_add(1));
    match class < n {
        true => Ok(()),
        false => Err(SlotEditError::ClassOutside { class, classes: n }),
    }
}

/// The node of a place on the graph already (None: one the list adds).
fn on_graph(p: &Place) -> Option<NodeId> {
    match p {
        Place::Node(n) => Some(*n),
        _ => None,
    }
}

/// The node a planned place became once `applied` was written.
fn written(p: &Place, applied: &AppliedWrites) -> NodeId {
    match p {
        Place::New(i) => applied.nodes[*i].1,
        other => on_graph(other).expect("a referent is on the graph or added by the list"),
    }
}

/// The referents of an edit's words, planned into `writes` under the stage's identity policy (an intervention's
/// Entities; a word whose set is unresolved, or past the policy's bound, is refused).
fn referents(
    g: &Graph,
    identity: &IdentityPolicy,
    writes: &mut Vec<GraphWrite>,
    words: &[u32],
) -> Result<Vec<Place>, SlotEditError> {
    let mut r = Referents::new(g, identity);
    (words.iter())
        .map(|&w| match r.of(writes, w, None, &provenance()) {
            Ok(Referred::One(p)) => Ok(p),
            // an edit by word names one Entity: several are refused, never a choice among them
            Ok(Referred::Several) => Err(SlotEditError::Version(SlotWriteError::Ambiguous {
                word: w,
                candidates: crate::cycle::construct::labelled(g, w).len(),
            })),
            Err(e) => Err(SlotEditError::Version(e)),
        })
        .collect()
}

/// Sets slot `class` of entity `key` to the word `value` (a value, or a reverse link's subject): a new version of
/// the slot at the memory's clock, so it reads as the newest fact of its key; the old version stays in the slot's
/// history. Refused for a word outside the vocabulary, a class outside the memory's, a word of another slot class,
/// an entity as its own value (a transition never writes one), while a region is open, and past the version or
/// graph budgets (nothing is written).
pub fn set_slot(
    g: &mut Graph,
    cfg: &SlotConfig,
    (max_versions, identity): (u32, &IdentityPolicy),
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
    let mut writes = Vec::new();
    let [holder, target]: [Place; 2] = (referents(g, identity, &mut writes, &[key, value])?)
        .try_into()
        .expect("one referent per word");
    adds_no_node_in_region(g, key)?;
    let old = held(g, key, class)?.map(|h| h.0);
    let new = crate::slots::versions::nodes_added(&writes);
    writes.extend(version(g, max_versions, (&holder, class, &target), new)?);
    let applied = apply_writes(g, None, &writes).map_err(SlotEditError::Write)?;
    let node = written(&holder, &applied);
    Ok(GraphEdit::SlotSet {
        key,
        class,
        old,
        new: value,
        node,
    })
}

/// Moves the value in slot `class` of entity `key` to the same slot of entity `to_key`: the key's slot is
/// cleared ([`clear_slot`]) and `to_key`'s slot gets a new version holding the value at the memory's clock (what it
/// held stays in its history). One write list: both slots change or neither. Refused for a word outside the
/// vocabulary, a class outside the memory's, the same entity, a move onto the value itself, an empty slot, while a
/// region is open, and past the version or graph budgets.
pub fn move_slot(
    g: &mut Graph,
    cfg: &SlotConfig,
    (max_versions, identity): (u32, &IdentityPolicy),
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
    let (value, from) =
        held(g, key, class)?.ok_or(SlotEditError::EmptySlot { entity: key, class })?;
    if value == to_key {
        return Err(SlotEditError::OwnValue { entity: to_key });
    }
    let mut writes = cleared(g, from, class, 0)?;
    let [to_holder, target]: [Place; 2] = (referents(g, identity, &mut writes, &[to_key, value])?)
        .try_into()
        .expect("one referent per word");
    adds_no_node_in_region(g, to_key)?;
    let replaced = held(g, to_key, class)?.map(|h| h.0);
    let new = crate::slots::versions::nodes_added(&writes);
    writes.extend(version(g, max_versions, (&to_holder, class, &target), new)?);
    let applied = apply_writes(g, None, &writes).map_err(SlotEditError::Write)?;
    let to = written(&to_holder, &applied);
    Ok(GraphEdit::SlotMove {
        key,
        to_key,
        class,
        value,
        replaced,
        nodes: [from, to],
    })
}

/// Empties slot `class` of entity `key`: a new version at the memory's clock holds no value, and the one it
/// supersedes stays readable in the slot's history. Refused for a word outside the vocabulary, a class outside the
/// memory's, an empty slot, while a region is open, and past the graph budgets.
pub fn clear_slot(
    g: &mut Graph,
    cfg: &SlotConfig,
    key: u32,
    class: u32,
) -> Result<GraphEdit, SlotEditError> {
    word(cfg, key, SlotWord::Entity)?;
    class_in(cfg, class)?;
    let (old, node) =
        held(g, key, class)?.ok_or(SlotEditError::EmptySlot { entity: key, class })?;
    adds_no_node_in_region(g, key)?;
    let writes = cleared(g, node, class, 0)?;
    apply_writes(g, None, &writes).map_err(SlotEditError::Write)?;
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
    pub(super) fn slots_to_edit(
        &self,
    ) -> Result<(SlotConfig, (u32, IdentityPolicy)), GraphEditError> {
        self.editable()?;
        let none = GraphEditError::Slot(SlotEditError::NoSlotRead);
        let cfg = self.slot_config().cloned().ok_or(none.clone())?;
        let step = self.slot_step().ok_or(none)?;
        Ok((cfg, (step.max_versions(), step.identity())))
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
            (SlotEditError::State(state), "Budget(\"max_edges\")"),
            (
                SlotEditError::Version(SlotWriteError::Revision),
                "expected an increasing exact slot revision",
            ),
        ];
        for (e, want) in cases {
            assert_eq!(e.to_string(), want);
        }
        assert_eq!(
            [SlotWord::Entity.name(), SlotWord::Value.name()],
            [ENTITY, VALUE]
        );
    }
}
