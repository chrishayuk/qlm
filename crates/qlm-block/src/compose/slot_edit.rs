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

use super::graph_edit::{EditFailure, GraphEdit, PROVENANCE};
use super::slot_step::SLOT_LAST;
use crate::cycle::{apply_writes, entity, GraphWrite, Place};
use crate::slots::{SlotConfig, SlotView};
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, Provenance};

/// The relation of slot class `class` (as the memory names it).
fn relation(class: u32) -> String {
    format!("slot/{class}")
}

/// The memory's clock: the tick of its newest transition (the weight of the newest `slots.last` edge), 0 before any.
fn clock(g: &Graph) -> f64 {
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
fn word(cfg: &SlotConfig, w: u32, what: &str) -> Result<(), String> {
    let n = cfg.slot_of.len();
    match (w as usize) < n {
        true => Ok(()),
        false => Err(format!("{what} {w} outside the vocabulary 0..{n}")),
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
fn adds_no_node_in_region(g: &Graph, words: &[u32]) -> Result<(), String> {
    let open = g.open_regions();
    match words.iter().find(|&&w| open > 0 && entity(g, w).is_none()) {
        Some(w) => Err(format!(
            "{NEW_NODE_IN_REGION} ({open} open; entity {w} would be released with it)"
        )),
        None => Ok(()),
    }
}

fn ensure(word: u32) -> GraphWrite {
    GraphWrite::Entity {
        word,
        provenance: Provenance {
            mode: Mode::Supplied,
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
fn class_in(cfg: &SlotConfig, class: u32) -> Result<(), String> {
    let n = cfg.slot_of.iter().max().map_or(0, |m| m + 1);
    match class < n {
        true => Ok(()),
        false => Err(format!("slot class {class} outside 0..{n}")),
    }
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
) -> Result<GraphEdit, String> {
    word(cfg, key, "entity")?;
    word(cfg, value, "value")?;
    class_in(cfg, class)?;
    if key == value {
        return Err(format!("entity {key} as its own value"));
    }
    let own = cfg.slot_of[value as usize];
    if own != class {
        return Err(format!(
            "value {value} belongs to slot class {own}, not {class}"
        ));
    }
    adds_no_node_in_region(g, &[key, value])?;
    let old = held(g, key, class).map(|h| h.0);
    let writes = [
        ensure(key),
        ensure(value),
        slot(key, class, value, clock(g)),
    ];
    apply_writes(g, None, &writes).map_err(|e| format!("{e:?}"))?;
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
) -> Result<GraphEdit, EditFailure> {
    word(cfg, key, "entity")?;
    word(cfg, to_key, "entity")?;
    class_in(cfg, class)?;
    if key == to_key {
        return Err(format!("a move of entity {key}'s slot to itself").into());
    }
    let (value, from) =
        held(g, key, class).ok_or_else(|| format!("entity {key} has no slot {class}"))?;
    if value == to_key {
        return Err(format!("entity {to_key} as its own value").into());
    }
    adds_no_node_in_region(g, &[to_key])?;
    let time = SlotView::of(g).slots(key).expect("held")[&class].time as f64;
    let replaced = held(g, to_key, class).map(|h| h.0);
    // the old slot first (its node's own checks), then the new one all or nothing; a refused new slot restores the
    // old one (the edge just removed fits again), so a move writes both slots or neither
    let rel = g.types.id(&relation(class));
    g.remove_edges(from, rel)
        .map_err(|e| EditFailure::from(format!("{e:?}")))?;
    let writes = [ensure(to_key), slot(to_key, class, value, time)];
    if let Err(e) = apply_writes(g, None, &writes) {
        // the edge just removed, re-added on its own node (which held it a moment ago); it comes last among the node's
        // edges, which no read depends on (slots are read by class)
        let target = entity(g, value).expect("the slot's value is an Entity node");
        return Err(match g.add_edge(from, rel, target, time) {
            Ok(()) => format!("{e:?}").into(),
            Err(r) => EditFailure {
                message: format!("{e:?}; restoring entity {key}'s slot {class} failed: {r:?}"),
                graph_changed: true,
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
) -> Result<GraphEdit, String> {
    word(cfg, key, "entity")?;
    class_in(cfg, class)?;
    let (old, node) =
        held(g, key, class).ok_or_else(|| format!("entity {key} has no slot {class}"))?;
    let rel = g.types.id(&relation(class));
    g.remove_edges(node, rel).map_err(|e| format!("{e:?}"))?;
    Ok(GraphEdit::SlotClear {
        key,
        class,
        old,
        node,
    })
}

impl<M: std::ops::Deref<Target = crate::Model> + Clone> super::ComposedSession<M> {
    /// The stack's slot configuration; refused after a failed push (first, as for every edit) and without a slot read.
    fn slots_to_edit(&self) -> Result<SlotConfig, String> {
        self.editable()?;
        (self.slot_config().cloned()).ok_or_else(|| "the stack has no slot read".into())
    }

    /// Sets a slot ([`set_slot`]), logged as a graph edit.
    pub fn set_slot(&mut self, key: u32, class: u32, value: u32) -> Result<(), String> {
        let cfg = self.slots_to_edit()?;
        self.edit_graph(|g| Ok(set_slot(g, &cfg, key, class, value)?))
    }

    /// Moves a slot's value to another entity ([`move_slot`]), logged as a graph edit.
    pub fn move_slot(&mut self, key: u32, class: u32, to_key: u32) -> Result<(), String> {
        let cfg = self.slots_to_edit()?;
        self.edit_graph(|g| move_slot(g, &cfg, key, class, to_key))
    }

    /// Empties a slot ([`clear_slot`]), logged as a graph edit.
    pub fn clear_slot(&mut self, key: u32, class: u32) -> Result<(), String> {
        let cfg = self.slots_to_edit()?;
        self.edit_graph(|g| Ok(clear_slot(g, &cfg, key, class)?))
    }
}
