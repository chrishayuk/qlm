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
mod session;

pub use read::ReadTables;
pub use session::SlotSession;

use crate::select::{finite_nonneg, hop_weight, Decay};
use qlm_alu::{BigInt, Value};
use qlm_wgraph::basics::{NodeId, TypeId};
use qlm_wgraph::{shared_graph, Graph, Mode, NodeKind, Provenance, SharedGraph, StateBudgets};
use std::collections::{BTreeMap, BTreeSet, HashMap};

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
    fn is(&self, mask: &[bool], t: u32) -> bool {
        mask.get(t as usize).copied().unwrap_or(false)
    }
}

/// A slot's content: the latest value and the clock time of its write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fact {
    pub value: u32,
    pub time: u64,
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
    token: TypeId,
    /// Slot class → its relation type, and back.
    rel: BTreeMap<u32, TypeId>,
    class: HashMap<TypeId, u32>,
    time: u64,
}

impl Clone for SlotMemory {
    fn clone(&self) -> Self {
        SlotMemory {
            g: std::rc::Rc::new(std::cell::RefCell::new(self.g.borrow().clone())),
            token: self.token,
            rel: self.rel.clone(),
            class: self.class.clone(),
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

impl SlotMemory {
    /// An empty memory in a fresh graph that holds at most `budgets.max_nodes` nodes and
    /// `budgets.max_edges` edges per node; a write beyond them is refused.
    pub fn new(budgets: StateBudgets) -> Self {
        Self::on(shared_graph(budgets))
    }
    /// An empty memory in the working graph `g` (its budgets bound the memory's writes).
    pub fn on(g: SharedGraph) -> Self {
        let token = g.borrow_mut().types.id("token");
        SlotMemory {
            g,
            token,
            rel: BTreeMap::new(),
            class: HashMap::new(),
            time: 0,
        }
    }
    /// The working graph holding the memory.
    pub fn graph(&self) -> std::cell::Ref<'_, Graph> {
        self.g.borrow()
    }
    /// Clock ticks so far (one per committed transition).
    pub fn time(&self) -> u64 {
        self.time
    }
    fn node(&self, g: &Graph, key: u32) -> Option<NodeId> {
        g.with_attr(self.token, &Value::Int(BigInt::from(key)))
            .first()
            .copied()
    }
    fn node_or_add(&mut self, key: u32) -> Result<NodeId, String> {
        if let Some(n) = self.node(&self.g.borrow(), key) {
            return Ok(n);
        }
        let prov = Provenance {
            mode: Mode::Observed,
            by: None,
            op: "slot".into(),
        };
        let mut g = self.g.borrow_mut();
        let n = (g.add_node(NodeKind::Entity, prov)).map_err(|e| format!("{e:?}"))?;
        (g.set_attr(n, self.token, Value::Int(BigInt::from(key)))).map_err(|e| format!("{e:?}"))?;
        Ok(n)
    }
    fn rel_of(&mut self, class: u32) -> TypeId {
        if let Some(&r) = self.rel.get(&class) {
            return r;
        }
        let r = self.g.borrow_mut().types.id(&format!("slot/{class}"));
        self.rel.insert(class, r);
        self.class.insert(r, class);
        r
    }
    fn token_of(&self, g: &Graph, n: NodeId) -> u32 {
        match g.attr(n, self.token) {
            Some(Value::Int(i)) => num_traits::ToPrimitive::to_u32(i).expect("a token id"),
            _ => unreachable!("every memory node carries its token"),
        }
    }
    fn write(&mut self, key: u32, class: u32, value: u32, t: u64) -> Result<(), String> {
        let (k, v) = (self.node_or_add(key)?, self.node_or_add(value)?);
        let r = self.rel_of(class);
        (self.g.borrow_mut().set_edge(k, r, v, t as f64)).map_err(|e| format!("{e:?}"))
    }
    /// A node's slots: its edges whose relation is one of this memory's slot classes.
    fn slots_of(&self, g: &Graph, n: NodeId) -> BTreeMap<u32, Fact> {
        (g.out_edges(n).iter())
            .filter_map(|e| {
                let c = *self.class.get(&e.rel)?;
                let f = Fact {
                    value: self.token_of(g, e.dst),
                    time: e.weight as u64,
                };
                Some((c, f))
            })
            .collect()
    }
    pub fn contains(&self, key: u32) -> bool {
        let g = self.g.borrow();
        self.node(&g, key)
            .is_some_and(|n| !self.slots_of(&g, n).is_empty())
    }
    /// The slots of `key` (None if it was never written).
    pub fn slots(&self, key: u32) -> Option<BTreeMap<u32, Fact>> {
        let g = self.g.borrow();
        let n = self.node(&g, key)?;
        let s = self.slots_of(&g, n);
        (!s.is_empty()).then_some(s)
    }
    /// Every key and its slots, in key order.
    pub fn entries(&self) -> impl Iterator<Item = (u32, BTreeMap<u32, Fact>)> + '_ {
        let g = self.g.borrow();
        let mut keys: Vec<(u32, BTreeMap<u32, Fact>)> = (g.nodes_of(NodeKind::Entity).into_iter())
            .filter(|&n| g.attr(n, self.token).is_some())
            .map(|n| (self.token_of(&g, n), self.slots_of(&g, n)))
            .filter(|(_, s)| !s.is_empty())
            .collect();
        keys.sort_unstable_by_key(|(k, _)| *k);
        keys.into_iter()
    }

    /// One transition: tick the clock, write every value token of `span` (except the subject;
    /// later tokens of a slot overwrite earlier ones) into the subject's slots, then write the
    /// subject back into each addressable value's slot `slot_of[subject]`. Tokens outside the
    /// configuration are not values.
    ///
    /// All or nothing: the transition's writes are checked against the graph's budgets before the
    /// first one, so a refused transition leaves the graph, the slots, their times and the clock
    /// as they were.
    pub fn commit(&mut self, subject: u32, span: &[u32], cfg: &SlotConfig) -> Result<(), String> {
        let n = cfg.slot_of.len();
        if subject as usize >= n {
            return Err(format!("subject {subject} outside the vocabulary 0..{n}"));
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
        self.room(&writes)?;
        self.time += 1;
        let t = self.time;
        for (key, class, value) in writes {
            self.write(key, class, value, t)?;
        }
        Ok(())
    }

    /// Checks, without writing, that every one of `writes` (key, slot class, value) fits the
    /// graph's budgets: the nodes for tokens not yet in the memory, and for each key the slots
    /// it does not yet hold (a slot it holds is overwritten and takes no room).
    fn room(&self, writes: &[(u32, u32, u32)]) -> Result<(), String> {
        let g = self.g.borrow();
        let max_edges = g.scope_budgets().map_err(|e| format!("{e:?}"))?.max_edges;
        let mut new_nodes = BTreeSet::new();
        let mut classes: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
        for &(key, class, value) in writes {
            for tok in [key, value] {
                if self.node(&g, tok).is_none() {
                    new_nodes.insert(tok);
                }
            }
            classes.entry(key).or_default().insert(class);
        }
        let mut edges = Vec::new();
        for (&key, cs) in &classes {
            match self.node(&g, key) {
                Some(n) => {
                    let held = |c: &u32| {
                        (g.types.get(&format!("slot/{c}")))
                            .is_some_and(|r| g.out_edges(n).iter().any(|e| e.rel == r))
                    };
                    edges.push((n, cs.iter().filter(|c| !held(c)).count()));
                }
                None if cs.len() > max_edges => return Err("Budget(\"max_edges\")".into()),
                None => {}
            }
        }
        g.room_for(new_nodes.len(), &edges)
            .map_err(|e| format!("{e:?}"))
    }

    /// Read weights of the values addressed by `focus` (see the module docs), sorted by value;
    /// `exclude` values are removed. Empty when nothing is addressed.
    pub fn weights(&self, focus: &[u32], cfg: &SlotConfig, exclude: &[u32]) -> Vec<(u32, f64)> {
        let decay = cfg.decay();
        let rho = hop_weight(cfg.rho, 1);
        let newest = |s: &BTreeMap<u32, Fact>| s.values().map(|f| f.time).max().unwrap_or(0);
        let mut wt: BTreeMap<u32, f64> = BTreeMap::new();
        let mut put = |v: u32, w: f64| {
            let e = wt.entry(v).or_insert(w);
            if w > *e {
                *e = w;
            }
        };
        let mut keys: Vec<u32> = focus.to_vec();
        keys.sort_unstable();
        keys.dedup();
        for &e in &keys {
            let Some(sl) = self.slots(e) else {
                continue;
            };
            let tmax = newest(&sl);
            for f in sl.values() {
                let a = decay.weight(tmax - f.time);
                put(f.value, a);
                if cfg.rho > 0.0 && (cfg.is(&cfg.addressable, f.value) || self.contains(f.value)) {
                    if let Some(s2) = self.slots(f.value) {
                        let t2 = newest(&s2);
                        for g in s2.values() {
                            if g.value != e {
                                put(g.value, rho * a * decay.weight(t2 - g.time));
                            }
                        }
                    }
                }
            }
        }
        for e in keys.iter().chain(exclude) {
            wt.remove(e);
        }
        wt.into_iter().collect()
    }
}
