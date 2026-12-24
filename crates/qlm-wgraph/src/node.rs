//! Node storage: sparse weighted features by type, and interned feature-type names.

use crate::basics::{Token, TypeId, Value};
use indexmap::IndexMap;
use std::collections::HashMap;

/// Sparse weighted features of one type, in insertion order.
pub type Features = IndexMap<Value, f64>;
#[derive(Clone, Debug, Default)]
pub(crate) struct Node {
    pub(crate) feats: Vec<Features>, // by TypeId; an empty map is an absent type
    pub(crate) disc: Vec<f64>,       // discarded mass by TypeId
    pub(crate) succ: Option<Token>,
    // Typed state (crate::state): kind, exact attributes, edges, provenance, model-graph object.
    pub(crate) kind: crate::state::NodeKind,
    pub(crate) attrs: IndexMap<TypeId, qlm_alu::Value>,
    pub(crate) edges: Vec<crate::state::Edge>,
    /// Sorted by relation then insertion order. Each item names one original
    /// edge, including duplicates. Region remapping preserves its ordinal.
    pub(crate) outgoing: Vec<(TypeId, usize)>,
    /// One entry per incident edge, in insertion order, including repeats.
    pub(crate) incoming: crate::incoming::Incoming,
    pub(crate) prov: Option<crate::state::Provenance>,
    pub(crate) model: Option<crate::state::ModelRef>,
    /// A Form's canonical text, where no model-graph object names its word.
    pub(crate) surface: Option<Box<str>>,
}

impl Node {
    pub(crate) fn index_outgoing(&mut self) {
        self.outgoing.clear();
        self.outgoing
            .extend(self.edges.iter().enumerate().map(|(i, e)| (e.rel, i)));
        self.outgoing.sort_unstable();
    }

    pub(crate) fn unindex_edge(&mut self, relation: TypeId, source: crate::basics::NodeId) {
        self.incoming.change(relation, source, None);
    }

    pub(crate) fn get(&self, t: TypeId) -> Option<&Features> {
        self.feats.get(t as usize)
    }
    pub(crate) fn slot(&mut self, t: TypeId) -> &mut Features {
        let t = t as usize;
        if self.feats.len() <= t {
            self.feats.resize_with(t + 1, Features::new);
        }
        &mut self.feats[t]
    }
    pub(crate) fn disc(&self, t: TypeId) -> f64 {
        self.disc.get(t as usize).copied().unwrap_or(0.0)
    }
    pub(crate) fn set_disc(&mut self, t: TypeId, x: f64) {
        let t = t as usize;
        if self.disc.len() <= t {
            self.disc.resize(t + 1, 0.0);
        }
        self.disc[t] = x;
    }
}

/// Feature-type names, interned.
#[derive(Clone, Debug, Default)]
pub struct Types {
    // The mapping up to this id is shared by clones. A fresh suffix
    // extends the mapping without changing the meaning of any older id.
    pub(crate) prefixes: Vec<std::sync::Arc<()>>,
    names: Vec<String>,
    ids: HashMap<String, TypeId>,
}

impl Types {
    pub fn id(&mut self, name: &str) -> TypeId {
        if let Some(&i) = self.ids.get(name) {
            return i;
        }
        let i = self.names.len() as TypeId;
        self.prefixes.push(std::sync::Arc::new(()));
        self.names.push(name.to_string());
        self.ids.insert(name.to_string(), i);
        i
    }
    pub fn get(&self, name: &str) -> Option<TypeId> {
        self.ids.get(name).copied()
    }
    pub fn name(&self, id: TypeId) -> &str {
        &self.names[id as usize]
    }
    pub fn len(&self) -> usize {
        self.names.len()
    }
    pub(crate) fn truncate(&mut self, len: usize) {
        for name in self.names.drain(len..) {
            self.ids.remove(&name);
        }
        self.prefixes.truncate(len);
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }
}
