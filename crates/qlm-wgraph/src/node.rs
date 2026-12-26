//! Node storage: sparse weighted features by type, and interned feature-type names.

use crate::basics::{Token, TypeId, Value};
use indexmap::IndexMap;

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
    /// In insertion order, indexed by relation, duplicates included.
    pub(crate) edges: knotrail::outgoing::Outgoing<crate::state::Edge>,
    /// One entry per incident edge, in insertion order, including repeats.
    pub(crate) incoming: crate::Incoming,
    pub(crate) prov: Option<crate::state::Provenance>,
    pub(crate) model: Option<crate::state::ModelRef>,
    /// A Form's canonical text, where no model-graph object names its word.
    pub(crate) surface: Option<Box<str>>,
}

impl Node {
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

/// Feature-type names, interned. Knotrail numbers them and tells whether a number still means the same name in a clone
/// or after a rollback. The width of an id is this graph's.
#[derive(Clone, Debug, Default)]
pub struct Types(knotrail::names::Names);

/// How many names [`TypeId`] can tell apart.
const MAX_TYPES: usize = TypeId::MAX as usize + 1;

impl Types {
    /// The id of a name, which is a new one if the name is new. Panics when every id is taken: a wrapped id would
    /// give a new name an old one's meaning. [`Self::try_id`] refuses instead.
    pub fn id(&mut self, name: &str) -> TypeId {
        self.try_id(name).expect("no type id is left for this name")
    }
    /// [`Self::id`], or None when the name is new and every id is taken.
    pub fn try_id(&mut self, name: &str) -> Option<TypeId> {
        if self.get(name).is_none() && self.len() >= MAX_TYPES {
            return None;
        }
        Some(self.0.number(name) as TypeId)
    }
    /// Intern query and key together, preserving the old namespace on refusal.
    pub fn try_pair(&mut self, q: &str, k: &str) -> Result<(TypeId, TypeId), crate::StateError> {
        self.try_names([q, k]).map(|[a, b]| (a, b))
    }
    pub(crate) fn try_names<const N: usize>(
        &mut self,
        names: [&str; N],
    ) -> Result<[TypeId; N], crate::StateError> {
        let mut ids = [0; N];
        let start = self.len();
        for (slot, name) in ids.iter_mut().zip(names) {
            let Some(id) = self.try_id(name) else {
                self.truncate(start);
                return Err(crate::StateError::Budget("type names"));
            };
            *slot = id;
        }
        Ok(ids)
    }
    pub fn get(&self, name: &str) -> Option<TypeId> {
        self.0.get(name).map(|i| i as TypeId)
    }
    pub fn name(&self, id: TypeId) -> &str {
        self.0.name(id as usize).expect("an interned type")
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub(crate) fn truncate(&mut self, len: usize) {
        self.0.truncate(len);
    }
    /// What every id given so far means.
    pub(crate) fn stamp(&self) -> knotrail::names::Stamp {
        self.0.stamp()
    }
    /// Whether every id the stamp covers means the same here.
    pub(crate) fn is_known(&self, stamp: &knotrail::names::Stamp) -> bool {
        self.0.is_known(stamp)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}
