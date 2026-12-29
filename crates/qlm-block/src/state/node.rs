//! Node storage, and interned type names.

use crate::state::{Token, TypeId};

/// One node: a Token's word, or a typed node's kind, provenance and model-graph object. Its attributes, edges and
/// dense rows are held by [`crate::state`].
#[derive(Clone, Debug, Default)]
pub(in crate::state) struct Node {
    pub(in crate::state) word: Option<Token>,
    pub(in crate::state) kind: crate::state::NodeKind,
    pub(in crate::state) prov: Option<crate::state::Provenance>,
    pub(in crate::state) model: Option<crate::state::ModelRef>,
    /// A Form's canonical text, where no model-graph object names its word.
    pub(in crate::state) surface: Option<Box<str>>,
}

/// Type names, interned. Knotrail numbers them and tells whether a number still means the same name in a clone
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
    /// Whether every name of `names` is interned already or still has an id left, without interning any: a
    /// caller that names types only after a write it cannot undo checks first.
    pub fn room_for(&self, names: &[&str]) -> bool {
        let new: std::collections::BTreeSet<_> = names
            .iter()
            .filter(|name| self.get(name).is_none())
            .collect();
        self.len() + new.len() <= MAX_TYPES
    }
    pub(in crate::state) fn try_names<const N: usize>(
        &mut self,
        names: [&str; N],
    ) -> Result<[TypeId; N], crate::state::StateError> {
        let mut ids = [0; N];
        let start = self.len();
        for (slot, name) in ids.iter_mut().zip(names) {
            let Some(id) = self.try_id(name) else {
                self.truncate(start);
                return Err(crate::state::StateError::Budget("type names"));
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
    pub(in crate::state) fn truncate(&mut self, len: usize) {
        self.0.truncate(len);
    }
    /// What every id given so far means.
    pub(in crate::state) fn stamp(&self) -> knotrail::names::Stamp {
        self.0.stamp()
    }
    /// Whether every id the stamp covers means the same here.
    pub(in crate::state) fn is_known(&self, stamp: &knotrail::names::Stamp) -> bool {
        self.0.is_known(stamp)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}
