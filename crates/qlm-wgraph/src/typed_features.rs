//! Statistical features on typed nodes: how results, entities and quantities become reachable by learned
//! addressing.
//!
//! A token node's features (word, class, position, pass results) are written by the token passes. A typed node
//! carries no features until a mechanism writes them with [`Graph::set_features`], for example a result's said value
//! as a word feature. Typed features are indexed apart from token features:
//! - token prediction ([`Graph::run`], [`Graph::address_from`]) never reads them, so writing them leaves every token
//!   prediction unchanged;
//! - [`Graph::address_typed`] ([`LiftTyped`] under the common [`Address`] contract) scores typed nodes through a
//!   lift table exactly as token nodes are scored.
//!
//! Writes follow the typed-state rules: they need budgets, they are refused outside an open region, and a region's
//! commit or discard re-indexes or releases them.

use crate::address::Address;
use crate::basics::{NodeId, TypeId, Value};
use crate::node::Features;
use crate::state::{NodeKind, StateError};
use crate::{Graph, LiftTable};

impl Graph {
    /// Sets typed node `n`'s features of type `t` (replacing earlier ones of that type) and indexes them for
    /// [`Graph::address_typed`]. Weights must be finite and non-zero; values are distinct.
    pub fn set_features(
        &mut self,
        n: NodeId,
        t: TypeId,
        feats: &[(Value, f64)],
    ) -> Result<(), StateError> {
        self.scope()?;
        self.writable(n)?;
        if self.nodes[n].kind == NodeKind::Token {
            return Err(StateError::Malformed(
                "token features are written by the token passes",
            ));
        }
        if feats.iter().any(|&(_, w)| !w.is_finite() || w == 0.0) {
            return Err(StateError::Weight);
        }
        let mut f = Features::new();
        for &(v, w) in feats {
            if f.insert(v, w).is_some() {
                return Err(StateError::Malformed("a feature value given twice"));
            }
        }
        self.unindex_features(n, t);
        for &v in f.keys() {
            (self.state.typed_index.entry(t).or_default())
                .entry(v)
                .or_default()
                .insert(n);
        }
        *self.nodes[n].slot(t) = f;
        self.mark_write();
        Ok(())
    }

    /// Removes typed node `n`'s type-`t` features from the typed index.
    pub(crate) fn unindex_features(&mut self, n: NodeId, t: TypeId) {
        let Some(old) = self.nodes[n].get(t) else {
            return;
        };
        if let Some(idx) = self.state.typed_index.get_mut(&t) {
            for v in old.keys() {
                if let Some(set) = idx.get_mut(v) {
                    set.remove(&n);
                    if set.is_empty() {
                        idx.shift_remove(v);
                    }
                }
            }
        }
    }

    /// Indexes every typed feature of node `n` (a node a region commit has just placed).
    pub(crate) fn index_typed_features(&mut self, n: NodeId) {
        if self.nodes[n].kind == NodeKind::Token {
            return;
        }
        for t in 0..self.nodes[n].feats.len() {
            let keys: Vec<Value> = self.nodes[n].feats[t].keys().copied().collect();
            for v in keys {
                (self.state.typed_index.entry(t as TypeId).or_default())
                    .entry(v)
                    .or_default()
                    .insert(n);
            }
        }
    }

    /// Removes every typed feature of node `n` from the typed index.
    pub(crate) fn unindex_typed_features(&mut self, n: NodeId) {
        if self.nodes[n].kind == NodeKind::Token {
            return;
        }
        for t in 0..self.nodes[n].feats.len() {
            self.unindex_features(n, t as TypeId);
        }
    }
}

/// Statistical addressing of typed nodes ([`Graph::address_typed`]) under the common contract.
pub struct LiftTyped<'a> {
    pub q: TypeId,
    pub k: TypeId,
    pub table: &'a LiftTable,
}

impl Address for LiftTyped<'_> {
    fn address(
        &self,
        g: &mut Graph,
        from: NodeId,
    ) -> Result<Vec<(NodeId, f64)>, crate::StateError> {
        crate::address::checked_scores(g.address_typed(from, self.q, self.k, self.table))
    }
}
