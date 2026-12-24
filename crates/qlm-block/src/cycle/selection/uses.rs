//! An ordered projection of the dependency row of a single consumer.
//! Each source is inspected once. The membership sets are only indexes:
//! execution still visits every directed occurrence, including repeats.
use super::{names, EligibilityError, Visit};
use crate::cycle::identity::IDENTITY_USE;
use qlm_wgraph::{basics::NodeId, Graph};
use std::collections::BTreeSet;

#[derive(Default)]
pub(in crate::cycle) struct Uses {
    rows: [Vec<NodeId>; names::DEPENDENCY.len()],
    derived: BTreeSet<NodeId>,
    uses: BTreeSet<NodeId>,
    pub(super) held: u64,
}
impl Uses {
    pub(super) fn project(
        g: &Graph,
        n: NodeId,
        held: u64,
        visit: &mut Visit<'_>,
    ) -> Result<Self, EligibilityError> {
        let mut row = Self::default();
        // The descent charged the node lookup, including an empty row.
        for (i, name) in names::DEPENDENCY.into_iter().enumerate() {
            let Some(rel) = g.types.get(name) else {
                continue;
            };
            let mut edges = g.relation_edges(n, rel);
            for _ in 0..edges.len() {
                let keep = match name {
                    names::DERIVED_FROM => Some(&mut row.derived),
                    IDENTITY_USE => Some(&mut row.uses),
                    _ => None,
                };
                row.held += 1 + u64::from(keep.is_some());
                visit(1, held + row.held)?;
                let d = edges.next().expect("exact typed length").dst;
                row.rows[i].push(d);
                if let Some(index) = keep {
                    index.insert(d);
                }
            }
        }
        Ok(row)
    }
    pub(super) fn row(&self, index: usize) -> &[NodeId] {
        &self.rows[index]
    }
    pub(in crate::cycle) fn consumes(&self, mention: NodeId) -> bool {
        self.derived.contains(&mention) || self.uses.contains(&mention)
    }
    pub(in crate::cycle) fn pinned(&self, pins: &BTreeSet<NodeId>) -> bool {
        !self.derived.is_disjoint(pins)
    }
}
