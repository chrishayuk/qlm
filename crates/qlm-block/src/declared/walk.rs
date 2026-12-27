//! The one walker of declared paths: from a set of nodes, each step's relation in the way and as many times as the
//! step says. It has no branch for a relation, a node kind or a feature.
use super::path::{Step, Times, Way};
use crate::occurrence::ReadError;
use qlm_wgraph::basics::{NodeId, TypeId};
use qlm_wgraph::Graph;
use std::collections::BTreeSet;

const OVER: &str = "a declared path follows more edges than its budget";

/// How many edges one evaluation may still follow.
pub(super) struct Budget(pub usize);

impl Budget {
    fn spend(&mut self) -> Result<(), ReadError> {
        self.0 = self.0.checked_sub(1).ok_or(OVER)?;
        Ok(())
    }
}

/// The nodes one edge of the relation leads to from `node`, each charged.
fn next(
    g: &Graph,
    node: NodeId,
    relation: TypeId,
    way: Way,
    budget: &mut Budget,
    mut reach: impl FnMut(NodeId),
) -> Result<(), ReadError> {
    let mut one = |to: NodeId| budget.spend().map(|()| reach(to));
    match way {
        Way::Out => (g.relation_edges(node, relation)).try_for_each(|e| one(e.dst)),
        Way::In => g.incoming_sources(node, relation).try_for_each(one),
    }
}

/// The nodes the steps reach from `from`, in node order. A relation nothing has written leads nowhere (the frame
/// refuses such a name before any walk, where the document has Tokens).
pub(super) fn reach(
    g: &Graph,
    from: BTreeSet<NodeId>,
    steps: &[Step],
    budget: &mut Budget,
) -> Result<BTreeSet<NodeId>, ReadError> {
    let mut at = from;
    for step in steps {
        let Some(relation) = g.types.get(&step.relation) else {
            return Ok(BTreeSet::new());
        };
        let mut reached = BTreeSet::new();
        let mut frontier: Vec<NodeId> = at.into_iter().collect();
        while !frontier.is_empty() {
            let mut found = vec![];
            for node in frontier {
                next(g, node, relation, step.way, budget, |to| {
                    if reached.insert(to) {
                        found.push(to);
                    }
                })?;
            }
            // one edge each, or on from what was newly reached until nothing is
            frontier = match step.times {
                Times::Once => vec![],
                Times::Any => found,
            };
        }
        at = reached;
    }
    Ok(at)
}
