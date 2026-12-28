//! **A path**: from a node, follow named relations in order. The relation names are data, so any writer of such
//! edges is read the same way. A relation not declared on the graph has no edges: nothing is reached. One walk
//! ([`advance`]) serves both readings:
//! - **weighted** ([`WeightedPath`]): multiply the weights of the edges taken. A reached node contributes once,
//!   and convergent routes must agree on its weight;
//! - **unweighted** ([`reached`]): the nodes reached, each once, whatever the edges weigh. Its steps also say
//!   which way an edge is followed and whether once or repeatedly, within a bound the caller gives.
use crate::basics::{NodeId, TypeId};
use crate::policies::ReadAddress;
use crate::{Address, Edge, Graph, StateError};
use knotrail::walk::{self, Order};
use std::collections::{BTreeMap, BTreeSet};

/// The way a relation's edges are followed. Direction is part of the relationship.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    /// From an edge's source to its target.
    Out,
    /// From its target to its source.
    In,
}

/// How many edges of the relation a step follows from each node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Times {
    Once,
    /// One or more: every node the relation leads to, however far. Needs a bound.
    Any,
}

/// One relation followed one way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step<'a> {
    pub relation: &'a str,
    pub way: Way,
    pub times: Times,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightedPath {
    /// The relations followed, in order, each from source to target and once (none: the start itself, with
    /// weight 1).
    pub relations: Vec<String>,
}

/// Complete support for one successful walk. No prefix escapes on failure.
#[derive(Debug, PartialEq)]
pub struct PathTrace {
    pub scores: Vec<(NodeId, f64)>,
    pub links: Vec<Support>,
}

type Support = (usize, NodeId, Edge);

const LINKS: &str = "weighted path links";
const REACHED: &str = "path links";
const AGAINST: &str = "a weighted step against its edges";
const UNBOUNDED: &str = "a repeated step needs a bound";
const DUPLICATE: &str = "duplicate weighted edge";
const CONFLICT: &str = "conflicting weights for one endpoint";

/// What a walk multiplies, may spend and keeps.
struct Walk<'w> {
    /// Whether edge weights are multiplied and checked; otherwise every edge counts as 1.
    weighed: bool,
    /// The edges it may still follow, when bounded.
    links: Option<&'w mut usize>,
    /// The name of that bound.
    bound: &'static str,
    record: Option<&'w mut Vec<Support>>,
}

impl Walk<'_> {
    fn spend(&mut self) -> Result<(), StateError> {
        match self.links.as_deref_mut() {
            Some(left) => {
                *left = left.checked_sub(1).ok_or(StateError::Budget(self.bound))?;
                Ok(())
            }
            None => Ok(()),
        }
    }
}

/// Each edge of the relation at `node` in the step's way, as the node it leads to and the edge as written. An
/// unweighted walk against the edges reads the reverse index alone, and the edge it reports weighs 1. No weighted
/// walk goes against its edges yet, so that is refused and not written.
fn each_edge(
    g: &Graph,
    node: NodeId,
    relation: TypeId,
    way: Way,
    weighed: bool,
    mut visit: impl FnMut(NodeId, Edge) -> Result<bool, StateError>,
) -> Result<(), StateError> {
    let plain = |dst| Edge {
        rel: relation,
        dst,
        weight: 1.0,
        qualifier: None,
    };
    // `visit` says whether to go on to the next edge
    match way {
        Way::Out => {
            for e in g.relation_edges(node, relation) {
                if !visit(e.dst, *e)? {
                    break;
                }
            }
        }
        Way::In if !weighed => {
            for source in g.incoming_sources(node, relation) {
                if !visit(source, plain(node))? {
                    break;
                }
            }
        }
        Way::In => return Err(StateError::Malformed(AGAINST)),
    }
    Ok(())
}

/// One step from every node of `at`: the nodes reached with their weights, by node. A node is reached once;
/// routes that give it different weights refuse the walk, and so does the same edge written twice.
/// `enough`: stop once that many nodes are reached (none: go on to the end).
fn advance(
    g: &Graph,
    at: &BTreeMap<NodeId, f64>,
    depth: usize,
    step: Step<'_>,
    held: &mut Walk<'_>,
    enough: Option<usize>,
) -> Result<BTreeMap<NodeId, f64>, StateError> {
    let Some(relation) = g.types.get(step.relation) else {
        return Ok(BTreeMap::new());
    };
    if step.times == Times::Any && held.links.is_none() {
        return Err(StateError::Budget(UNBOUNDED));
    }
    let mut next = BTreeMap::new();
    // from one node with its weight: the nodes newly reached
    let mut expand = |node: NodeId, weight: f64, next: &mut BTreeMap<NodeId, f64>| {
        let (mut seen, mut found) = (BTreeSet::new(), vec![]);
        each_edge(g, node, relation, step.way, held.weighed, |to, edge| {
            if held.weighed && !seen.insert((to, edge.qualifier)) {
                return Err(StateError::Malformed(DUPLICATE));
            }
            // unweighted, every edge counts as 1 whatever is written on it
            let by = if held.weighed { edge.weight } else { 1.0 };
            let score: f64 = weight * by;
            if by < 0. || !score.is_finite() {
                return Err(StateError::Weight);
            }
            // an edge that is refused is not charged: the refusal says what is wrong with the graph
            held.spend()?;
            if let Some(links) = held.record.as_deref_mut() {
                links.push((depth, node, edge));
            }
            // No policy here can assign different odds to the same
            // evidence. Never choose one route by insertion order.
            match next.insert(to, score) {
                Some(old) if old != score => return Err(StateError::Malformed(CONFLICT)),
                Some(_) => {}
                None => found.push(to),
            }
            // a caller that has enough nodes needs no further edge
            Ok(enough.is_none_or(|n| next.len() < n))
        })?;
        Ok::<_, StateError>(found)
    };
    let full = |next: &BTreeMap<NodeId, f64>| enough.is_some_and(|n| next.len() >= n);
    match step.times {
        // heaviest first, then by node: the order the trace records its links in
        Times::Once => {
            for (node, weight) in ranked(at) {
                if full(&next) {
                    break;
                }
                expand(node, weight, &mut next)?;
            }
        }
        // each node is gone on from once: a start by its own weight, any other by the weight it was reached with
        Times::Any => {
            let roots = at.keys().copied();
            walk::walk(
                Order::Breadth,
                roots,
                |_| Ok(()),
                |node| {
                    if full(&next) {
                        return Ok(walk::Step::Done(()));
                    }
                    let weight = at.get(&node).or(next.get(&node)).copied();
                    let weight = weight.ok_or(StateError::NoNode(node))?;
                    let found = expand(node, weight, &mut next)?;
                    Ok::<_, StateError>(walk::Step::<_, ()>::Into(found))
                },
            )?;
            // a start reached again must be reached with the weight it was gone on from by
            if at
                .iter()
                .any(|(n, w)| next.get(n).is_some_and(|again| again != w))
            {
                return Err(StateError::Malformed(CONFLICT));
            }
        }
    }
    Ok(next)
}

/// The reached nodes from the heaviest down, equal weights by node.
fn ranked(at: &BTreeMap<NodeId, f64>) -> Vec<(NodeId, f64)> {
    let mut at: Vec<_> = at.iter().map(|(&node, &weight)| (node, weight)).collect();
    at.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    at
}

/// The nodes the steps reach from `from`, each once, whatever the edges weigh. At most `links` edges are
/// followed, and what is left of it is the caller's to spend again.
pub fn reached<'a>(
    g: &Graph,
    from: impl IntoIterator<Item = NodeId>,
    steps: impl IntoIterator<Item = Step<'a>>,
    links: &mut usize,
) -> Result<BTreeSet<NodeId>, StateError> {
    reached_within(g, from, steps, links, None)
}

/// The same walk for a caller that tells apart no more than `enough` nodes: the last step stops once it has
/// reached that many, and the nodes found so far are returned. Fewer than `enough` is every node the steps reach,
/// exactly as [`reached`] gives them; otherwise it is `enough` or more of them, and the edges beyond are never
/// followed, so never spent. Every step before the last is walked to its end: what it reaches decides where the
/// last one starts.
pub fn reached_enough<'a>(
    g: &Graph,
    from: impl IntoIterator<Item = NodeId>,
    steps: impl IntoIterator<Item = Step<'a>>,
    links: &mut usize,
    enough: usize,
) -> Result<BTreeSet<NodeId>, StateError> {
    reached_within(g, from, steps, links, Some(enough))
}

fn reached_within<'a>(
    g: &Graph,
    from: impl IntoIterator<Item = NodeId>,
    steps: impl IntoIterator<Item = Step<'a>>,
    links: &mut usize,
    enough: Option<usize>,
) -> Result<BTreeSet<NodeId>, StateError> {
    let mut held = Walk {
        weighed: false,
        links: Some(links),
        bound: REACHED,
        record: None,
    };
    let steps: Vec<Step<'a>> = steps.into_iter().collect();
    let last = steps.len().checked_sub(1);
    let mut at: BTreeMap<NodeId, f64> = from.into_iter().map(|node| (node, 1.0)).collect();
    for (depth, step) in steps.into_iter().enumerate() {
        let stop = enough.filter(|_| Some(depth) == last);
        at = advance(g, &at, depth, step, &mut held, stop)?;
    }
    Ok(at.into_keys().collect())
}

impl WeightedPath {
    pub fn new(relations: &[&str]) -> Self {
        WeightedPath {
            relations: relations.iter().map(|r| r.to_string()).collect(),
        }
    }

    /// Retain at most max_links directed edges across all layers. Each
    /// frontier has at most one entry per node. At a layer each source
    /// is expanded once, bounded by the graph's outgoing edge budget.
    pub fn trace(
        &self,
        g: &Graph,
        from: NodeId,
        max_links: usize,
    ) -> Result<PathTrace, StateError> {
        let (mut links, mut left) = (vec![], max_links);
        let scores = self.walk(g, from, Some((&mut links, &mut left)))?;
        Ok(PathTrace { scores, links })
    }

    fn walk(
        &self,
        g: &Graph,
        from: NodeId,
        record: Option<(&mut Vec<Support>, &mut usize)>,
    ) -> Result<Vec<(NodeId, f64)>, StateError> {
        if g.kind(from).is_none() {
            return Err(StateError::NoNode(from));
        }
        let (record, links) = record.unzip();
        let mut held = Walk {
            weighed: true,
            links,
            bound: LINKS,
            record,
        };
        let mut at = BTreeMap::from([(from, 1.0)]);
        for (depth, relation) in self.relations.iter().enumerate() {
            let step = Step {
                relation,
                way: Way::Out,
                times: Times::Once,
            };
            at = advance(g, &at, depth, step, &mut held, None)?;
        }
        Ok(ranked(&at))
    }
}
impl ReadAddress for WeightedPath {
    fn scores(&self, g: &Graph, from: NodeId) -> Result<Vec<(NodeId, f64)>, StateError> {
        self.walk(g, from, None)
    }
}

impl Address for WeightedPath {
    fn address(&self, g: &mut Graph, from: NodeId) -> Result<Vec<(NodeId, f64)>, StateError> {
        self.scores(g, from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Mode, NodeKind, Predict, Provenance, StateBudgets};
    use std::collections::BTreeSet;

    fn graph() -> (Graph, Vec<NodeId>) {
        let mut g = Graph::new(&[], vec![], vec![0; 4], 3, true, Predict::Final);
        g.set_state_budgets(StateBudgets {
            max_nodes: 16,
            max_edges: 8,
            max_dense_values: 0,
        });
        (0..3).for_each(|w| g.add(w));
        let t = g.token_nodes().to_vec();
        let prov = Provenance {
            mode: Mode::Statistical,
            by: None,
            op: String::new(),
        };
        let a = g.add_node(NodeKind::Clause, prov.clone()).unwrap();
        let b = g.add_node(NodeKind::Clause, prov).unwrap();
        let (sel, mem) = (g.types.id("sel"), g.types.id("mem"));
        g.add_edge(t[2], sel, a, 0.75).unwrap();
        g.add_edge(t[2], sel, b, 0.25).unwrap();
        g.add_edge(a, mem, t[0], 1.0).unwrap();
        g.add_edge(a, mem, t[1], 1.0).unwrap();
        g.add_edge(b, mem, t[1], 1.0).unwrap();
        (g, vec![t[0], t[1], t[2], a, b])
    }

    #[test]
    fn a_shared_endpoint_keeps_its_witnesses_and_contributes_once() {
        let (mut g, n) = graph();
        assert_eq!(
            WeightedPath::new(&["sel"]).scores(&g, n[2]).unwrap(),
            [(n[3], 0.75), (n[4], 0.25)]
        );
        let path = WeightedPath::new(&["sel", "mem"]);
        // Previously 0.75+0.25 silently turned this into a score of 1.
        assert!(matches!(
            path.scores(&g, n[2]),
            Err(StateError::Malformed(_))
        ));
        let mem = g.types.id("mem");
        g.remove_edges(n[4], mem).unwrap();
        g.add_edge(n[4], mem, n[1], 3.).unwrap();
        let trace = path.trace(&g, n[2], 5).unwrap();
        let got = trace.scores;
        let links: Vec<_> = trace
            .links
            .iter()
            .map(|(d, src, e)| (*d, *src, e.dst))
            .collect();
        assert_eq!(got, [(n[0], 0.75), (n[1], 0.75)]);
        assert_eq!(links.len(), 5);
        assert!(links.contains(&(1, n[3], n[1])) && links.contains(&(1, n[4], n[1])));
        g.remove_edges(n[4], mem).unwrap();
        assert_eq!(path.scores(&g, n[2]).unwrap(), got);
        assert_eq!(
            WeightedPath::new(&[]).scores(&g, n[2]).unwrap(),
            [(n[2], 1.0)]
        );
    }

    #[test]
    fn an_undeclared_relation_or_a_node_without_edges_reaches_nothing() {
        let (g, n) = graph();
        assert!(WeightedPath::new(&["absent"])
            .scores(&g, n[2])
            .unwrap()
            .is_empty());
        assert!(WeightedPath::new(&["sel"])
            .scores(&g, n[0])
            .unwrap()
            .is_empty());
    }

    fn step(relation: &str, way: Way, times: Times) -> Step<'_> {
        Step {
            relation,
            way,
            times,
        }
    }

    /// Unweighted: the same edges whatever they weigh, both ways, each node once.
    #[test]
    fn an_unweighted_walk_follows_edges_both_ways_and_reaches_each_node_once() {
        let (mut g, n) = graph();
        let nodes = |found: BTreeSet<NodeId>| found.into_iter().collect::<Vec<_>>();
        let once = |relation, way| step(relation, way, Times::Once);
        let walk = |g: &Graph, from: NodeId, steps: &[Step<'_>]| {
            let mut links = 16;
            let found = reached(g, [from], steps.iter().copied(), &mut links);
            (found.map(nodes), 16 - links)
        };
        // the weighted walk refuses this diamond (0.75 and 0.25 meet at one Token); unweighted, the Token is
        // reached once along five edges
        let down = [once("sel", Way::Out), once("mem", Way::Out)];
        assert_eq!(walk(&g, n[2], &down), (Ok(vec![n[0], n[1]]), 5));
        // against the edges: the nodes that hold a Token, then what selects them
        let up = [once("mem", Way::In), once("sel", Way::In)];
        assert_eq!(walk(&g, n[1], &up), (Ok(vec![n[2]]), 4));
        assert_eq!(walk(&g, n[1], &up[..1]), (Ok(vec![n[3], n[4]]), 2));
        // the same relation the other way is another fact
        assert_eq!(walk(&g, n[1], &[once("mem", Way::Out)]), (Ok(vec![]), 0));
        // an edge written twice, or with a weight no weighted walk would take, is still one node reached
        let sel = g.types.id("sel");
        g.add_edge(n[2], sel, n[3], -1.0).unwrap();
        assert_eq!(walk(&g, n[2], &down[..1]), (Ok(vec![n[3], n[4]]), 3));
        // a relation nothing has written leads nowhere, and several starts are one set
        assert_eq!(walk(&g, n[2], &[once("absent", Way::Out)]).0, Ok(vec![]));
        let mut links = 16;
        let both = reached(&g, [n[3], n[4], n[3]], [once("mem", Way::Out)], &mut links);
        assert_eq!(both.map(nodes), Ok(vec![n[0], n[1]]));
    }

    #[test]
    fn a_repeated_step_reaches_everything_once_within_its_bound() {
        let (mut g, n) = graph();
        let next = g.types.id("next");
        for pair in [[0, 1], [1, 2]] {
            g.add_edge(n[pair[0]], next, n[pair[1]], 0.5).unwrap();
        }
        let walk = |g: &Graph, from: NodeId, way, bound: usize| {
            let mut links = bound;
            let found = reached(g, [from], [step("next", way, Times::Any)], &mut links);
            (
                found.map(|f| f.into_iter().collect::<Vec<_>>()),
                bound - links,
            )
        };
        // one or more steps: the start is not reached by standing still
        assert_eq!(walk(&g, n[0], Way::Out, 8), (Ok(vec![n[1], n[2]]), 2));
        assert_eq!(walk(&g, n[2], Way::In, 8), (Ok(vec![n[0], n[1]]), 2));
        assert_eq!(walk(&g, n[2], Way::Out, 8), (Ok(vec![]), 0));
        // exactly enough, and one short
        assert_eq!(walk(&g, n[0], Way::Out, 2).0, Ok(vec![n[1], n[2]]));
        assert_eq!(
            walk(&g, n[0], Way::Out, 1).0,
            Err(StateError::Budget("path links"))
        );
        // a cycle ends: each node is gone on from once, and the start is reached by going round
        g.add_edge(n[2], next, n[0], 0.5).unwrap();
        assert_eq!(walk(&g, n[0], Way::Out, 8), (Ok(vec![n[0], n[1], n[2]]), 3));
        // a second route to a node is followed and reaches it no second time
        g.add_edge(n[0], next, n[2], 0.5).unwrap();
        assert_eq!(walk(&g, n[0], Way::Out, 8), (Ok(vec![n[0], n[1], n[2]]), 4));
    }

    /// A caller that tells apart no more than so many nodes: the last step stops once it has reached them, and
    /// spends nothing beyond; fewer is everything, as the whole walk gives it.
    #[test]
    fn a_walk_that_has_reached_enough_stops() {
        let (mut g, n) = graph();
        g.set_state_budgets(StateBudgets {
            max_nodes: 16,
            max_edges: 16,
            max_dense_values: 0,
        });
        let next = g.types.id("next");
        for pair in [[0, 1], [1, 2], [2, 3], [3, 4]] {
            g.add_edge(n[pair[0]], next, n[pair[1]], 1.0).unwrap();
        }
        let chain = [step("next", Way::Out, Times::Any)];
        let walk = |g: &Graph, steps: &[Step<'_>], enough: Option<usize>| {
            let mut links = 8;
            let found = match enough {
                Some(e) => reached_enough(g, [n[0]], steps.iter().copied(), &mut links, e),
                None => reached(g, [n[0]], steps.iter().copied(), &mut links),
            };
            (found.unwrap().len(), 8 - links)
        };
        assert_eq!(walk(&g, &chain, None), (4, 4));
        assert_eq!(walk(&g, &chain, Some(2)), (2, 2));
        assert_eq!(walk(&g, &chain, Some(0)), (0, 0));
        // more than there are: the whole walk
        assert_eq!(walk(&g, &chain, Some(9)), (4, 4));
        // within its bound though the whole walk is not
        let mut links = 2;
        assert!(reached(&g, [n[0]], chain, &mut links).is_err());
        let mut links = 2;
        assert_eq!(
            reached_enough(&g, [n[0]], chain, &mut links, 2).map(|f| f.len()),
            Ok(2)
        );
        // a step before the last is walked to its end: one edge to n[1], then the last from there
        let once = step("next", Way::Out, Times::Once);
        assert_eq!(walk(&g, &[once, chain[0]], Some(1)), (1, 2));
        // once from several nodes: it stops between them, heaviest first then by node
        let mut links = 8;
        let two = reached(&g, [n[0], n[1]], [once], &mut links).unwrap();
        let mut links = 8;
        let first = reached_enough(&g, [n[0], n[1]], [once], &mut links, 1).unwrap();
        assert_eq!(
            (two.len(), first.into_iter().collect::<Vec<_>>(), 8 - links),
            (2, vec![n[1]], 1)
        );
    }

    /// What the walk before the shared step did, kept: nodes are gone on from heaviest first, which is the order
    /// of the trace's links and of the scores; and an edge the walk refuses is refused before it is charged.
    #[test]
    fn the_trace_goes_on_from_the_heaviest_node_and_refuses_before_it_charges() {
        let (mut g, n) = graph();
        let (sel, mem) = (g.types.id("sel"), g.types.id("mem"));
        for node in [n[2], n[3], n[4]] {
            g.remove_edges(node, sel).unwrap();
            g.remove_edges(node, mem).unwrap();
        }
        // the lighter arm has the lower node id
        g.add_edge(n[2], sel, n[3], 0.25).unwrap();
        g.add_edge(n[2], sel, n[4], 0.75).unwrap();
        g.add_edge(n[3], mem, n[0], 1.0).unwrap();
        g.add_edge(n[4], mem, n[1], 1.0).unwrap();
        let path = WeightedPath::new(&["sel", "mem"]);
        let trace = path.trace(&g, n[2], 4).unwrap();
        assert_eq!(trace.scores, [(n[1], 0.75), (n[0], 0.25)]);
        let second: Vec<_> = trace.links.iter().filter(|l| l.0 == 1).collect();
        assert_eq!(
            second.iter().map(|l| (l.1, l.2.dst)).collect::<Vec<_>>(),
            [(n[4], n[1]), (n[3], n[0])]
        );
        assert_eq!(path.scores(&g, n[2]).unwrap(), trace.scores);
        // the same edge written twice, with room for one link only: the graph is malformed, not over its bound
        g.add_edge(n[2], sel, n[3], 0.25).unwrap();
        let one = WeightedPath::new(&["sel"]);
        assert_eq!(
            one.trace(&g, n[2], 2),
            Err(StateError::Malformed("duplicate weighted edge"))
        );
    }

    #[test]
    fn a_negative_weight_is_refused() {
        let (mut g, n) = graph();
        let sel = g.types.id("sel");
        g.add_edge(n[1], sel, n[3], -1.0).unwrap();
        assert_eq!(
            WeightedPath::new(&["sel"]).scores(&g, n[1]),
            Err(StateError::Weight)
        );
    }
    #[test]
    fn a_dependency_cannot_be_retyped_or_forged_by_relabeling() {
        use crate::occurrence::{DETACHED, FORM};
        let (mut g, n) = graph();
        let form = g.types.id(FORM);
        let detached = g.types.id(DETACHED);
        let free = g.types.id("free");
        let dst = g
            .add_node(
                NodeKind::Form,
                Provenance {
                    mode: Mode::Observed,
                    by: None,
                    op: "test".into(),
                },
            )
            .unwrap();
        g.add_edge(n[0], form, dst, 1.).unwrap();
        for name in ["derived_from", "version_of", "identity.use"] {
            let mut g = g.clone();
            let pin = g.types.id(name);
            g.add_edge(n[1], pin, dst, 1.).unwrap();
            let before = g.clone();
            for (src, old, new) in [(n[1], pin, free), (n[1], pin, form), (n[0], form, pin)] {
                assert!(g.relabel_edge(src, old, new).is_err());
                assert_eq!(g.first_difference(&before, &|_| false), None);
                assert_eq!(g.mutation_revision(), before.mutation_revision());
            }
        }
        let before = g.clone();
        g.relabel_edge(n[0], form, detached).unwrap();
        g.relabel_edge(n[0], detached, form).unwrap();
        assert_eq!(g.first_difference(&before, &|_| false), None);
    }

    #[test]
    fn relabel_preserves_both_orders_and_refuses_ambiguous_edges() {
        let (mut g, n) = graph();
        use crate::occurrence::{DETACHED, FORM};
        let form = g.types.id(FORM);
        let detached = g.types.id(DETACHED);
        let dst = g
            .add_node(
                NodeKind::Form,
                Provenance {
                    mode: Mode::Observed,
                    by: None,
                    op: "test".into(),
                },
            )
            .unwrap();
        assert!(g.relabel_edge(n[0], form, detached).is_err());
        g.add_edge(n[0], form, dst, 1.).unwrap();
        g.add_edge(n[2], form, dst, 1.).unwrap();
        let before = g.clone();
        g.relabel_edge(n[0], form, detached).unwrap();
        assert_eq!(g.incoming(dst, form), [n[2]]);
        assert_eq!(g.incoming(dst, detached), [n[0]]);
        g.relabel_edge(n[0], detached, form).unwrap();
        assert_eq!(g.first_difference(&before, &|_| false), None);
        assert_eq!(g.incoming(dst, form), [n[0], n[2]]);
        for extra in [form, detached] {
            let mut bad = g.clone();
            bad.add_edge(n[0], extra, dst, 1.).unwrap();
            let snapshot = bad.clone();
            assert!(bad.relabel_edge(n[0], form, detached).is_err());
            assert_eq!(bad.first_difference(&snapshot, &|_| false), None);
            assert_eq!(bad.mutation_revision(), snapshot.mutation_revision());
        }
    }

    #[test]
    fn repeated_edge_refuses_instead_of_multiplying_support() {
        let (mut g, n) = graph();
        let rel = g.types.id("selects");
        let path = WeightedPath::new(&["selects"]);
        g.add_edge(n[0], rel, n[1], 0.5).unwrap();
        assert_eq!(path.scores(&g, n[0]).unwrap(), vec![(n[1], 0.5)]);
        g.add_edge(n[0], rel, n[1], 0.5).unwrap();
        assert!(matches!(
            path.scores(&g, n[0]),
            Err(StateError::Malformed(_))
        ));
    }

    #[test]
    fn qualified_roles_are_distinct_but_retries_are_refused() {
        let (mut g, n) = graph();
        let rel = g.types.id("role");
        let left = Some(g.types.id("left"));
        let right = Some(g.types.id("right"));
        let path = WeightedPath::new(&["role"]);
        for role in [left, right] {
            g.add_qualified_edge(n[0], rel, n[1], 0.5, role).unwrap();
        }
        let trace = path.trace(&g, n[0], 2).unwrap();
        assert_eq!(trace.scores, [(n[1], 0.5)]);
        assert_eq!(
            trace
                .links
                .iter()
                .map(|x| x.2.qualifier)
                .collect::<Vec<_>>(),
            [left, right]
        );
        g.add_qualified_edge(n[0], rel, n[1], 0.5, left).unwrap();
        assert_eq!(
            path.trace(&g, n[0], 3),
            Err(StateError::Malformed("duplicate weighted edge"))
        );
        assert_eq!(
            path.trace(&g, usize::MAX, 3),
            Err(StateError::NoNode(usize::MAX))
        );
    }

    #[test]
    fn a_diamond_shares_its_suffix_or_refuses_the_entire_walk() {
        for reverse in [false, true] {
            let (mut g, n) = graph();
            let (sel, mem, end) = (g.types.id("sel"), g.types.id("mem"), g.types.id("end"));
            g.remove_edges(n[2], sel).unwrap();
            let mut arms = [n[3], n[4]];
            if reverse {
                arms.reverse();
            }
            for a in arms {
                g.add_edge(n[2], sel, a, 0.5).unwrap();
            }
            g.add_edge(n[1], end, n[0], 0.25).unwrap();
            let p = WeightedPath::new(&["sel", "mem", "end"]);
            let t = p.trace(&g, n[2], 6).unwrap();
            assert_eq!(t.scores, [(n[0], 0.125)]);
            assert_eq!(t.links.len(), 6);
            assert_eq!(t.links.iter().filter(|x| x.0 == 2).count(), 1);
            assert_eq!(
                p.trace(&g, n[2], 5),
                Err(StateError::Budget("weighted path links"))
            );
            g.remove_edges(arms[0], mem).unwrap();
            g.add_edge(arms[0], mem, n[1], 2.).unwrap();
            assert_eq!(
                p.trace(&g, n[2], 6),
                Err(StateError::Malformed(
                    "conflicting weights for one endpoint"
                ))
            );
        }
    }
}
