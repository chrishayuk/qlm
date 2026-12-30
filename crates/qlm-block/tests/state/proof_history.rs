//! Remembered proofs against two plain checks that use the whole graph: whether everything that a group rested on is
//! still as it was, and whether any edit since then concerned it. Histories mix direct edits, refused edits, panics,
//! nested regions, node ids that are given again and forks.
use qlm_alu::Value;
use qlm_block::reads::walk::NumberedRows;
use qlm_block::state::{
    Graph, Mode, NodeKind, Provenance, Region, StateBudgets, StateError, Watched, WriteWork,
};
use qlm_block::state::{NodeId, TypeId};
use std::collections::{BTreeMap, BTreeSet};
use std::panic::{catch_unwind, AssertUnwindSafe};

struct Proof;
/// Two watched relations, the watched reverse relation and one that nobody watches. As attributes, only the first is
/// watched.
const NAMES: [&str; 4] = ["a", "b", "before", "other"];
const REVERSE: &str = "before";
const WATCH: Watched = Watched {
    edges: &["a", "b"],
    reverse: REVERSE,
    attributes: &["a"],
};
const BUDGETS: StateBudgets = StateBudgets {
    max_nodes: 4096,
    max_edges: 4096,
    max_dense_values: 0,
};

struct Random(u64);
impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 = (self.0.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
        (self.0 >> 33) as usize % n
    }
}
fn event() -> Provenance {
    Provenance {
        mode: Mode::Observed,
        by: None,
        op: "history".into(),
    }
}
/// Every edge of the graph with its slot, read from the outgoing rows alone.
fn edges(g: &Graph) -> Vec<(NodeId, usize, String, NodeId, u64)> {
    let row = |n| {
        let row = g.outgoing(n).as_slice().iter().enumerate();
        row.map(move |(i, e)| {
            let name = g.types.name(e.rel).to_string();
            (n, i, name, e.dst, e.weight.to_bits())
        })
    };
    (0..g.len()).flat_map(row).collect()
}
/// All that a group rested on.
type Seen = (
    Vec<(NodeId, &'static str, Option<Value>)>,
    Vec<(NodeId, usize, String, NodeId, u64)>,
);
#[derive(Clone)]
struct Group {
    roots: BTreeMap<NodeId, Option<&'static str>>,
    inputs: BTreeSet<NodeId>,
    seen: Seen,
}
impl Group {
    fn look(&self, g: &Graph) -> Seen {
        let nodes: BTreeSet<_> = self.roots.keys().chain(&self.inputs).copied().collect();
        let attrs = nodes.iter().flat_map(|&n| {
            let of = move |name: &str| g.types.get(name).and_then(|t| g.attr(n, t)).cloned();
            (WATCH.attributes.iter()).map(move |&name| (n, name, of(name)))
        });
        let mut found = edges(g);
        found.retain(|(from, _, name, to, _)| {
            self.roots.get(from).is_some_and(Option::is_some)
                || (WATCH.edges.contains(&name.as_str()) && nodes.contains(from))
                || (name == REVERSE && self.inputs.contains(to))
        });
        // A place in a row matters only where an edge was proved.
        for edge in &mut found {
            if !self.roots.get(&edge.0).is_some_and(Option::is_some) {
                edge.1 = 0;
            }
        }
        (attrs.collect(), found)
    }
    fn concerns(&self, edit: &Edit) -> bool {
        let known = |n| self.roots.contains_key(n) || self.inputs.contains(n);
        match edit {
            Edit::Attr(n, name) => WATCH.attributes.contains(name) && known(n),
            Edit::Edge(from, name, to) => {
                self.roots.get(from).is_some_and(Option::is_some)
                    || (WATCH.edges.contains(name) && known(from))
                    || (*name == REVERSE && self.inputs.contains(to))
            }
        }
    }
}
enum Edit {
    Attr(NodeId, &'static str),
    Edge(NodeId, &'static str, NodeId),
}
#[derive(Default)]
struct Counts {
    held: usize,
    ended: usize,
    refused: usize,
    panics: usize,
    regions: usize,
    reused: usize,
}
#[derive(Clone)]
struct History {
    g: Graph,
    group: Option<Group>,
}
impl History {
    fn new(relations: usize) -> Self {
        let mut g = Graph::new();
        g.set_state_budgets(BUDGETS);
        // The later names are interned when they are first needed.
        for name in &NAMES[..relations] {
            g.types.id(name);
        }
        for _ in 0..6 {
            g.add_node(NodeKind::Event, event()).unwrap();
        }
        Self { g, group: None }
    }
    fn report(&mut self, edits: &[Edit]) -> bool {
        let gone = (self.group.as_ref()).is_some_and(|x| edits.iter().any(|e| x.concerns(e)));
        if gone {
            self.group = None;
        }
        gone
    }
    /// The graph agrees with both plain checks about every node.
    fn check(&self, counts: &mut Counts) {
        let g = &self.g;
        if let Some(group) = &self.group {
            assert_eq!(group.look(g), group.seen, "a group outlived what it saw");
            counts.held += 1;
        }
        let mut rows = NumberedRows::new(g, "slot/");
        for n in 0..=g.len() {
            let root = self.group.as_ref().and_then(|x| x.roots.get(&n));
            assert_eq!(g.checked(Proof, n), root.is_some(), "node {n}");
            struct Other;
            assert!(!g.checked(Other, n));
            if let Some(link) = root {
                let rel = link.and_then(|name| g.types.get(name));
                let all: Vec<_> = edges(g).into_iter().filter(|e| e.0 == n).collect();
                let one: Vec<_> = all.iter().filter(|e| Some(&*e.2) == *link).collect();
                let only = (one.len() == 1).then(|| one[0].3);
                assert_eq!(rows.checked_link(Proof, n, rel), Some(only));
            }
        }
    }
    fn remember(&mut self, random: &mut Random, lowest: NodeId) {
        let len = self.g.len();
        let mut some = |most: usize| -> BTreeSet<NodeId> {
            let count = random.below(most + 1);
            (0..count)
                .map(|_| lowest + random.below(len - lowest))
                .collect()
        };
        let (mut roots, inputs, asked) = (some(2), some(3), some(3));
        roots.insert(lowest);
        let current: BTreeSet<_> = inputs.intersection(&asked).copied().collect();
        let roots: BTreeMap<_, _> = (roots.into_iter())
            .map(|n| (n, [None, Some("a"), Some("b")][random.below(3)]))
            .map(|(n, name)| (n, name.filter(|name| self.g.types.get(name).is_some())))
            .collect();
        let ids: BTreeMap<NodeId, Option<TypeId>> = (roots.iter())
            .map(|(&n, name)| (n, name.map(|name| self.g.types.get(name).unwrap())))
            .collect();
        self.g
            .remember_checked(Proof, &ids, &inputs, WATCH, &current);
        let taken = (edges(&self.g).iter()).any(|e| e.2 == REVERSE && current.contains(&e.3));
        if taken || self.g.open_regions() > 0 || self.g.types.is_empty() {
            return;
        }
        let mut group = self.group.take().unwrap_or(Group {
            roots: Default::default(),
            inputs: Default::default(),
            seen: Default::default(),
        });
        // A link that is not the only one of its kind has no place, so nothing else in the row matters.
        let all = edges(&self.g);
        group.roots.extend(roots.into_iter().map(|(n, name)| {
            let count = |name| all.iter().filter(|e| e.0 == n && e.2 == name).count();
            (n, name.filter(|&name| count(name) == 1))
        }));
        group.inputs.extend(inputs);
        group.seen = group.look(&self.g);
        self.group = Some(group);
    }
    /// One edit of nodes that may be written, directly or in a transaction. Returns what it changed.
    fn edit(&mut self, random: &mut Random, lowest: NodeId) -> bool {
        let (from, to) = (
            lowest + random.below(self.g.len() - lowest),
            random.below(self.g.len()),
        );
        let name = NAMES[random.below(4)];
        let t = self.g.types.id(name);
        let row = self.g.outgoing(from).of(t);
        let old: Vec<_> = row.map(|e| Edit::Edge(from, name, e.dst)).collect();
        let edits = match random.below(5) {
            0 => {
                let value = Value::int(random.below(3) as i64);
                self.g.set_attr(from, t, value).unwrap();
                vec![Edit::Attr(from, name)]
            }
            1 => {
                self.g.remove_edges(from, t).unwrap();
                old
            }
            2 => {
                self.g.remove_edges(from, t).unwrap();
                self.g.add_edge(from, t, to, 0.5).unwrap();
                old.into_iter()
                    .chain([Edit::Edge(from, name, to)])
                    .collect()
            }
            3 => {
                self.g.add_node(NodeKind::Event, event()).unwrap();
                vec![]
            }
            _ => {
                self.g.add_edge(from, t, to, -0.).unwrap();
                vec![Edit::Edge(from, name, to)]
            }
        };
        self.report(&edits)
    }
    /// Several edits that are all made, or refused by a limit, an error or a panic.
    fn attempt(&mut self, random: &mut Random, lowest: NodeId, counts: &mut Counts) {
        let (steps, end) = (1 + random.below(6), random.below(4));
        let limit = if end == 1 {
            random.below(12) as u64
        } else {
            4096
        };
        let (before, group) = (self.g.clone(), self.group.clone());
        let (mut edits, mut work, mut added) = (vec![], WriteWork::default(), None);
        let run = AssertUnwindSafe(|| {
            self.g.try_typed(limit, &mut work, |mut w| {
                for _ in 0..steps {
                    let from = lowest + random.below(w.len() - lowest);
                    let to = random.below(w.len());
                    let name = NAMES[random.below(4)];
                    let t = w.intern(name)?;
                    match random.below(4) {
                        0 => {
                            w.set_attr(from, t, Value::int(random.below(3) as i64))?;
                            edits.push(Edit::Attr(from, name));
                        }
                        1 => {
                            let row: Vec<_> = w.outgoing(from).of(t).map(|e| e.dst).collect();
                            w.remove_edges(from, t)?;
                            edits.extend(row.iter().map(|&to| Edit::Edge(from, name, to)));
                        }
                        2 => added = Some(w.add_node(NodeKind::Event, event())?),
                        _ => {
                            w.add_edge(from, t, to, 1.)?;
                            edits.push(Edit::Edge(from, name, to));
                        }
                    }
                    let gone = group.iter().any(|x| edits.iter().any(|e| x.concerns(e)));
                    for n in 0..w.len() {
                        let held = group.as_ref().is_some_and(|x| x.roots.contains_key(&n));
                        assert_eq!(w.checked(Proof, n), held && !gone, "within an attempt");
                    }
                }
                match end {
                    2 => Err(StateError::Malformed("late")),
                    3 => std::panic::resume_unwind(Box::new("a planned stop")),
                    _ => Ok(()),
                }
            })
        });
        match catch_unwind(run) {
            Ok(Ok(())) => counts.ended += usize::from(self.report(&edits)),
            other => {
                if let Err(reason) = other {
                    assert_eq!(reason.downcast_ref(), Some(&"a planned stop"));
                    counts.panics += 1;
                }
                counts.refused += 1;
                counts.reused += usize::from(added.is_some());
                assert_eq!(self.g.first_difference(&before, &|_| false), None);
                assert_eq!(self.g.types.len(), before.types.len());
            }
        }
    }
    /// A region with others inside. No proof can be installed while it is open, also not about its own nodes.
    fn region(&mut self, random: &mut Random, depth: usize, counts: &mut Counts) {
        let region: Region = self.g.open_region(BUDGETS).unwrap();
        let start = region.start();
        for _ in 0..1 + random.below(3) {
            self.g.add_node(NodeKind::Event, event()).unwrap();
        }
        for _ in 0..random.below(6) {
            match random.below(5) {
                0 if depth < 2 => self.region(random, depth + 1, counts),
                1 => self.remember(random, start),
                2 => self.attempt(random, start, counts),
                _ => counts.ended += usize::from(self.edit(random, start)),
            }
            self.check(counts);
        }
        match random.below(3) {
            0 => self.g.keep_region(&region).unwrap(),
            _ => self.g.discard_region(&region).unwrap(),
        }
        self.check(counts);
        counts.regions += 1;
    }
}

#[test]
fn proofs_equal_two_checks_of_the_whole_graph_through_any_history() {
    let mut counts = Counts::default();
    for seed in 0..400 {
        let mut random = Random(seed);
        let mut h = History::new(random.below(5));
        for _ in 0..60 {
            match random.below(12) {
                0..=3 => {
                    // About the newest nodes too, whose ids were often given before.
                    let lowest = random.below(h.g.len());
                    h.remember(&mut random, lowest);
                }
                4..=6 => h.attempt(&mut random, 0, &mut counts),
                7..=8 => h.region(&mut random, 0, &mut counts),
                9 => {
                    let mut fork = h.clone();
                    counts.ended += usize::from(fork.edit(&mut random, 0));
                    fork.check(&mut counts);
                }
                _ => counts.ended += usize::from(h.edit(&mut random, 0)),
            }
            h.check(&mut counts);
        }
    }
    let c = counts;
    let all = [c.held, c.ended, c.refused, c.panics, c.regions, c.reused];
    assert!(all.iter().all(|&n| n > 500), "{all:?}");
}

/// What ends a proof when a region points at what it rested on, and what does not.
#[test]
fn a_region_ends_a_proof_only_through_a_watched_use() {
    for (name, commit) in [
        (REVERSE, false),
        (REVERSE, true),
        ("other", true),
        ("a", true),
    ] {
        let mut h = History::new(4);
        h.g.remember_checked(Proof, &[(0, None)].into(), &[1].into(), WATCH, &[1].into());
        let region = h.g.open_region(BUDGETS).unwrap();
        let n = h.g.add_node(NodeKind::Event, event()).unwrap();
        let t = h.g.types.get(name).unwrap();
        h.g.add_edge(n, t, 1, 1.).unwrap();
        // It ends when the use arrives, and does not hold again when the region takes the use away.
        let holds = name != REVERSE;
        assert_eq!(h.g.checked(Proof, 0), holds);
        match commit {
            true => h.g.keep_region(&region).unwrap(),
            false => h.g.discard_region(&region).unwrap(),
        }
        assert_eq!(h.g.checked(Proof, 0), holds, "{name} {commit}");
    }
}

/// Renaming an edge in place takes one use away and adds another. Each side is reported.
#[test]
fn renaming_an_edge_ends_proofs_about_either_name() {
    use qlm_block::state::runs::{DETACHED, FORM};
    for (watch, holds) in [
        (&[FORM] as &'static [&str], false),
        (&[DETACHED], false),
        (&["a"], true),
    ] {
        let mut h = History::new(4);
        h.g.add(1);
        let token = h.g.token_nodes()[0];
        let form = h.g.add_node(NodeKind::Form, event()).unwrap();
        let [old, new] = [FORM, DETACHED].map(|name| h.g.types.id(name));
        h.g.add_edge(token, old, form, 1.).unwrap();
        h.g.remember_checked(
            Proof,
            &[(token, None)].into(),
            &[].into(),
            Watched {
                edges: watch,
                ..WATCH
            },
            &[].into(),
        );
        assert!(h.g.checked(Proof, token));
        h.g.relabel_edge(token, old, new).unwrap();
        assert_eq!(h.g.checked(Proof, token), holds, "{watch:?}");
    }
}
