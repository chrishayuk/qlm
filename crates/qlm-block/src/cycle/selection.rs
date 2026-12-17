//! **Selection: the one contract a gated read is applied through** (S2.2, 17 December). A read family proposes; this
//! module decides whether the proposal applies, mixes it into the row, and commits or expires what a read chose.
//!
//! - A family supplies a [`ReadProposal`]: its gate, its weights (merged per outcome) and the arithmetic form of its
//!   additions ([`Scale`]). A family with nothing to propose (no reading, no values, no positive mass) proposes
//!   nothing. The proposal's weights are what the read knows; everything after them is here.
//! - [`Selection`] holds the model data of the decision: when the gate opens ([`Opens`], read from the family's
//!   existing configuration field) and how a probability is kept from zero ([`Floor`]).
//! - [`Selection::apply`] is the only caller of [`crate::mix::linear_in_probability`] (pinned by a unit test and by
//!   CI): a proposal that does not apply leaves the row as it is, bit for bit.
//! - [`commit`] and [`expire`] are what a read that chose a Result leaves on the graph, as [`GraphWrite`] data
//!   written by [`super::apply_writes`].
//!
//! The two senses of the floor and the three arithmetic forms are each what its checkpoints were qualified with
//! (see [`crate::mix`]): they are declared data, never a branch on the family. Folding them into one sense and one
//! form changes the last bits of every checkpoint qualified on them: a qualification change, not this contract's.

use super::{GraphWrite, Place};
use crate::mix::{self, Floor};
use qlm_alu::Value;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, NodeKind};

/// The names of the selection's graph types (the strings the quantity graph has always used).
pub mod names {
    /// Goal → each item the read offered, by its probability.
    pub const CANDIDATE: &str = "candidate";
    /// Goal → the item the selector chose.
    pub const ASKED: &str = "asked";
    /// Boolean attribute of a Result: the selector accepted it into the computational state.
    pub const COMMITTED: &str = "status/committed";
    /// Boolean attribute of a Result: it was offered and the offer ended without its commitment.
    pub const EXPIRED: &str = "status/expired";
    /// Result → each node it was derived from.
    pub const DERIVED_FROM: &str = "derived_from";
}

/// When a read's gate opens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Opens {
    /// Whatever the gate.
    Always,
    /// Where the gate is at least the floor.
    AtLeast(f64),
    /// Where the gate is above the floor.
    Above(f64),
}

impl Opens {
    /// Whether `gate` opens.
    pub fn at(&self, gate: f64) -> bool {
        match *self {
            Opens::Always => true,
            Opens::AtLeast(f) => gate >= f,
            Opens::Above(f) => gate > f,
        }
    }
}

/// How an addition is formed from the gate `g` and a weight `x`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scale {
    /// `g * x`.
    Gate,
    /// `g * (x / s)`.
    GateOfShare(f64),
    /// `g * x / s`, that is `(g * x) / s`.
    ShareOfGated(f64),
}

impl Scale {
    fn of(&self, g: f64, x: f64) -> f64 {
        match *self {
            Scale::Gate => g * x,
            Scale::GateOfShare(s) => g * (x / s),
            Scale::ShareOfGated(s) => g * x / s,
        }
    }
}

/// What a read family proposes at a position: made only by [`ReadProposal::new`], which refuses a gate that is not
/// finite. A family with no reading at all (no answers, no values, no continuation counts) proposes nothing (None); a
/// proposal whose weights are empty is decided by the selection's [`Empty`] policy.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadProposal {
    gate: f64,
    weights: Vec<(usize, f64)>,
    scale: Scale,
}

impl ReadProposal {
    /// A proposal: the read's weight in the mixture, (outcome, weight) per outcome in the order the additions are
    /// made, and the arithmetic form of the additions. A gate that is not finite is refused.
    pub fn new(
        gate: f64,
        weights: Vec<(usize, f64)>,
        scale: Scale,
    ) -> Result<Self, SelectionError> {
        if !gate.is_finite() {
            return Err(SelectionError::Gate { gate });
        }
        Ok(ReadProposal {
            gate,
            weights,
            scale,
        })
    }
    /// The read's weight in the mixture.
    pub fn gate(&self) -> f64 {
        self.gate
    }
    /// (outcome, weight), in the order the additions are made.
    pub fn weights(&self) -> &[(usize, f64)] {
        &self.weights
    }
}

/// A refused selection.
#[derive(Clone, Debug, PartialEq)]
pub enum SelectionError {
    /// An outcome outside the row.
    OutOfRow { outcome: usize, width: usize },
    /// A gate that is not a finite number.
    Gate { gate: f64 },
}

impl std::fmt::Display for SelectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SelectionError::OutOfRow { outcome, width } => {
                write!(f, "selection: outcome {outcome} outside a row of {width}")
            }
            SelectionError::Gate { gate } => {
                write!(f, "selection: a gate of {gate}, not a finite number")
            }
        }
    }
}

/// What an open proposal with no weights does (model data, as its checkpoints were qualified).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Empty {
    /// It does not apply: the row is left as it is.
    Skip,
    /// It applies: the row is scaled by 1 − g and nothing is added.
    Scale,
}

impl std::error::Error for SelectionError {}

/// The model data of one read's decision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Selection {
    pub opens: Opens,
    pub floor: Floor,
    pub empty: Empty,
}

impl Selection {
    /// Whether a read with gate `gate` is considered at all, before its weights exist (the numeric read decides
    /// whether to run its derivations here): the gate test of [`Self::applies`] alone. A gate that is not finite is
    /// refused.
    pub fn opens(&self, gate: f64) -> Result<bool, SelectionError> {
        if !gate.is_finite() {
            return Err(SelectionError::Gate { gate });
        }
        Ok(self.opens.at(gate))
    }

    /// Whether `p` applies: its gate opens, and it has weights or the selection scales on none ([`Empty`]). The one
    /// test of whether a read applies.
    pub fn applies(&self, p: &ReadProposal) -> bool {
        self.opens.at(p.gate) && (!p.weights.is_empty() || self.empty == Empty::Scale)
    }

    /// The read's weight after an id whose probability below the read was `p_tok` and under the read `mass`: the
    /// Bayes update of this selection's mixture, `g·mass / ((1 − g)·p_tok + g·mass)`. None where the gate does not
    /// open, the read gave the id no mass, or the mixture gave it none: the read leaves the mixture.
    pub fn posterior(&self, gate: f64, mass: f64, p_tok: f64) -> Option<f64> {
        if !self.opens.at(gate) || mass <= 0.0 {
            return None;
        }
        let mix = (1.0 - gate) * p_tok + gate * mass;
        (mix > 0.0).then(|| gate * mass / mix)
    }

    /// The row after `p`: (1 − g) p_row + the additions, floored and logged; `row` as it is when there is no
    /// proposal or it does not apply.
    pub fn apply(&self, row: &[f64], p: Option<&ReadProposal>) -> Result<Vec<f64>, SelectionError> {
        let Some(p) = p.filter(|p| self.applies(p)) else {
            return Ok(row.to_vec());
        };
        if let Some(&(outcome, _)) = p.weights.iter().find(|w| w.0 >= row.len()) {
            return Err(SelectionError::OutOfRow {
                outcome,
                width: row.len(),
            });
        }
        Ok(mix::linear_in_probability(
            row,
            p.gate,
            p.weights.iter().map(|&(i, x)| (i, p.scale.of(p.gate, x))),
            self.floor,
        ))
    }
}

fn is_true(g: &Graph, n: NodeId, name: &str) -> bool {
    (g.types.get(name)).is_some_and(|t| g.attr(n, t) == Some(&Value::Bool(true)))
}

/// The selector's choice, as one list: `goal` asked for Result `chosen` (an [`names::ASKED`] edge), and `chosen`
/// and every Result it was derived from are committed: each is marked committed (one marked rejected is first
/// unmarked), in the order of a depth-first walk that takes a node's sources last first. A node already committed is
/// passed over. Nothing but Results is marked.
pub fn commit(g: &Graph, goal: NodeId, chosen: NodeId) -> Vec<GraphWrite> {
    let mut writes = vec![GraphWrite::Edge {
        from: Place::Node(goal),
        relation: names::ASKED.into(),
        to: Place::Node(chosen),
        weight: 1.0,
        replace: false,
    }];
    let mut seen = std::collections::HashSet::new();
    let from = g.types.get(names::DERIVED_FROM);
    let mut todo = vec![chosen];
    while let Some(n) = todo.pop() {
        if g.kind(n) != Some(NodeKind::Result) || is_true(g, n, names::COMMITTED) || !seen.insert(n)
        {
            continue;
        }
        if is_true(g, n, super::REJECTED) {
            writes.push(GraphWrite::Attr {
                at: Place::Node(n),
                name: super::REJECTED.into(),
                value: Value::Bool(false),
            });
        }
        writes.push(GraphWrite::Attr {
            at: Place::Node(n),
            name: names::COMMITTED.into(),
            value: Value::Bool(true),
        });
        todo.extend(
            from.into_iter()
                .flat_map(|t| g.edges(n, t).into_iter().map(|e| e.dst)),
        );
    }
    writes
}

/// The end of `goal`'s offer: its Results that were not committed are marked expired, its `candidate` edges are cut
/// back to the items it asked for (as the selector left them), and `holder`'s `relation` edges (what held the
/// offer) are removed.
pub fn expire(g: &Graph, goal: NodeId, holder: NodeId, relation: &str) -> Vec<GraphWrite> {
    let mut w = Vec::new();
    if let (Some(asked), Some(candidate)) =
        (g.types.get(names::ASKED), g.types.get(names::CANDIDATE))
    {
        let asked: Vec<NodeId> = g.edges(goal, asked).iter().map(|e| e.dst).collect();
        let candidates = g.edges(goal, candidate);
        for c in &candidates {
            if g.kind(c.dst) == Some(NodeKind::Result) && !is_true(g, c.dst, names::COMMITTED) {
                w.push(GraphWrite::Attr {
                    at: Place::Node(c.dst),
                    name: names::EXPIRED.into(),
                    value: Value::Bool(true),
                });
            }
        }
        w.push(GraphWrite::RemoveEdges {
            from: Place::Node(goal),
            relation: names::CANDIDATE.into(),
        });
        for c in candidates.iter().filter(|c| asked.contains(&c.dst)) {
            w.push(GraphWrite::Edge {
                from: Place::Node(goal),
                relation: names::CANDIDATE.into(),
                to: Place::Node(c.dst),
                weight: c.weight,
                replace: false,
            });
        }
    }
    w.push(GraphWrite::RemoveEdges {
        from: Place::Node(holder),
        relation: relation.into(),
    });
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    const ROW: [f64; 4] = [-1.2, -0.7, -2.5, -3.1];

    /// Both senses at the floor: a gate equal to the floor opens AtLeast and not Above.
    #[test]
    fn the_floor_has_two_senses() {
        assert!(Opens::AtLeast(0.25).at(0.25));
        assert!(!Opens::Above(0.25).at(0.25));
        assert!(Opens::Above(0.25).at(0.2500001));
        assert!(!Opens::AtLeast(0.25).at(0.2499999));
        assert!(Opens::Always.at(f64::NEG_INFINITY));
    }

    /// A proposal that does not apply, or no proposal, leaves the row bit for bit.
    #[test]
    fn a_closed_gate_leaves_the_row() {
        let s = Selection {
            opens: Opens::Above(0.5),
            floor: Floor::None,
            empty: Empty::Scale,
        };
        let p = ReadProposal::new(0.5, vec![(1, 1.0)], Scale::Gate).unwrap();
        assert_eq!(bits(&s.apply(&ROW, Some(&p)).unwrap()), bits(&ROW));
        assert_eq!(bits(&s.apply(&ROW, None).unwrap()), bits(&ROW));
    }

    /// Each arithmetic form gives, bit for bit, the expression the families wrote before (copy and value: g x;
    /// slots: λ (q / s); the continuation and the spelled value: μ c / kept).
    #[test]
    fn each_scale_is_its_old_expression() {
        let (g, xs, s) = (0.37, [0.3, 0.1, 0.45], 0.85);
        for (scale, old) in [
            (Scale::Gate, [g * xs[0], g * xs[1], g * xs[2]]),
            (
                Scale::GateOfShare(s),
                [g * (xs[0] / s), g * (xs[1] / s), g * (xs[2] / s)],
            ),
            (
                Scale::ShareOfGated(s),
                [g * xs[0] / s, g * xs[1] / s, g * xs[2] / s],
            ),
        ] {
            for floor in [Floor::None, Floor::Max(1e-300), Floor::Add(1e-12)] {
                let sel = Selection {
                    opens: Opens::Always,
                    floor,
                    empty: Empty::Scale,
                };
                let p =
                    ReadProposal::new(g, vec![(2, xs[0]), (0, xs[1]), (3, xs[2])], scale).unwrap();
                let want = mix::linear_in_probability(
                    &ROW,
                    g,
                    [(2, old[0]), (0, old[1]), (3, old[2])],
                    floor,
                );
                assert_eq!(
                    bits(&sel.apply(&ROW, Some(&p)).unwrap()),
                    bits(&want),
                    "{scale:?} {floor:?}"
                );
            }
        }
    }

    /// An open proposal with no weights still scales the row by 1 − g (the Boolean read with no answer in the
    /// base vocabulary, the continuation with no outcome inside the row).
    #[test]
    fn an_open_proposal_without_weights_scales_the_row() {
        let sel = Selection {
            opens: Opens::AtLeast(0.1),
            floor: Floor::None,
            empty: Empty::Scale,
        };
        let p = ReadProposal::new(0.4, Vec::new(), Scale::Gate).unwrap();
        let want = mix::linear_in_probability(&ROW, 0.4, [], Floor::None);
        assert_eq!(bits(&sel.apply(&ROW, Some(&p)).unwrap()), bits(&want));
    }

    /// An outcome outside the row is refused, typed, before anything is computed.
    #[test]
    fn an_outcome_outside_the_row_is_refused() {
        let sel = Selection {
            opens: Opens::Always,
            floor: Floor::None,
            empty: Empty::Scale,
        };
        let p = ReadProposal::new(0.4, vec![(1, 0.5), (4, 0.5)], Scale::Gate).unwrap();
        assert_eq!(
            sel.apply(&ROW, Some(&p)),
            Err(SelectionError::OutOfRow {
                outcome: 4,
                width: 4
            })
        );
    }

    /// The mixture is applied here and nowhere else: no other source file of the crate calls
    /// linear_in_probability (the files are read at test time from the crate's sources).
    #[test]
    fn this_is_the_only_mixture_call_site() {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut callers = Vec::new();
        let mut dirs = vec![src.clone()];
        while let Some(d) = dirs.pop() {
            for e in std::fs::read_dir(&d).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    dirs.push(p);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    let text = std::fs::read_to_string(&p).unwrap();
                    // the code, not its tests
                    let code = text.split("#[cfg(test)]").next().unwrap_or_default();
                    let calls = (code.lines())
                        .filter(|l| !l.trim_start().starts_with("//"))
                        .filter(|l| l.contains("linear_in_probability("))
                        .count();
                    if calls > 0 {
                        callers.push((p.strip_prefix(&src).unwrap().display().to_string(), calls));
                    }
                }
            }
        }
        callers.sort();
        // mix.rs defines it; this file calls it once (the definition's line is "pub fn linear_in_probability(")
        assert_eq!(
            callers,
            [
                ("cycle/selection.rs".to_string(), 1),
                ("mix.rs".to_string(), 1)
            ]
        );
    }

    /// A gate that is not a finite number is refused when the proposal is made (S2.2 review L4): never a silent close.
    #[test]
    fn a_gate_that_is_not_finite_is_refused() {
        for gate in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let got = ReadProposal::new(gate, vec![(0, 1.0)], Scale::Gate);
            assert!(matches!(got, Err(SelectionError::Gate { .. })), "{gate}");
        }
        // what a NaN does to each open test, should one ever reach it (it cannot through a proposal)
        assert!(!Opens::AtLeast(0.1).at(f64::NAN));
        assert!(!Opens::Above(0.1).at(f64::NAN));
        assert!(Opens::Always.at(f64::NAN));
    }

    /// With Empty::Skip an open proposal with no weights leaves the row; with Empty::Scale it scales it.
    #[test]
    fn the_empty_policy_decides_a_proposal_with_no_weights() {
        let p = ReadProposal::new(0.4, Vec::new(), Scale::Gate).unwrap();
        let skip = Selection {
            opens: Opens::Always,
            floor: Floor::None,
            empty: Empty::Skip,
        };
        assert!(!skip.applies(&p));
        assert_eq!(bits(&skip.apply(&ROW, Some(&p)).unwrap()), bits(&ROW));
        let scale = Selection {
            empty: Empty::Scale,
            ..skip
        };
        assert!(scale.applies(&p));
    }

    /// The posterior is the old hand-written form bit for bit where it applies, and None where the gate does not
    /// open, the read gave no mass, or the mixture gave the id none.
    #[test]
    fn the_posterior_is_the_bayes_update_of_the_mixture() {
        let sel = Selection {
            opens: Opens::AtLeast(0.1),
            floor: Floor::None,
            empty: Empty::Scale,
        };
        let (g, m, p) = (0.37, 0.6, 0.002);
        let old = {
            let mix = (1.0 - g) * p + g * m;
            g * m / mix
        };
        assert_eq!(
            sel.posterior(g, m, p).map(f64::to_bits),
            Some(old.to_bits())
        );
        assert_eq!(sel.posterior(0.05, m, p), None, "below the floor");
        assert_eq!(sel.posterior(g, 0.0, p), None, "no mass");
        let always = Selection {
            opens: Opens::Always,
            ..sel
        };
        assert_eq!(
            always.posterior(0.0, m, 0.0),
            None,
            "a mixture that gave the id nothing"
        );
    }

    fn result_graph() -> (Graph, [NodeId; 5]) {
        let mut g = Graph::new(&[], vec![], vec![], 0, true, qlm_wgraph::Predict::Final);
        g.set_state_budgets(qlm_wgraph::StateBudgets {
            max_nodes: 32,
            max_edges: 32,
            max_dense_values: 0,
        });
        let prov = || qlm_wgraph::Provenance {
            mode: qlm_wgraph::Mode::Verified,
            by: None,
            op: "test".into(),
        };
        let goal = g.add_node(NodeKind::Goal, prov()).unwrap();
        let r: Vec<NodeId> = (0..4)
            .map(|_| g.add_node(NodeKind::Result, prov()).unwrap())
            .collect();
        (g, [goal, r[0], r[1], r[2], r[3]])
    }

    fn attr(g: &Graph, n: NodeId, name: &str) -> Option<Value> {
        g.types.get(name).and_then(|t| g.attr(n, t).cloned())
    }

    /// commit: the asked edge first, then each Result of a diamond marked once, a rejected one unmarked first,
    /// and nothing but Results; all through the one write routine.
    #[test]
    fn commit_writes_the_choice_and_marks_a_diamond_once() {
        let (mut g, [goal, top, left, right, base]) = result_graph();
        let from = g.types.id(names::DERIVED_FROM);
        let rejected = g.types.id(super::super::REJECTED);
        for (a, b) in [(top, left), (top, right), (left, base), (right, base)] {
            g.add_edge(a, from, b, 1.0).unwrap();
        }
        g.add_edge(base, from, goal, 1.0).unwrap(); // a non-Result source: passed over
        g.set_attr(right, rejected, Value::Bool(true)).unwrap();
        let w = commit(&g, goal, top);
        assert_eq!(
            w[0],
            GraphWrite::Edge {
                from: Place::Node(goal),
                relation: names::ASKED.into(),
                to: Place::Node(top),
                weight: 1.0,
                replace: false
            }
        );
        let marked: Vec<NodeId> = (w.iter())
            .filter_map(|x| match x {
                GraphWrite::Attr {
                    at: Place::Node(n),
                    name,
                    ..
                } if name == names::COMMITTED => Some(*n),
                _ => None,
            })
            .collect();
        assert_eq!(
            marked,
            vec![top, right, base, left],
            "depth first, sources last first, each once"
        );
        super::super::apply_writes(&mut g, None, &w).unwrap();
        for n in [top, left, right, base] {
            assert_eq!(attr(&g, n, names::COMMITTED), Some(Value::Bool(true)));
        }
        assert_eq!(
            attr(&g, right, super::super::REJECTED),
            Some(Value::Bool(false))
        );
        assert_eq!(attr(&g, goal, names::COMMITTED), None);
        // a second commit passes over what is committed: only the asked edge
        assert_eq!(commit(&g, goal, top).len(), 1);
    }

    /// commit before derived_from is interned: the chosen Result alone.
    #[test]
    fn commit_without_derivations_marks_the_chosen_alone() {
        let (g, [goal, top, ..]) = result_graph();
        let w = commit(&g, goal, top);
        assert_eq!(w.len(), 2);
    }

    /// expire: the uncommitted candidates expired, the candidate edges cut back to the asked ones with their weights,
    /// the holder's edges removed; with no asked or candidate type, only the holder's edges.
    #[test]
    fn expire_keeps_the_asked_candidates_and_releases_the_holder() {
        let (mut g, [goal, a, b, c, holder]) = result_graph();
        const HELD: &str = "test/held";
        let held = g.types.id(HELD);
        g.add_edge(holder, held, goal, 1.0).unwrap();
        assert_eq!(
            expire(&g, goal, holder, HELD),
            vec![GraphWrite::RemoveEdges {
                from: Place::Node(holder),
                relation: HELD.into()
            }],
            "no asked or candidate type yet: the holder's edges only"
        );
        let (cand, asked) = (g.types.id(names::CANDIDATE), g.types.id(names::ASKED));
        for (n, w) in [(a, 0.5), (b, 0.3), (c, 0.2)] {
            g.add_edge(goal, cand, n, w).unwrap();
        }
        g.add_edge(goal, asked, b, 1.0).unwrap();
        let committed = g.types.id(names::COMMITTED);
        g.set_attr(b, committed, Value::Bool(true)).unwrap();
        let w = expire(&g, goal, holder, HELD);
        super::super::apply_writes(&mut g, None, &w).unwrap();
        assert_eq!(attr(&g, a, names::EXPIRED), Some(Value::Bool(true)));
        assert_eq!(attr(&g, c, names::EXPIRED), Some(Value::Bool(true)));
        assert_eq!(attr(&g, b, names::EXPIRED), None);
        let kept: Vec<(NodeId, f64)> = g
            .edges(goal, cand)
            .iter()
            .map(|e| (e.dst, e.weight))
            .collect();
        assert_eq!(kept, vec![(b, 0.3)]);
        assert!(g.edges(holder, held).is_empty());
    }

    /// expire's list is refused whole when a node it writes on is not writable (here: outside the open region),
    /// and the graph is left as it was.
    #[test]
    fn a_refused_expiry_leaves_the_graph() {
        let (mut g, [goal, a, _, _, holder]) = result_graph();
        let cand = g.types.id(names::CANDIDATE);
        g.add_edge(goal, cand, a, 1.0).unwrap();
        let w = expire(&g, goal, holder, "test/held");
        let region = g.open_region(qlm_wgraph::StateBudgets {
            max_nodes: 4,
            max_edges: 4,
            max_dense_values: 0,
        });
        let Ok(region) = region else { return };
        let len = g.len();
        assert!(super::super::apply_writes(&mut g, None, &w).is_err());
        assert_eq!(g.len(), len);
        assert_eq!(attr(&g, a, names::EXPIRED), None);
        assert_eq!(g.edges(goal, cand).len(), 1);
        g.discard_region(&region).unwrap();
    }
}
