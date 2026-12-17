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

/// What a read family proposes at a position.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadProposal {
    /// The read's weight in the mixture.
    pub gate: f64,
    /// (outcome, weight), one entry per outcome, in the order the additions are made.
    pub weights: Vec<(usize, f64)>,
    pub scale: Scale,
}

/// A refused selection.
#[derive(Clone, Debug, PartialEq)]
pub enum SelectionError {
    /// An outcome outside the row.
    OutOfRow { outcome: usize, width: usize },
}

impl std::fmt::Display for SelectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SelectionError::OutOfRow { outcome, width } => {
                write!(f, "selection: outcome {outcome} outside a row of {width}")
            }
        }
    }
}

impl std::error::Error for SelectionError {}

/// The model data of one read's decision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Selection {
    pub opens: Opens,
    pub floor: Floor,
}

impl Selection {
    /// Whether `p` applies: its gate opens.
    pub fn applies(&self, p: &ReadProposal) -> bool {
        self.opens.at(p.gate)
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

/// The commitment of Result `chosen` and of every Result it was derived from: each is marked committed (one marked
/// rejected is first unmarked), in the order of a depth-first walk that takes a node's sources last first. A node
/// already committed is passed over. Nothing but Results is marked.
pub fn commit(g: &Graph, chosen: NodeId) -> Vec<GraphWrite> {
    let mut writes = Vec::new();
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
        };
        let p = ReadProposal {
            gate: 0.5,
            weights: vec![(1, 1.0)],
            scale: Scale::Gate,
        };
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
                };
                let p = ReadProposal {
                    gate: g,
                    weights: vec![(2, xs[0]), (0, xs[1]), (3, xs[2])],
                    scale,
                };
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
        };
        let p = ReadProposal {
            gate: 0.4,
            weights: Vec::new(),
            scale: Scale::Gate,
        };
        let want = mix::linear_in_probability(&ROW, 0.4, [], Floor::None);
        assert_eq!(bits(&sel.apply(&ROW, Some(&p)).unwrap()), bits(&want));
    }

    /// An outcome outside the row is refused, typed, before anything is computed.
    #[test]
    fn an_outcome_outside_the_row_is_refused() {
        let sel = Selection {
            opens: Opens::Always,
            floor: Floor::None,
        };
        let p = ReadProposal {
            gate: 0.4,
            weights: vec![(1, 0.5), (4, 0.5)],
            scale: Scale::Gate,
        };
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
}
