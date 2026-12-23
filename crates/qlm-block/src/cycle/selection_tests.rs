//! The selection contract's tests: the mixture bit for bit against the families' old expressions, the open tests,
//! the empty policy, the posterior, typed refusals, and commit and expire as graph writes.

use super::*;

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn reference(
    row: &[f64],
    gate: f64,
    terms: impl IntoIterator<Item = (usize, f64)>,
    floor: Floor,
) -> Vec<f64> {
    let mut mass: Vec<_> = row.iter().map(|x| (1. - gate) * x.exp()).collect();
    for (i, x) in terms {
        mass[i] += x;
    }
    mass.into_iter()
        .map(|x| {
            match floor {
                Floor::None => x,
                Floor::Add(v) => x + v,
                Floor::Max(v) => x.max(v),
            }
            .ln()
        })
        .collect()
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
            let p = ReadProposal::new(g, vec![(2, xs[0]), (0, xs[1]), (3, xs[2])], scale).unwrap();
            let want = reference(&ROW, g, [(2, old[0]), (0, old[1]), (3, old[2])], floor);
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
    let want = reference(&ROW, 0.4, [], Floor::None);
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

/// No production file may define or call the retired mixture
/// linear_in_probability (the files are read at test time from the crate's sources).
#[test]
fn this_is_the_only_mixture_call_site() {
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    let mut dirs = vec![src.clone()];
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                dirs.push(p);
            } else if p.extension().is_some_and(|x| x == "rs") {
                files.push(p);
            }
        }
    }
    // a file is tests, not code, only where a module declares it so: `#[cfg(test)]` then `#[path = "…"]`
    let mut test_files = std::collections::HashSet::new();
    for p in &files {
        let text = std::fs::read_to_string(p).unwrap();
        let lines: Vec<&str> = text.lines().map(str::trim).collect();
        for w in lines.windows(2) {
            let declared = (w[1].strip_prefix("#[path = \"")).and_then(|s| s.strip_suffix("\"]"));
            if let (true, Some(name)) = (w[0] == "#[cfg(test)]", declared) {
                test_files.insert(p.parent().unwrap().join(name));
            }
        }
    }
    assert!(
        test_files
            .iter()
            .any(|p| p.ends_with("cycle/selection_tests.rs")),
        "the scan finds this file's own declaration"
    );
    let mut callers = Vec::new();
    for p in files.iter().filter(|p| !test_files.contains(*p)) {
        let text = std::fs::read_to_string(p).unwrap();
        // the code, not its in-file tests
        let code = text.split("#[cfg(test)]").next().unwrap_or_default();
        let calls = (code.lines())
            .filter(|l| !l.trim_start().starts_with("//"))
            .filter(|l| l.contains("linear_in_probability("))
            .count();
        if calls > 0 {
            callers.push((p.strip_prefix(&src).unwrap().display().to_string(), calls));
        }
    }
    assert!(callers.is_empty(), "retired probability entry: {callers:?}");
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
        expire(&g, goal, holder, HELD, &[]),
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
    let w = expire(&g, goal, holder, HELD, &[]);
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
    let held = g.types.id("test/held");
    g.add_edge(holder, held, goal, 1.).unwrap();
    let w = expire(&g, goal, holder, "test/held", &[]);
    let region = g
        .open_region(qlm_wgraph::StateBudgets {
            max_nodes: 4,
            max_edges: 4,
            max_dense_values: 0,
        })
        .expect("a region opens on a graph with budgets");
    let len = g.len();
    assert!(super::super::apply_writes(&mut g, None, &w).is_err());
    assert_eq!(g.len(), len);
    assert_eq!(attr(&g, a, names::EXPIRED), None);
    assert_eq!(g.edges(goal, cand).len(), 1);
    g.discard_region(&region).unwrap();
}

#[test]
fn an_offer_only_retires_its_own_occurrences() {
    for via_child in [false, true] {
        for close_second_first in [false, true] {
            for commit_last in [false, true] {
                let (mut g, [one, shared, child, private, holder]) = result_graph();
                let two = g
                    .add_node(NodeKind::Goal, g.provenance(one).unwrap().clone())
                    .unwrap();
                let held = g.types.id("test/held");
                let candidate = g.types.id(names::CANDIDATE);
                // On the ordinary graph the numeric types are interned up front.
                if !close_second_first {
                    g.types.id(names::ASKED);
                }
                let from = g.types.id(names::DERIVED_FROM);
                g.add_edge(holder, held, one, 0.25).unwrap();
                g.add_edge(holder, held, two, 0.75).unwrap();
                g.add_edge(one, candidate, shared, 0.01).unwrap();
                g.add_edge(one, candidate, private, 0.99).unwrap();
                let other = if via_child {
                    g.add_edge(child, from, shared, 1.).unwrap();
                    child
                } else {
                    shared
                };
                g.add_edge(two, candidate, other, 1.).unwrap();
                let (first, last, remaining, mass) = if close_second_first {
                    (two, one, shared, 0.25)
                } else {
                    (one, two, other, 0.75)
                };
                let w = expire(&g, first, holder, "test/held", &[]);
                super::super::apply_writes(&mut g, None, &w).unwrap();
                assert_eq!(attr(&g, shared, names::EXPIRED), None);
                assert!(g.edges(first, candidate).is_empty());
                assert_eq!(
                    g.edges(holder, held)
                        .iter()
                        .map(|e| (e.dst, e.weight))
                        .collect::<Vec<_>>(),
                    [(last, mass)]
                );
                assert!(g.edges(last, candidate).iter().any(|e| e.dst == remaining));
                assert_eq!(
                    attr(&g, private, names::EXPIRED).is_some(),
                    !close_second_first
                );
                if commit_last {
                    let w = commit(&g, last, remaining);
                    super::super::apply_writes(&mut g, None, &w).unwrap();
                }
                let w = expire(&g, last, holder, "test/held", &[]);
                super::super::apply_writes(&mut g, None, &w).unwrap();
                assert_eq!(attr(&g, shared, names::EXPIRED).is_some(), !commit_last);
                assert_eq!(attr(&g, shared, names::COMMITTED).is_some(), commit_last);
                assert!(g.edges(holder, held).is_empty());
                assert_eq!(attr(&g, private, names::EXPIRED), Some(Value::Bool(true)));
            }
        }
    }
}

#[test]
fn another_holder_keeps_the_offer_and_stale_expiry_is_idempotent() {
    let (mut g, [goal, result, first, second, absent]) = result_graph();
    let held = g.types.id("test/held");
    let cand = g.types.id(names::CANDIDATE);
    g.add_edge(goal, cand, result, 1.).unwrap();
    for n in [first, second] {
        g.add_edge(n, held, goal, 1.).unwrap()
    }
    assert!(expire(&g, goal, absent, "test/held", &[]).is_empty());
    for n in [first, second] {
        let writes = expire(&g, goal, n, "test/held", &[]);
        super::super::apply_writes(&mut g, None, &writes).unwrap();
        assert!(expire(&g, goal, n, "test/held", &[]).is_empty());
        assert_eq!(g.edges(goal, cand).is_empty(), n == second);
        assert_eq!(attr(&g, result, names::EXPIRED).is_some(), n == second);
    }
}

/// The invariant the lifetime rule relies on: the Result a Goal `asked` for is committed by the same write list, so
/// a closed Goal's remaining `candidate` edge never holds an uncommitted Result alive. When commitment is deferred
/// this test fails first, and the closed Goal must stop counting as a holder (`selection/lifetime.rs`).
#[test]
fn asked_result_of_a_closed_goal_is_committed() {
    let (mut g, [goal, a, b, _, holder]) = result_graph();
    const HELD: &str = "test/held";
    let held = g.types.id(HELD);
    g.add_edge(holder, held, goal, 1.0).unwrap();
    let cand = g.types.id(names::CANDIDATE);
    for (n, w) in [(a, 0.6), (b, 0.4)] {
        g.add_edge(goal, cand, n, w).unwrap();
    }
    let w = commit(&g, goal, b);
    super::super::apply_writes(&mut g, None, &w).unwrap();
    let w = expire(&g, goal, holder, HELD, &[]);
    super::super::apply_writes(&mut g, None, &w).unwrap();
    let kept: Vec<NodeId> = g.edges(goal, cand).iter().map(|e| e.dst).collect();
    assert_eq!(kept, vec![b], "the closed Goal keeps only its asked Result");
    assert_eq!(attr(&g, b, names::COMMITTED), Some(Value::Bool(true)));
    // a later Goal offering the same Result: it is committed, so it never retires, whoever still holds it
    let next = (g.add_node(
        NodeKind::Goal,
        qlm_wgraph::Provenance {
            mode: qlm_wgraph::Mode::Verified,
            by: None,
            op: "test".into(),
        },
    ))
    .unwrap();
    g.add_edge(next, cand, b, 1.0).unwrap();
    let items = g.edges(next, cand);
    assert!(lifetime::retiring(&g, next, cand, &items, &[]).is_empty());
}

/// C6 eligibility over DEPENDENCY: a source that an edit has superseded (a newer version of it exists) makes what was
/// computed from it history, and that propagates to what was derived from it; an unrelated branch stays current; a
/// mention whose every identity candidate is history is stale, one with a current candidate (a shared branch) is not; a
/// Result computed from the new version is current; a committed Result is current (an edit under it is refused before
/// mutation).
#[test]
fn eligibility_follows_dependencies_and_separates_history_from_current() {
    let (mut g, [_, r1, r2, r3, r4]) = result_graph();
    let prov = || qlm_wgraph::Provenance {
        mode: qlm_wgraph::Mode::Verified,
        by: None,
        op: "test".into(),
    };
    let from = g.types.id(names::DERIVED_FROM);
    let version_of = g.types.id(crate::effects::state::names::VERSION_OF);
    let q = |g: &mut Graph| g.add_node(NodeKind::Quantity, prov()).unwrap();
    let (m1, m2) = (q(&mut g), q(&mut g));
    // r1 from m1, r2 from m2 (unrelated), r3 from r1 (a chain)
    g.add_edge(r1, from, m1, 1.0).unwrap();
    g.add_edge(r2, from, m2, 1.0).unwrap();
    g.add_edge(r3, from, r1, 1.0).unwrap();
    // mentions identified with Results: one only with r1, one with r1 and r2 (shared)
    let (only, shared) = (q(&mut g), q(&mut g));
    use crate::cycle::{apply_writes, identity::IdentityReason, GraphWrite, Place};
    let identify = |m, rs: &[NodeId]| GraphWrite::Identity {
        mention: Place::Node(m),
        candidates: rs
            .iter()
            .map(|&r| (Place::Node(r), 1., IdentityReason::Said))
            .collect(),
    };
    apply_writes(
        &mut g,
        None,
        &[
            identify(only, &[r1]),
            identify(shared, &[r1, r2]),
            GraphWrite::Edge {
                from: Place::Node(r4),
                relation: names::DERIVED_FROM.into(),
                to: Place::Node(only),
                weight: 1.,
            },
        ],
    )
    .unwrap();
    for n in [r1, r2, r3, r4, only, shared] {
        assert_eq!(is_eligible(&g, n), Ok(true), "nothing changed yet: {n}");
    }
    // an edit of m1: a new version supersedes it
    let m1b = q(&mut g);
    g.add_edge(m1b, version_of, m1, 1.0).unwrap();
    assert_eq!(is_eligible(&g, r1), Ok(false), "computed from the old m1");
    assert_eq!(is_eligible(&g, r3), Ok(false), "derived from history");
    assert_eq!(
        is_eligible(&g, r2),
        Ok(true),
        "an unrelated branch stays current"
    );
    assert_eq!(
        is_eligible(&g, only),
        Ok(false),
        "its only witness is history"
    );
    assert_eq!(
        is_eligible(&g, r4),
        Ok(false),
        "derived through a stale mention"
    );
    assert_eq!(
        is_eligible(&g, shared),
        Ok(true),
        "a shared branch keeps its current witness"
    );
    // a Result computed from the new version is current
    let later = g.add_node(NodeKind::Result, prov()).unwrap();
    g.add_edge(later, from, m1b, 1.0).unwrap();
    assert_eq!(is_eligible(&g, later), Ok(true));
    // a committed Result is authoritative: current
    let t = g.types.id(names::COMMITTED);
    g.set_attr(r1, t, Value::Bool(true)).unwrap();
    assert_eq!(is_eligible(&g, r1), Ok(true));
}

/// Eligibility is refused, never defaulted: a dependency cycle (the write plan refuses one; written around it, the walk
/// meets an in-progress node and says so).
#[test]
fn eligibility_refuses_a_cycle() {
    let (mut g, [_, a, b, _, _]) = result_graph();
    let from = g.types.id(names::DERIVED_FROM);
    g.add_edge(a, from, b, 1.0).unwrap();
    g.add_edge(b, from, a, 1.0).unwrap();
    assert_eq!(is_eligible(&g, a), Err(EligibilityError::Cycle { node: a }));
}

#[test]
fn irrelevant_prefix_is_charged_once_and_priority_still_beats_insertion_order() {
    use crate::cycle::identity::IDENTITY_USE;
    let (mut g, [_, root, missing, leaf, rival]) = result_graph();
    let noise = g.types.id(names::AWAITS);
    let revision = g.types.id(IDENTITY_USE);
    let full = g.types.id(names::DERIVED_FROM);
    let any = g.types.id(names::IDENTITY);
    let read = |g: &Graph, limit| {
        let mut reads = 0;
        let result = ineligibility_charged(g, root, &mut |n, _| {
            reads += n;
            if reads > limit {
                Err(EligibilityError::Budget)
            } else {
                Ok(())
            }
        });
        (result, reads)
    };
    for _ in 0..17 {
        g.add_edge(root, noise, leaf, 1.).unwrap();
    }
    // All three dependency names exist. Charge the root and 17 misses.
    assert_eq!(read(&g, 18), (Ok(None), 18));
    for limit in 0..18 {
        assert_eq!(read(&g, limit).0, Err(EligibilityError::Budget));
    }

    // The last edge must be inspected again under its own priority.
    // One root, 18 initial visits, one suffix visit and one descent.
    let mut last = g.clone();
    last.add_edge(root, full, leaf, 1.).unwrap();
    let before = last.mutation_revision();
    for limit in 0..21 {
        let mut paid = 0;
        let result = ineligibility_charged(&last, root, &mut |n, _| {
            if paid + n > limit {
                return Err(EligibilityError::Cancelled);
            }
            paid += n;
            Ok(())
        });
        assert_eq!(result, Err(EligibilityError::Cancelled));
        assert_eq!(paid, limit);
        assert_eq!(last.mutation_revision(), before);
        assert_eq!(read(&last, 21), (Ok(None), 21));
    }

    // A cycle on the full dependency must be reached before a malformed
    // identity, even when the candidate edge precedes the derivation.
    g.add_edge(root, any, rival, 1.).unwrap();
    g.add_edge(root, full, leaf, 1.).unwrap();
    g.add_edge(leaf, full, leaf, 1.).unwrap();
    assert_eq!(
        ineligibility(&g, root),
        Err(EligibilityError::Cycle { node: leaf })
    );
    // A missing revision on the last edge must in turn preempt that cycle.
    g.add_edge(root, revision, missing, 1.).unwrap();
    assert_eq!(
        ineligibility(&g, root),
        Ok(Some(Ineligible::Identity { node: missing }))
    );
}

/// D2 (plan #218, Q3): downstream holders protect their witnesses. Goal `first` offered Results `a` and `b` (held by
/// nothing else). A mention may be either (two `identity` edges: unresolved), and a later Result `c` is derived from
/// the mention and held by another Goal. Closing `first` retires neither witness; a witness the mention cannot be
/// retires; with `c` held by nothing, both retire.
#[test]
fn a_held_result_derived_through_an_unresolved_mention_holds_every_witness() {
    let prov = || qlm_wgraph::Provenance {
        mode: qlm_wgraph::Mode::Verified,
        by: None,
        op: "test".into(),
    };
    let build = |witnesses: &[usize], held: bool| {
        let (mut g, [first, a, b, c, _]) = result_graph();
        let cand = g.types.id(names::CANDIDATE);
        let from = g.types.id(names::DERIVED_FROM);
        let is = g.types.id(names::IDENTITY);
        for n in [a, b] {
            g.add_edge(first, cand, n, 0.5).unwrap();
        }
        let mention = g.add_node(NodeKind::Quantity, prov()).unwrap();
        for &i in witnesses {
            g.add_edge(mention, is, [a, b][i], 0.5).unwrap();
        }
        g.add_edge(c, from, mention, 1.0).unwrap();
        if held {
            let next = g.add_node(NodeKind::Goal, prov()).unwrap();
            g.add_edge(next, cand, c, 1.0).unwrap();
        }
        let items = g.edges(first, cand);
        (lifetime::retiring(&g, first, cand, &items, &[]), [a, b])
    };
    let (retiring, _) = build(&[0, 1], true);
    assert!(
        retiring.is_empty(),
        "both witnesses are held by c: {retiring:?}"
    );
    let (retiring, [_, b]) = build(&[0], true);
    assert_eq!(retiring, vec![b], "the mention cannot be b: only a is held");
    let (retiring, [a, b]) = build(&[0, 1], false);
    assert_eq!(
        retiring,
        vec![a, b],
        "nothing holds c, so nothing holds the witnesses"
    );
}

/// One list of dependency relations, in its order: what a Result was derived from, then a mention's identity
/// candidates. The eligibility rule and the lifetime traversal read it; the commit closure and the write plan's cycle
/// check are to read it.
#[test]
fn each_declared_dependency_has_one_rule() {
    assert_eq!(
        names::DEPENDENCY,
        [
            crate::cycle::identity::IDENTITY_USE,
            names::DERIVED_FROM,
            names::IDENTITY
        ]
    );
    // every dependency relation states its rule, and nothing else has one
    for name in names::DEPENDENCY {
        assert!(
            names::requires(name).is_some(),
            "{name} has no eligibility rule"
        );
    }
    assert_eq!(
        names::requires(names::DERIVED_FROM),
        Some(super::Requires::Every)
    );
    assert_eq!(names::requires(names::IDENTITY), Some(super::Requires::Any));
    assert_eq!(
        names::requires(crate::cycle::identity::IDENTITY_USE),
        Some(super::Requires::Revision)
    );
    assert_eq!(names::requires(names::EXPRESSES), None);
}
