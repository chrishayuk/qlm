//! D2 acceptance (plan #218; guardian.md, "Deferred commitment across steps"): reuse of a said value whose
//! explanations have distinct parents, through the composed session on ordinary input. Equal values, different
//! referents: "3 and 4 and 4" has two 4s, so 3 + 4 is two derivations with different parents, and the said 7 holds
//! both (and their reversed orders). A later read consumes the 7 once, as the mention that stands for every witness;
//! an edit of one 4 makes only what depends on it history, and the shared 7 survives until its last current witness.
use super::*;
use qlm_block::compose::edit_request::GraphEditRequest as R;
use qlm_block::cycle::identity::{candidates, resolve, IdentityReason};
use qlm_block::cycle::selection::{is_eligible, is_held};
use qlm_block::cycle::Resolution;
use qlm_block::quantity::graph::QuantityTypes;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::Mode;

type Session = ComposedSession<Arc<Model>>;

/// Pushes `words`, reading before each; `said` marks the words the session produces (its own output), the rest are
/// stated text.
fn push(s: &mut Session, words: &[&str], said: &[usize]) {
    let end = model().end() as u32;
    for (i, w) in words.iter().enumerate() {
        s.next_log_probs().unwrap();
        let t = if *w == "END" { end } else { id(w) };
        let origin = if said.contains(&i) {
            Mode::Statistical
        } else {
            Mode::Observed
        };
        s.push_unscored_from(t, origin).unwrap();
    }
}

/// The Results the newest saying (the last Token with a said value) expresses, each with the nodes it was derived from.
fn said(s: &Session) -> Vec<(NodeId, Vec<NodeId>)> {
    let g = s.document().graph();
    let t = QuantityTypes::lookup(&g).unwrap();
    let token = *(g.token_nodes().iter())
        .rfind(|&&n| g.attr(n, t.said_value).is_some())
        .unwrap();
    (g.edges(token, t.expresses).iter())
        .map(|e| {
            (
                e.dst,
                g.edges(e.dst, t.derived_from)
                    .iter()
                    .map(|o| o.dst)
                    .collect(),
            )
        })
        .collect()
}

/// The mention nodes by value, in document order.
fn mentions_of(s: &Session, v: i64) -> Vec<NodeId> {
    (s.mentions().iter())
        .filter(|m| m.value == Some(Value::int(v)))
        .map(|m| m.node)
        .collect()
}

#[test]
fn a_said_value_with_distinct_parents_is_reused_once_and_invalidated_per_parent() {
    let mut s = bound_session(false).0;
    push(
        &mut s,
        &["question", ":", "3", "and", "4", "and", "4", "?", "END"],
        &[],
    );
    push(&mut s, &["answer", ":", "7", "END"], &[2]);
    // the said 7's mention is pushed before the closing END: its witnesses are read from the saying
    let first = {
        let g = s.document().graph();
        let t = QuantityTypes::lookup(&g).unwrap();
        let token = g.token_nodes()[11];
        assert_eq!(g.attr(token, t.said_value), Some(&Value::int(7)));
        (g.edges(token, t.expresses).iter())
            .map(|e| {
                (
                    e.dst,
                    g.edges(e.dst, t.derived_from)
                        .iter()
                        .map(|o| o.dst)
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>()
    };
    let [three] = mentions_of(&s, 3)[..] else {
        panic!("one 3")
    };
    let [four_a, four_b] = mentions_of(&s, 4)[..] else {
        panic!("two 4s")
    };
    // two derivations of 7 with different parents (and their reversed orders), all held, none committed
    let parents = |a: NodeId, b: NodeId| {
        (first.iter())
            .filter(|(_, ops)| ops.contains(&a) && ops.contains(&b))
            .count()
    };
    assert_eq!(
        (first.len(), parents(three, four_a), parents(three, four_b)),
        (4, 2, 2)
    );
    push(
        &mut s,
        &["and", "4", "?", "END", "answer", ":", "3", "END"],
        &[6],
    );
    let [seven] = mentions_of(&s, 7)[..] else {
        panic!("one 7")
    };
    let later = said(&s);
    let g = s.document().graph();
    let t = QuantityTypes::lookup(&g).unwrap();
    // the 7 is one mention whose identity is every witness, with the saying's weights, unnormalised, reason Said
    let set = candidates(&g, seven).unwrap();
    let weight = |r: NodeId| {
        g.edges(g.token_nodes()[11], t.expresses)
            .iter()
            .find(|e| e.dst == r)
            .unwrap()
            .weight
    };
    assert_eq!(
        set.iter().map(|c| c.node).collect::<Vec<_>>(),
        first.iter().map(|w| w.0).collect::<Vec<_>>()
    );
    for c in &set {
        assert_eq!((c.weight, c.reason), (weight(c.node), IdentityReason::Said));
        assert!(is_held(&g, c.node), "witness {} stays held", c.node);
        assert_eq!(
            g.attr(c.node, t.committed),
            None,
            "nothing chose witness {}",
            c.node
        );
    }
    let Resolution::Identified(shares) = resolve(&g, seven).unwrap() else {
        panic!("identified")
    };
    assert_eq!(
        shares.iter().map(|x| x.1).sum::<f64>(),
        1.0,
        "total mass is one"
    );
    // the later 3 (7 - 4) is computed from the 7 mention, never from one witness of it
    let from_seven: Vec<(NodeId, Vec<NodeId>)> = (later.iter())
        .filter(|(_, ops)| ops.contains(&seven))
        .cloned()
        .collect();
    assert!(!from_seven.is_empty(), "the later 3 consumes the 7");
    for (r, ops) in &from_seven {
        assert!(
            ops.iter().all(|o| !set.iter().any(|c| c.node == *o)),
            "Result {r} uses the mention, not a witness"
        );
        assert!(is_held(&g, *r) && is_eligible(&g, *r) == Ok(true));
    }
    // evaluated once (constitution rule 4): the later read's 3 + 4 (and 4 + 3) over the earlier question's mentions
    // is each held witness itself: no Result written after a witness has its operation and its operands (reads before
    // the saying derived it too, as offers that expired unheld: those are history, and are not reused)
    let reads = s.reads();
    let first_goal = (reads.iter())
        .find(|r| r.results.iter().any(|x| x.0 == first[0].0))
        .unwrap()
        .goal;
    let offered: Vec<NodeId> = (reads.iter().filter(|r| r.goal > first_goal))
        .flat_map(|r| r.results.iter().map(|x| x.0))
        .collect();
    for (w, ops) in &first {
        let op = &g.provenance(*w).unwrap().op;
        let copies = (g.nodes_of(qlm_wgraph::NodeKind::Result).into_iter())
            .filter(|&r| r > *w && &g.provenance(r).unwrap().op == op)
            .filter(|&r| (g.edges(r, t.derived_from).iter().map(|e| e.dst)).eq(ops.iter().copied()))
            .count();
        assert_eq!(copies, 0, "no re-execution of witness {w}");
        assert!(
            offered.contains(w),
            "witness {w} is the later read's own derivation: {offered:?}"
        );
    }
    let using = |n: NodeId| {
        (from_seven.iter())
            .filter(|(_, ops)| ops.contains(&n))
            .map(|x| x.0)
            .collect::<Vec<_>>()
    };
    let (via_a, via_b) = (using(four_a), using(four_b));
    assert!(
        !via_a.is_empty() && !via_b.is_empty(),
        "7 - 4 from each earlier 4"
    );
    let witnesses_of = |n: NodeId| {
        (first.iter())
            .filter(|(_, ops)| ops.contains(&n))
            .map(|x| x.0)
            .collect::<Vec<_>>()
    };
    drop(g);
    // an edit of the second 4: only what depends on it is history
    s.apply_graph_edit(R::MentionValue {
        mention: four_b,
        value: "5".parse().unwrap(),
    })
    .unwrap();
    {
        let g = s.document().graph();
        for w in witnesses_of(four_b) {
            assert_eq!(
                is_eligible(&g, w),
                Ok(false),
                "witness {w} used the edited 4"
            );
            assert!(is_held(&g, w), "history stays held: {w}");
        }
        for w in witnesses_of(four_a) {
            assert_eq!(
                is_eligible(&g, w),
                Ok(true),
                "witness {w} is independent of the edit"
            );
        }
        assert_eq!(
            is_eligible(&g, seven),
            Ok(true),
            "the shared 7 keeps a current witness"
        );
        for r in &via_b {
            assert_eq!(
                is_eligible(&g, *r),
                Ok(false),
                "{r} used the edited 4 directly"
            );
        }
        for r in &via_a {
            assert_eq!(
                is_eligible(&g, *r),
                Ok(true),
                "{r} depends on the 7 and the other 4 only"
            );
        }
    }
    // an edit of the 3: every witness of the 7 is history, so the 7 and everything computed from it is too
    s.apply_graph_edit(R::MentionValue {
        mention: three,
        value: "2".parse().unwrap(),
    })
    .unwrap();
    let g = s.document().graph();
    for (w, _) in &first {
        assert_eq!(is_eligible(&g, *w), Ok(false));
        assert!(is_held(&g, *w), "history stays held: {w}");
    }
    assert_eq!(
        is_eligible(&g, seven),
        Ok(false),
        "no current witness is left"
    );
    for (r, _) in &from_seven {
        assert_eq!(
            is_eligible(&g, *r),
            Ok(false),
            "{r} was computed from the 7"
        );
    }
    drop(g);
    assert_eq!(s.replay_difference().unwrap(), None);
}

/// A read's account (`reads()`) is bounded by its Goal's record count (`QuantityTypes::records`). On reads that
/// reuse nothing, that is exactly the id-order rule it replaces: a candidate Result written after the Goal is the
/// read's own, every other candidate is an operand.
#[test]
fn the_record_boundary_classifies_fresh_reads_as_id_order_did() {
    let mut s = bound_session(false).0;
    push(
        &mut s,
        &["question", ":", "3", "and", "4", "?", "END", "answer", ":"],
        &[],
    );
    s.next_log_probs().unwrap();
    let reads = s.reads();
    assert!(!reads.is_empty());
    let mut compared = 0;
    for r in &reads {
        let g = s.document().graph();
        let t = QuantityTypes::lookup(&g).unwrap();
        // the candidates as the read wrote them (the live Goal keeps them; an expired one keeps its asked only)
        let all: Vec<NodeId> = (r.operands.iter().copied())
            .chain(r.results.iter().map(|x| x.0))
            .collect();
        let by_id: Vec<NodeId> = (all.iter().copied())
            .filter(|&n| n > r.goal && g.kind(n) == Some(qlm_wgraph::NodeKind::Result))
            .collect();
        assert_eq!(
            r.results.iter().map(|x| x.0).collect::<Vec<_>>(),
            by_id,
            "read at Goal {}",
            r.goal
        );
        assert!(
            g.attr(r.goal, t.records).is_some(),
            "every read's Goal records its boundary"
        );
        compared += all.len();
    }
    assert!(compared > 0, "the reads had candidates to classify");
}

// ---- D2 acceptance with supplied state (owner ruling, 19 Dec; infrastructure acceptance, not D2's production reversal,
// which stays open until S3 constructs holders from text and L1 reads them) ----

/// Fixture words for the holders: ids outside the synthetic model's named vocabulary, pushed as stated text.
const TOM: u32 = 22;
const LILY: u32 = 23;
const SAM: u32 = 24;

fn supplied() -> qlm_wgraph::Provenance {
    qlm_wgraph::Provenance {
        mode: Mode::Supplied,
        by: None,
        op: "d2-fixture".into(),
    }
}

/// Writes, through C1 with supplied provenance, each name Token's identity (its Entity) and each mention's holder edges.
fn hold(s: &Session, names: &[(NodeId, u32)], held: &[(NodeId, &[NodeId])]) {
    use qlm_block::cycle::{apply_writes, GraphWrite, Place};
    let mut w = Vec::new();
    for (index, &(token, word)) in names.iter().enumerate() {
        w.push(GraphWrite::Node {
            kind: qlm_wgraph::NodeKind::Entity,
            provenance: supplied(),
        });
        w.push(GraphWrite::Attr {
            at: Place::New(index),
            name: qlm_block::cycle::ENTITY_WORD.into(),
            value: Value::int(word as i64),
        });
        w.push(GraphWrite::Identity {
            mention: Place::Node(token),
            candidates: vec![(Place::New(index), 1.0, IdentityReason::Asserted)],
        });
    }
    for &(m, tokens) in held {
        w.push(GraphWrite::RemoveEdges {
            from: Place::Node(m),
            relation: qlm_block::quantity::graph::names::HOLDER.into(),
        });
        w.extend(tokens.iter().map(|&t| GraphWrite::Edge {
            from: Place::Node(m),
            relation: qlm_block::quantity::graph::names::HOLDER.into(),
            to: Place::Node(t),
            weight: 1.0,
        }));
    }
    apply_writes(&mut s.document().graph_mut(), None, &w).unwrap();
}

/// The posterior identity of `mention` under its holders' evidence: the one rule (cycle::identity::posterior) with
/// the holder likelihood.
fn by_holders(
    s: &Session,
    mention: NodeId,
    floor: f64,
) -> Result<
    Vec<(NodeId, f64)>,
    qlm_block::cycle::identity::PosteriorError<qlm_block::quantity::holders::HoldersError>,
> {
    use qlm_block::cycle::identity::{posterior, ReweightPolicy};
    use qlm_block::quantity::holders::{holders, likelihood};
    let g = s.document().graph();
    let of = holders(&g, mention).unwrap();
    let policy = ReweightPolicy::new(floor).unwrap();
    posterior(&g, mention, &policy, |w| likelihood(&g, w, &of))
}

#[test]
fn supplied_holder_evidence_reverses_the_weaker_witness_of_a_said_value_and_nothing_else_moves() {
    let mut s = bound_session(false).0;
    let end = model().end() as u32;
    for t in [TOM, LILY, SAM, end] {
        s.next_log_probs().unwrap();
        s.push_unscored_from(t, Mode::Observed).unwrap();
    }
    let names: Vec<(NodeId, u32)> = {
        let g = s.document().graph();
        let n = g.token_nodes();
        vec![(n[0], TOM), (n[1], LILY), (n[2], SAM)]
    };
    let (tom, lily, sam) = (names[0].0, names[1].0, names[2].0);
    push(
        &mut s,
        &[
            "question", ":", "3", "and", "4", "and", "4", "and", "4", "?", "END",
        ],
        &[],
    );
    push(&mut s, &["answer", ":", "7", "END"], &[2]);
    push(&mut s, &["and", "3", "?", "END"], &[]);
    let three = mentions_of(&s, 3)[0];
    let [four_a, four_b, four_c] = mentions_of(&s, 4)[..] else {
        panic!("three 4s")
    };
    let [seven] = mentions_of(&s, 7)[..] else {
        panic!("one 7")
    };
    // Tom holds the 3, Lily the first two 4s, Sam the third
    hold(
        &s,
        &names,
        &[
            (three, &[tom][..]),
            (four_a, &[lily][..]),
            (four_b, &[lily][..]),
            (four_c, &[sam][..]),
        ],
    );
    let (prior, by_sam, len) = {
        let g = s.document().graph();
        let Resolution::Identified(prior) = resolve(&g, seven).unwrap() else {
            panic!("the 7 is identified with its witnesses")
        };
        let derived = |r: NodeId| -> Vec<NodeId> {
            let t = QuantityTypes::lookup(&g).unwrap();
            g.edges(r, t.derived_from).iter().map(|e| e.dst).collect()
        };
        let by_sam: Vec<bool> = prior
            .iter()
            .map(|&(w, _)| derived(w).contains(&four_c))
            .collect();
        (prior, by_sam, g.len())
    };
    assert_eq!(prior.len(), 6, "3 + each 4, in both orders");
    let mass = |shares: &[(NodeId, f64)], sam_side: bool| -> f64 {
        (shares.iter().zip(&by_sam))
            .filter(|(_, &b)| b == sam_side)
            .map(|(x, _)| x.1)
            .sum()
    };
    // the weaker reading: Tom's 3 with Sam's 4 (a third of the prior)
    assert!(mass(&prior, true) < 0.5, "{prior:?}");
    // "Tom and Sam have 7": the weaker reading reverses
    hold(&s, &[], &[(seven, &[tom, sam][..])]);
    let post = by_holders(&s, seven, 1e-3).unwrap();
    assert!(mass(&post, true) >= 0.99, "{post:?}");
    assert_eq!(
        post.iter().map(|x| x.0).collect::<Vec<_>>(),
        prior.iter().map(|x| x.0).collect::<Vec<_>>()
    );
    // deterministic, derived, stored nowhere
    assert_eq!(by_holders(&s, seven, 1e-3).unwrap(), post);
    assert_eq!(s.document().graph().len(), len);
    // the edit pair: "Tom and Lily have 7" leaves the stronger reading where it was, and stronger
    hold(&s, &[], &[(seven, &[tom, lily][..])]);
    let other = by_holders(&s, seven, 1e-3).unwrap();
    assert!(
        mass(&other, false) >= 0.99 && mass(&other, true) <= 0.01,
        "{other:?}"
    );
    // a sham: evidence consistent with every witness moves nothing
    hold(&s, &[], &[(seven, &[tom, lily, sam][..])]);
    assert_eq!(by_holders(&s, seven, 1e-3).unwrap(), prior);
    // value-only evidence ("they have 7", no holder): nothing moves
    hold(&s, &[], &[(seven, &[][..])]);
    assert_eq!(by_holders(&s, seven, 1e-3).unwrap(), prior);
    // a floor of zero: inconsistent witnesses keep share zero in place; evidence no witness meets is Unsupported
    hold(&s, &[], &[(seven, &[tom, sam][..])]);
    let hard = by_holders(&s, seven, 0.0).unwrap();
    assert!(
        (hard.iter().zip(&by_sam)).all(|(x, &b)| (x.1 > 0.0) == b),
        "{hard:?}"
    );
    hold(&s, &[], &[(seven, &[lily][..])]);
    assert_eq!(
        by_holders(&s, seven, 0.0),
        Err(qlm_block::cycle::identity::PosteriorError::Unsupported(
            seven
        ))
    );
    // reweighting commits and retires nothing: every witness is still held, eligible and uncommitted
    let g = s.document().graph();
    let t = QuantityTypes::lookup(&g).unwrap();
    for &(w, _) in &prior {
        assert!(
            is_held(&g, w) && is_eligible(&g, w) == Ok(true),
            "witness {w}"
        );
        assert_eq!(g.attr(w, t.committed), None);
    }
}

#[test]
fn graph_dependence_001_reuse() {
    use super::score::{compare, measure, Expect};
    let run = |edit: bool| {
        measure(|| {
            let mut s = bound_session(false).0;
            push(
                &mut s,
                &["question", ":", "3", "and", "4", "and", "4", "?", "END"],
                &[],
            );
            push(&mut s, &["answer", ":", "7", "END"], &[2]);
            let parents = said(&s);
            let fours = mentions_of(&s, 4);
            assert_eq!((parents.len(), fours.len()), (4, 2));
            if edit {
                s.apply_graph_edit(R::MentionValue {
                    mention: fours[1],
                    value: Value::int(5),
                })
                .unwrap();
            }
            for (r, ops) in &parents {
                let g = s.document().graph();
                assert_eq!(is_eligible(&g, *r), Ok(!edit || !ops.contains(&fours[1])));
            }
            push(&mut s, &["and", "4", "?", "END", "answer", ":"], &[]);
            let p = s.next_log_probs().unwrap();
            push(&mut s, &["3", "END"], &[0]);
            let seven = mentions_of(&s, 7)[0];
            let via = said(&s)
                .into_iter()
                .filter(|(_, ops)| ops.contains(&seven))
                .collect::<Vec<_>>();
            assert!(!via.is_empty());
            assert_eq!(s.replay_difference().unwrap(), None);
            (
                vec![p],
                serde_json::json!({"parents":parents,"via":via,"seven":seven,"edit":edit,"work":s.step_costs().work}),
            )
        })
    };
    compare(
        "reuse/replace-second-parent",
        &[id("3")],
        &run(false),
        &run(true),
        Expect::Directions(&[true]),
    );
}
