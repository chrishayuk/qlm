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
