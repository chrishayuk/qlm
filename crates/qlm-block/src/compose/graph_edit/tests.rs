//! Tests of [`super`].
use super::*;
use crate::state::StateBudgets;

fn bare() -> Graph {
    Graph::new()
}

/// Two Tokens, a mention on each (the second identified with a Result), and a Goal: (graph, mentions, the Result,
/// the Goal).
fn with_mentions() -> (Graph, [NodeId; 2], NodeId, NodeId) {
    let mut g = bare();
    g.set_state_budgets(StateBudgets {
        max_nodes: 16,
        max_edges: 16,
        max_dense_values: 4,
    });
    g.add(1);
    g.add(2);
    let t = g.token_nodes().to_vec();
    let (m, _) = (MentionTypes::intern(&mut g), QuantityTypes::intern(&mut g));
    let prov = || crate::state::Provenance {
        mode: Mode::Observed,
        by: None,
        op: "test".into(),
    };
    let a = g.add_node(NodeKind::Quantity, prov()).unwrap();
    let b = g.add_node(NodeKind::Quantity, prov()).unwrap();
    g.add_edge(t[0], m.mentions, a, 1.0).unwrap();
    g.add_edge(t[1], m.mentions, b, 1.0).unwrap();
    let r = g.add_node(NodeKind::Result, prov()).unwrap();
    let set = crate::cycle::GraphWrite::Identity {
        mention: crate::cycle::Place::Node(b),
        candidates: vec![(
            crate::cycle::Place::Node(r),
            1.0,
            crate::cycle::IdentityReason::Said,
        )],
    };
    crate::cycle::apply_writes(&mut g, None, &[set]).unwrap();
    let goal = g.add_node(NodeKind::Goal, prov()).unwrap();
    (g, [a, b], r, goal)
}

fn offer(g: &mut Graph, holder: NodeId, goal: NodeId, candidate: NodeId) {
    let (o, q) = (
        g.types.id(super::super::numeric_step::NUMERIC_OFFER),
        QuantityTypes::intern(g),
    );
    g.add_edge(holder, o, goal, 1.0).unwrap();
    g.add_edge(goal, q.candidate, candidate, 1.0).unwrap();
}

#[test]
fn holder_replacement_reserves_the_entire_candidate_set_before_resolution() {
    use crate::compose::{
        edit_request::{GraphEditError as E, TokenBounds},
        holder_edit::{replace, HolderRef},
    };
    use crate::cycle::{selection::EligibilityError, GraphWrite, IdentityReason, Place};
    let (mut g, [q, _], _, _) = with_mentions();
    let token = g.token_nodes()[1];
    let mut candidates = Vec::new();
    for _ in 0..7 {
        let entity = g
            .add_node(
                NodeKind::Entity,
                crate::state::Provenance {
                    mode: Mode::Supplied,
                    by: None,
                    op: "test".into(),
                },
            )
            .unwrap();
        candidates.push((Place::Node(entity), 1., IdentityReason::Asserted));
    }
    crate::cycle::apply_writes(
        &mut g,
        None,
        &[GraphWrite::Identity {
            mention: Place::Node(token),
            candidates,
        }],
    )
    .unwrap();
    let run = |max_read, max_held, stop| {
        let mut trial = g.clone();
        let (mut read, mut peak, mut calls) = (0, 0, 0);
        let result = replace(
            &mut trial,
            q,
            vec![HolderRef::Existing(token)],
            TokenBounds {
                end: 10,
                spelled: None,
                open_from: 0,
            },
            false,
            &mut |n, h| {
                calls += 1;
                if calls == stop {
                    return Err(EligibilityError::Cancelled);
                }
                if read + n > max_read || h > max_held {
                    return Err(EligibilityError::Budget);
                }
                read += n;
                peak = peak.max(h);
                Ok(())
            },
        );
        if result.is_err() {
            assert_eq!(trial.first_difference(&g, &|_| false), None);
            assert_eq!(trial.mutation_revision(), g.mutation_revision());
        }
        (result, read, peak, calls)
    };
    let (ok, reads, held, calls) = run(u64::MAX, u64::MAX, 0);
    ok.unwrap();
    assert!(reads >= 14 && held >= 7 * 7 + 7);
    run(reads, held, 0).0.unwrap();
    for (r, h) in [(reads - 1, held), (reads, held - 1)] {
        assert_eq!(run(r, h, 0).0, Err(E::Mention(MentionEditError::Budget)));
    }
    for stop in 1..=calls {
        assert_eq!(run(reads, held, stop).0, Err(E::Cancelled));
    }
}
#[test]
fn no_read_holds_nothing() {
    let (g, [a, b], _, _) = with_mentions();
    assert_eq!(
        (held_by_open_read(&g, a), held_by_open_read(&g, b)),
        (None, None)
    );
}

/// An active offer holds only the mentions it read. A shared Result alone
/// cannot identify the use. Removing the offer releases both mentions.
#[test]
fn an_active_offer_holds_its_candidates_and_their_mentions() {
    let (mut g, [a, b], r, goal) = with_mentions();
    let holder = g.token_nodes()[0];
    offer(&mut g, holder, goal, a);
    let by = OpenRead::Offer { goal };
    assert_eq!(
        held_by_open_read(&g, a),
        Some(HeldByOpenRead { mention: a, by })
    );
    assert_eq!(
        held_by_open_read(&g, b),
        None,
        "an unheld mention stays editable"
    );
    let q = QuantityTypes::lookup(&g).unwrap();
    g.add_edge(goal, q.candidate, r, 1.0).unwrap();
    assert_eq!(
        held_by_open_read(&g, b),
        None,
        "another use of the same arithmetic"
    );
    crate::cycle::apply_writes(
        &mut g,
        None,
        &[crate::cycle::GraphWrite::Edge {
            from: crate::cycle::Place::Node(goal),
            relation: crate::cycle::selection::names::DERIVED_FROM.into(),
            to: crate::cycle::Place::Node(b),
            weight: 1.,
        }],
    )
    .unwrap();
    assert_eq!(
        held_by_open_read(&g, b),
        Some(HeldByOpenRead { mention: b, by }),
        "through the offer’s explicit use"
    );
    let o = g
        .types
        .get(super::super::numeric_step::NUMERIC_OFFER)
        .unwrap();
    g.remove_edges(holder, o).unwrap();
    assert_eq!(
        (held_by_open_read(&g, a), held_by_open_read(&g, b)),
        (None, None),
        "expired"
    );
}

/// The read of the current word start, made (its mark on the newest Token) whether or not it kept an offer, holds
/// every mention; a mark on an earlier Token (a word start already passed) holds none.
#[test]
fn the_read_of_the_current_word_start_holds_every_mention() {
    let (mut g, [a, b], _, _) = with_mentions();
    let t = g.token_nodes().to_vec();
    let read = g
        .declare_dense(super::super::numeric_step::NUMERIC_READ, 1)
        .unwrap();
    g.set_dense(t[0], read, &[0.5]).unwrap();
    assert_eq!(held_by_open_read(&g, a), None, "an earlier word start");
    g.set_dense(t[1], read, &[0.0]).unwrap();
    let by = OpenRead::Position { token: t[1] };
    assert_eq!(
        held_by_open_read(&g, a),
        Some(HeldByOpenRead { mention: a, by })
    );
    assert_eq!(
        held_by_open_read(&g, b),
        Some(HeldByOpenRead { mention: b, by })
    );
    // the typed refusal, before anything is written
    let e = set_value_charged(&mut g, a, Value::int(9), &mut |_| Ok(())).unwrap_err();
    assert_eq!(e, MentionEditError::Held(HeldByOpenRead { mention: a, by }));
    assert!(e.to_string().contains(HELD_BY_OPEN_READ));
}
