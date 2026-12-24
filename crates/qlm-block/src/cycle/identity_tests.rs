//! [`super`] and [`crate::cycle::GraphWrite::Identity`]: one write sets a mention's whole candidate set, typed
//! refusals leave the graph as it was, and the evidence kind is the edge's declared qualifier.

use super::*;
use crate::cycle::selection::names::{AWAITS, DERIVED_FROM, IDENTITY};
use crate::cycle::{apply_writes, join_scoped, GraphWrite, Place, WriteRefusal};
use qlm_wgraph::{Mode, Predict, Provenance, StateBudgets};

fn prov() -> Provenance {
    Provenance {
        mode: Mode::Supplied,
        by: None,
        op: "test".into(),
    }
}

/// A graph with a Quantity mention, two Results, an Entity and a Sentence; budgets as given.
fn graph(max_edges: usize) -> (Graph, [NodeId; 5]) {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 16,
        max_edges,
        max_dense_values: 0,
    });
    g.add(1);
    let n = |g: &mut Graph, k| g.add_node(k, prov()).unwrap();
    let ids = [
        n(&mut g, NodeKind::Quantity),
        n(&mut g, NodeKind::Result),
        n(&mut g, NodeKind::Result),
        n(&mut g, NodeKind::Entity),
        n(&mut g, NodeKind::Sentence),
    ];
    (g, ids)
}

fn set(mention: NodeId, cands: &[(Place, f64, IdentityReason)]) -> GraphWrite {
    GraphWrite::Identity {
        mention: Place::Node(mention),
        candidates: cands.to_vec(),
    }
}

#[test]
fn one_write_sets_the_whole_set_with_its_reasons_and_resolve_normalises() {
    let (mut g, [m, r1, r2, ..]) = graph(4);
    let w = set(
        m,
        &[
            (Place::Node(r1), 3.0, IdentityReason::Said),
            (Place::Node(r2), 1.0, IdentityReason::Lexical),
        ],
    );
    let out = apply_writes(&mut g, None, &[w]).expect("written");
    assert_eq!(
        out.identities,
        [(
            m,
            vec![
                (r1, 3.0, IdentityReason::Said),
                (r2, 1.0, IdentityReason::Lexical)
            ]
        )]
    );
    let c = candidates(&g, m).unwrap();
    assert_eq!(
        c.iter().map(|c| (c.node, c.reason)).collect::<Vec<_>>(),
        [(r1, IdentityReason::Said), (r2, IdentityReason::Lexical)]
    );
    assert_eq!(
        resolve(&g, m).unwrap(),
        Resolution::Identified(vec![(r1, 0.75), (r2, 0.25)])
    );
}

#[test]
fn a_second_write_replaces_the_set_a_repoint_is_one_intervention_candidate() {
    let (mut g, [m, r1, r2, ..]) = graph(4);
    let first = set(
        m,
        &[
            (Place::Node(r1), 1.0, IdentityReason::Said),
            (Place::Node(r2), 1.0, IdentityReason::Said),
        ],
    );
    apply_writes(&mut g, None, &[first]).unwrap();
    let repoint = set(m, &[(Place::Node(r2), 1.0, IdentityReason::Intervention)]);
    apply_writes(&mut g, None, &[repoint]).unwrap();
    let c = candidates(&g, m).unwrap();
    assert_eq!(c.len(), 1);
    assert_eq!((c[0].node, c[0].reason), (r2, IdentityReason::Intervention));
    assert_eq!(
        resolve(&g, m).unwrap(),
        Resolution::Identified(vec![(r2, 1.0)])
    );
}

#[test]
fn malformed_sets_are_refused_by_cause_and_write_nothing() {
    let (mut g, [m, r1, _, _, sentence]) = graph(4);
    let cases: Vec<(GraphWrite, IdentityRefusal)> = vec![
        (set(m, &[]), IdentityRefusal::Empty),
        (
            set(m, &[(Place::Node(r1), 0.0, IdentityReason::Said)]),
            IdentityRefusal::Weight(0.0),
        ),
        (
            set(m, &[(Place::Node(r1), -1.0, IdentityReason::Said)]),
            IdentityRefusal::Weight(-1.0),
        ),
        (
            set(
                m,
                &[
                    (Place::Node(r1), 1.0, IdentityReason::Said),
                    (Place::Node(r1), 2.0, IdentityReason::Lexical),
                ],
            ),
            IdentityRefusal::Duplicate,
        ),
        (
            set(m, &[(Place::Node(sentence), 1.0, IdentityReason::Lexical)]),
            IdentityRefusal::Kind(NodeKind::Sentence),
        ),
        (
            GraphWrite::Identity {
                mention: Place::Node(r1),
                candidates: vec![(Place::Node(r1), 1.0, IdentityReason::Said)],
            },
            IdentityRefusal::SelfIdentity,
        ),
        (
            GraphWrite::Edge {
                from: Place::Node(m),
                relation: IDENTITY.into(),
                to: Place::Node(r1),
                weight: 1.0,
            },
            IdentityRefusal::NotByEdge,
        ),
    ];
    let len = g.len();
    for (w, want) in cases {
        assert_eq!(
            apply_writes(&mut g, None, &[w]),
            Err(WriteRefusal::Identity(want))
        );
        assert_eq!(g.len(), len);
        assert!(candidates(&g, m).unwrap().is_empty(), "nothing written");
    }
    let nan = set(m, &[(Place::Node(r1), f64::NAN, IdentityReason::Said)]);
    assert!(matches!(
        apply_writes(&mut g, None, &[nan]),
        Err(WriteRefusal::Identity(IdentityRefusal::Weight(_)))
    ));
}

#[test]
fn a_set_that_closes_a_dependency_cycle_is_refused() {
    let (mut g, [m, r1, r2, ..]) = graph(4);
    // r1 is derived from the mention: the mention may not be r1
    let dep = GraphWrite::Edge {
        from: Place::Node(r1),
        relation: DERIVED_FROM.into(),
        to: Place::Node(m),
        weight: 1.0,
    };
    apply_writes(&mut g, None, std::slice::from_ref(&dep)).unwrap();
    let w = set(m, &[(Place::Node(r1), 1.0, IdentityReason::Said)]);
    assert_eq!(apply_writes(&mut g, None, &[w]), Err(WriteRefusal::Cycle));
    // a cycle the list itself closes: r2 -> m planned in the same list as m -> r2
    let list = [
        GraphWrite::Edge {
            from: Place::Node(r2),
            relation: DERIVED_FROM.into(),
            to: Place::Node(m),
            weight: 1.0,
        },
        set(m, &[(Place::Node(r2), 1.0, IdentityReason::Said)]),
    ];
    assert_eq!(apply_writes(&mut g, None, &list), Err(WriteRefusal::Cycle));
    assert!(candidates(&g, m).unwrap().is_empty());
}

#[test]
fn generic_removal_cannot_bypass_the_dependency_cycle_check() {
    let (mut g, [m, r1, ..]) = graph(4);
    let dep = GraphWrite::Edge {
        from: Place::Node(r1),
        relation: DERIVED_FROM.into(),
        to: Place::Node(m),
        weight: 1.0,
    };
    apply_writes(&mut g, None, &[dep]).unwrap();
    let list = [
        GraphWrite::RemoveEdges {
            from: Place::Node(r1),
            relation: DERIVED_FROM.into(),
        },
        set(m, &[(Place::Node(r1), 1.0, IdentityReason::Said)]),
    ];
    assert_eq!(
        apply_writes(&mut g, None, &list),
        Err(WriteRefusal::ProtectedRelation(DERIVED_FROM.into()))
    );
    assert!(candidates(&g, m).unwrap().is_empty());
    assert_eq!(
        apply_writes(&mut g, None, &list[1..]),
        Err(WriteRefusal::Cycle)
    );
}

#[test]
fn a_new_entity_candidate_is_scoped_to_its_settlement() {
    let (mut g, [m, r1, ..]) = graph(4);
    // settlement 0 adds a node; settlement 1 introduces an Entity and names it New(0): its own, not settlement 0's
    let first = vec![GraphWrite::Node {
        kind: NodeKind::Event,
        provenance: prov(),
    }];
    let second = vec![
        GraphWrite::Node {
            kind: NodeKind::Entity,
            provenance: prov(),
        },
        set(
            m,
            &[
                (Place::Node(r1), 1.0, IdentityReason::Lexical),
                (Place::New(0), 1.0, IdentityReason::Introduced),
            ],
        ),
    ];
    let list = join_scoped([first.as_slice(), second.as_slice()]).unwrap();
    let out = apply_writes(&mut g, None, &list).expect("written");
    let entity = out.nodes[1].1;
    assert_eq!(out.nodes[1].0, NodeKind::Entity);
    assert_eq!(
        candidates(&g, m)
            .unwrap()
            .iter()
            .map(|c| (c.node, c.reason))
            .collect::<Vec<_>>(),
        [
            (r1, IdentityReason::Lexical),
            (entity, IdentityReason::Introduced)
        ]
    );
    // the same set naming settlement 0's Event would be a kind refusal, so the scoping is what makes it valid
    let wrong = [
        first[0].clone(),
        set(m, &[(Place::New(0), 1.0, IdentityReason::Introduced)]),
    ];
    assert_eq!(
        apply_writes(&mut g, None, &wrong),
        Err(WriteRefusal::Identity(IdentityRefusal::Kind(
            NodeKind::Event
        )))
    );
}

#[test]
fn a_set_over_the_edge_budget_is_refused_and_leaves_the_old_set() {
    // a revision holds its candidates, its mention and its predecessor: one candidate fits in 4, three do not
    let (mut g, [m, r1, r2, e, _]) = graph(4);
    apply_writes(
        &mut g,
        None,
        &[set(m, &[(Place::Node(r1), 1.0, IdentityReason::Said)])],
    )
    .unwrap();
    let three = set(
        m,
        &[
            (Place::Node(r1), 1.0, IdentityReason::Said),
            (Place::Node(r2), 1.0, IdentityReason::Said),
            (Place::Node(e), 1.0, IdentityReason::Lexical),
        ],
    );
    assert_eq!(
        apply_writes(&mut g, None, &[three]),
        Err(WriteRefusal::Budget("max_edges"))
    );
    assert_eq!(
        resolve(&g, m).unwrap(),
        Resolution::Identified(vec![(r1, 1.0)]),
        "the old set is kept"
    );
}

#[test]
fn every_reason_round_trips_through_its_qualifier_and_no_other_name_reads() {
    for r in IdentityReason::ALL {
        assert_eq!(IdentityReason::from_qualifier(r.qualifier()), Some(r));
    }
    assert_eq!(
        IdentityReason::from_qualifier("identity.reason/guessed"),
        None
    );
    // an identity edge that does not head a revision is a read error, never read as unidentified
    let (mut g, [m, r1, ..]) = graph(4);
    let rel = g.types.id(IDENTITY);
    g.add_edge(m, rel, r1, 1.0).unwrap();
    assert_eq!(
        candidates(&g, m),
        Err(IdentityReadError::Head { mention: m })
    );
    // a revision's candidate edge without a declared qualifier is a read error, not a silent default
    let (mut g, [m, r1, r2, ..]) = graph(4);
    apply_writes(
        &mut g,
        None,
        &[set(m, &[(Place::Node(r1), 1.0, IdentityReason::Said)])],
    )
    .unwrap();
    let rev = crate::cycle::identity::revision(&g, m).unwrap().unwrap();
    g.add_edge(rev, rel, r2, 1.0).unwrap();
    assert_eq!(
        candidates(&g, m),
        Err(IdentityReadError::Qualifier {
            mention: m,
            candidate: r2
        })
    );
}

#[test]
fn the_dependency_list_names_derivation_and_identity() {
    assert_eq!(DEPENDENCY, [IDENTITY_USE, DERIVED_FROM, IDENTITY]);
}

fn wait(at: NodeId, scope: NodeId) -> GraphWrite {
    GraphWrite::Pending {
        at: Place::Node(at),
        scope: Place::Node(scope),
        role: PendingRole::Identity,
    }
}

#[test]
fn unexamined_pending_and_identified_never_share_an_encoding() {
    let (mut g, [m, r1, _, _, sentence]) = graph(4);
    assert_eq!(resolve(&g, m).unwrap(), Resolution::Unexamined);
    let out = apply_writes(&mut g, None, &[wait(m, sentence)]).unwrap();
    assert_eq!(out.pending, [(m, sentence, PendingRole::Identity)]);
    assert_eq!(
        resolve(&g, m).unwrap(),
        Resolution::Pending { scope: sentence }
    );
    // binding the identity retires the pending edge in the same write
    let out = apply_writes(
        &mut g,
        None,
        &[set(m, &[(Place::Node(r1), 1.0, IdentityReason::Asserted)])],
    )
    .unwrap();
    assert_eq!(out.bound, [(m, PendingRole::Identity)]);
    assert!(pending(&g, m).unwrap().is_empty());
    assert_eq!(
        resolve(&g, m).unwrap(),
        Resolution::Identified(vec![(r1, 1.0)])
    );
}

#[test]
fn pending_and_binding_in_one_list_leave_the_node_identified() {
    let (mut g, [m, r1, _, _, sentence]) = graph(4);
    let list = [
        wait(m, sentence),
        set(m, &[(Place::Node(r1), 1.0, IdentityReason::Said)]),
    ];
    apply_writes(&mut g, None, &list).unwrap();
    assert_eq!(
        resolve(&g, m).unwrap(),
        Resolution::Identified(vec![(r1, 1.0)])
    );
    assert!(pending(&g, m).unwrap().is_empty());
}

#[test]
fn malformed_pending_writes_are_refused_by_cause_and_write_nothing() {
    let (mut g, [m, r1, r2, e, sentence]) = graph(4);
    // the scope must be a Sentence
    assert_eq!(
        apply_writes(&mut g, None, &[wait(m, e)]),
        Err(WriteRefusal::Identity(IdentityRefusal::ScopeKind(
            NodeKind::Entity
        )))
    );
    // waiting twice for the same role
    apply_writes(&mut g, None, &[wait(m, sentence)]).unwrap();
    assert_eq!(
        apply_writes(&mut g, None, &[wait(m, sentence)]),
        Err(WriteRefusal::Identity(IdentityRefusal::AlreadyPending))
    );
    // an identified node cannot wait for its identity
    apply_writes(
        &mut g,
        None,
        &[set(r2, &[(Place::Node(r1), 1.0, IdentityReason::Said)])],
    )
    .unwrap();
    assert_eq!(
        apply_writes(&mut g, None, &[wait(r2, sentence)]),
        Err(WriteRefusal::Identity(IdentityRefusal::Identified))
    );
    // a pending edge written as a plain edge
    let plain = GraphWrite::Edge {
        from: Place::Node(r1),
        relation: AWAITS.into(),
        to: Place::Node(sentence),
        weight: 1.0,
    };
    assert_eq!(
        apply_writes(&mut g, None, &[plain]),
        Err(WriteRefusal::Identity(IdentityRefusal::NotByEdge))
    );
    assert!(pending(&g, r1).unwrap().is_empty() && pending(&g, r2).unwrap().is_empty());
    assert_eq!(pending(&g, m).unwrap(), [(PendingRole::Identity, sentence)]);
}

#[test]
fn a_pending_edge_without_a_declared_role_is_a_read_error() {
    let (mut g, [m, _, _, _, sentence]) = graph(4);
    let rel = g.types.id(AWAITS);
    g.add_edge(m, rel, sentence, 1.0).unwrap();
    assert_eq!(
        resolve(&g, m),
        Err(IdentityReadError::Role {
            node: m,
            scope: sentence
        })
    );
    for r in PendingRole::ALL {
        assert_eq!(PendingRole::from_qualifier(r.qualifier()), Some(r));
    }
}

#[test]
fn large_weights_keep_their_ratio_and_an_unrepresentable_ratio_is_refused() {
    let (mut g, [m, r1, r2, e, _]) = graph(4);
    let equal = set(
        m,
        &[
            (Place::Node(r1), f64::MAX, IdentityReason::Said),
            (Place::Node(r2), f64::MAX, IdentityReason::Said),
        ],
    );
    apply_writes(&mut g, None, &[equal]).unwrap();
    assert_eq!(
        resolve(&g, m).unwrap(),
        Resolution::Identified(vec![(r1, 0.5), (r2, 0.5)])
    );
    let unequal = set(
        m,
        &[
            (Place::Node(r1), f64::MAX, IdentityReason::Said),
            (Place::Node(r2), f64::MAX / 4.0, IdentityReason::Said),
        ],
    );
    apply_writes(&mut g, None, &[unequal]).unwrap();
    assert_eq!(
        resolve(&g, m).unwrap(),
        Resolution::Identified(vec![(r1, 0.8), (r2, 0.2)])
    );
    // a share that would underflow to zero is refused, never silently dropped
    let lost = set(
        m,
        &[
            (Place::Node(r1), f64::MAX, IdentityReason::Said),
            (Place::Node(e), f64::MIN_POSITIVE, IdentityReason::Lexical),
        ],
    );
    assert_eq!(
        apply_writes(&mut g, None, &[lost]),
        Err(WriteRefusal::Identity(IdentityRefusal::Unrepresentable))
    );
    assert_eq!(
        resolve(&g, m).unwrap(),
        Resolution::Identified(vec![(r1, 0.8), (r2, 0.2)]),
        "the old set is kept"
    );
}

#[test]
fn an_absent_or_non_token_accepted_word_is_a_typed_refusal_with_the_graph_unchanged() {
    let (mut g, [m, r1, ..]) = graph(4);
    let w = set(m, &[(Place::Token, 1.0, IdentityReason::Said)]);
    let len = g.len();
    for token in [Some(999), Some(r1), None] {
        assert_eq!(
            apply_writes(&mut g, token, std::slice::from_ref(&w)),
            Err(WriteRefusal::NoToken)
        );
        assert_eq!(g.len(), len);
        assert_eq!(resolve(&g, m).unwrap(), Resolution::Unexamined);
    }
    let t = *g.token_nodes().last().unwrap();
    apply_writes(&mut g, Some(t), &[w]).expect("a real Token is accepted");
    assert_eq!(
        resolve(&g, m).unwrap(),
        Resolution::Identified(vec![(t, 1.0)])
    );
}

/// S3 §3 (LI-9): a consumer pins the identity revision it read; a re-point supersedes it, so the consumer is not
/// eligible, while the pin still names what it read and the history keeps the old set.
#[test]
fn a_consumer_pins_the_revision_it_read_and_a_repoint_makes_it_ineligible() {
    use crate::cycle::identity::{history, revision, revision_candidates};
    use crate::cycle::selection::is_eligible;
    let (mut g, [m, r1, r2, ..]) = graph(8);
    apply_writes(
        &mut g,
        None,
        &[set(m, &[(Place::Node(r1), 1.0, IdentityReason::Said)])],
    )
    .unwrap();
    let first = revision(&g, m).unwrap().expect("a revision");
    // a consumer derived from the mention pins its current revision, reported beside the edge
    let out = apply_writes(
        &mut g,
        None,
        &[
            GraphWrite::Node {
                kind: NodeKind::Result,
                provenance: prov(),
            },
            GraphWrite::Edge {
                from: Place::New(0),
                relation: DERIVED_FROM.into(),
                to: Place::Node(m),
                weight: 1.0,
            },
        ],
    )
    .unwrap();
    let c = out.nodes[0].1;
    assert_eq!(out.pins, [(c, first)]);
    assert!(is_eligible(&g, c).unwrap());
    // the re-point: a new revision supersedes the one the consumer read
    let out = apply_writes(
        &mut g,
        None,
        &[set(
            m,
            &[(Place::Node(r2), 1.0, IdentityReason::Intervention)],
        )],
    )
    .unwrap();
    let second = revision(&g, m).unwrap().unwrap();
    assert_eq!(out.revisions, [(m, second)]);
    assert_ne!(second, first);
    assert_eq!(targets(&g, m), [r2]);
    assert!(
        !is_eligible(&g, c).unwrap(),
        "computed under the old referent: no stale ownership"
    );
    // Detaching the original witnesses would falsely revive this consumer.
    let clear = GraphWrite::RemoveEdges {
        from: Place::Node(c),
        relation: DERIVED_FROM.into(),
    };
    assert_eq!(
        apply_writes(&mut g, None, &[clear]),
        Err(WriteRefusal::ProtectedRelation(DERIVED_FROM.into()))
    );
    assert!(!is_eligible(&g, c).unwrap());
    // history: the pin still names the revision read, which keeps its set
    let read: Vec<NodeId> = g
        .edges(c, g.types.get(DERIVED_FROM).unwrap())
        .iter()
        .map(|e| e.dst)
        .collect();
    assert!(read.contains(&first) && !read.contains(&second));
    assert_eq!(history(&g, m).unwrap(), [second, first]);
    let old: Vec<NodeId> = revision_candidates(&g, m, first)
        .unwrap()
        .iter()
        .map(|c| c.node)
        .collect();
    assert_eq!(old, [r1]);
    // a consumer written after the re-point pins the new revision and is eligible
    let out = apply_writes(
        &mut g,
        None,
        &[
            GraphWrite::Node {
                kind: NodeKind::Result,
                provenance: prov(),
            },
            GraphWrite::Edge {
                from: Place::New(0),
                relation: DERIVED_FROM.into(),
                to: Place::Node(m),
                weight: 1.0,
            },
        ],
    )
    .unwrap();
    assert_eq!(out.pins, [(out.nodes[0].1, second)]);
    assert!(is_eligible(&g, out.nodes[0].1).unwrap());
}

/// A dependency edge to a node with no identity pins nothing.
#[test]
fn an_unidentified_source_is_not_pinned() {
    let (mut g, [m, r1, ..]) = graph(8);
    let out = apply_writes(
        &mut g,
        None,
        &[GraphWrite::Edge {
            from: Place::Node(r1),
            relation: DERIVED_FROM.into(),
            to: Place::Node(m),
            weight: 1.0,
        }],
    )
    .unwrap();
    assert!(out.pins.is_empty());
}
#[test]
fn pending_focus_blocks_both_an_older_namesake_and_a_sole_label_until_binding() {
    use crate::slots::support::{focus_set, read_scope, FocusSet};
    for older in [false, true] {
        let (mut g, [_, _, _, e, scope]) = graph(12);
        let key = g.types.id(crate::cycle::ENTITY_WORD);
        g.set_attr(e, key, qlm_alu::Value::int(1)).unwrap();
        let old = g.token_nodes()[0];
        let bind = |t| set(t, &[(Place::Node(e), 1., IdentityReason::Lexical)]);
        if older {
            apply_writes(&mut g, None, &[bind(old)]).unwrap();
        }
        let referents = |mention| FocusSet::Referents {
            mention,
            members: vec![(e, 1.)],
        };
        assert_eq!(
            focus_set(&g, &g.token_sequence().unwrap(), 1).unwrap(),
            referents(older.then_some(old))
        );
        g.add(1);
        let current = g.token_nodes()[1];
        let rel = g.types.id(qlm_wgraph::sequence::PRECEDES);
        g.add_edge(old, rel, current, 1.).unwrap();
        apply_writes(&mut g, None, &[wait(current, scope)]).unwrap();
        assert_eq!(resolve(&g, current).unwrap(), Resolution::Pending { scope });
        assert_eq!(
            focus_set(&g, &g.token_sequence().unwrap(), 1).unwrap(),
            FocusSet::Waiting
        );
        let blocked = read_scope(&g, &[1], &[], 1).unwrap();
        assert!(blocked.assignments.iter().all(|a| a.starts.is_empty()));
        apply_writes(&mut g, None, &[bind(current)]).unwrap();
        assert_eq!(
            focus_set(&g, &g.token_sequence().unwrap(), 1).unwrap(),
            referents(Some(current))
        );
        assert_eq!(
            read_scope(&g, &[1], &[], 1).unwrap().assignments[0].starts,
            [e]
        );
    }
}

#[test]
fn a_detached_identity_blocks_older_namesakes_in_focus_and_exclusion() {
    use crate::effects::state::names::STATE_OF;
    use crate::slots::support::read_scope;
    let (mut g, [_, _, _, older, _]) = graph(32);
    let latest = g.add_node(NodeKind::Entity, prov()).unwrap();
    let label = g.types.id(crate::cycle::ENTITY_WORD);
    g.set_attr(older, label, qlm_alu::Value::int(1)).unwrap();
    g.set_attr(latest, label, qlm_alu::Value::int(2)).unwrap();
    let old = g.token_nodes()[0];
    g.add(1);
    let current = g.token_nodes()[1];
    let order = g.types.id(qlm_wgraph::sequence::PRECEDES);
    g.add_edge(old, order, current, 1.).unwrap();
    let bind = |t, e| set(t, &[(Place::Node(e), 1., IdentityReason::Asserted)]);
    apply_writes(&mut g, None, &[bind(old, older), bind(current, latest)]).unwrap();
    let check = |g: &Graph, expected: &[NodeId]| {
        let scope = read_scope(g, &[1], &[1], 1).unwrap();
        assert_eq!(scope.assignments[0].starts, expected);
        assert_eq!(scope.exclude, expected);
    };
    check(&g, &[latest]);
    let id = g.types.get(IDENTITY).unwrap();
    let head = revision(&g, current).unwrap().unwrap();
    let owner = g.types.get(STATE_OF).unwrap();
    let mut missing_owner = g.clone();
    assert_eq!(missing_owner.remove_edges(head, owner).unwrap(), 1);
    assert!(read_scope(&missing_owner, &[1], &[], 1).is_err());
    assert!(read_scope(&missing_owner, &[], &[1], 1).is_err());
    assert_eq!(g.remove_edges(current, id).unwrap(), 1);
    check(&g, &[]);
    assert_eq!(
        crate::slots::support::focus_set(&g, &g.token_sequence().unwrap(), 1).unwrap(),
        crate::slots::support::FocusSet::Detached
    );
    assert_eq!(
        read_scope(&g, &[2], &[1], 1),
        Err(crate::slots::SlotWriteError::Dependency)
    );
    assert_eq!(
        read_scope(&g, &[2], &[], 1).unwrap().assignments[0].starts,
        [latest]
    );
    for focus in [[1, 2], [2, 1]] {
        assert_eq!(
            read_scope(&g, &focus, &[], 1),
            Err(crate::slots::SlotWriteError::Dependency)
        );
    }
    let inactive = read_scope(&g, &[1, 99], &[], 1).unwrap();
    assert!(inactive.assignments[0].starts.is_empty());
    let field = g
        .types
        .get(crate::slots::versions::names::RELATION)
        .unwrap();
    for raw in [-1, 65536] {
        let mut damaged = g.clone();
        damaged
            .set_attr(head, field, qlm_alu::Value::int(raw))
            .unwrap();
        for (focus, exclude) in [(&[1][..], &[][..]), (&[2][..], &[1][..])] {
            assert_eq!(
                read_scope(&damaged, focus, exclude, 1),
                Err(crate::slots::SlotWriteError::IdentityRead(
                    IdentityReadError::History {
                        mention: current,
                        error: crate::slots::VersionError::NoRelation,
                    }
                ))
            );
        }
    }
    g.add_edge(current, id, head, 1.).unwrap();
    check(&g, &[latest]);
    // LI-1a negative control. With both directions gone, the Token is
    // indistinguishable from surface text that was never identified.
    missing_owner.remove_edges(current, id).unwrap();
    check(&missing_owner, &[older]);
    // An empty reverse relation costs one probe. The detached case also
    // inspects one revision. Both focus and exclusion must pay, before
    // deciding whether the detached occurrence blocks this assignment.
    use crate::cycle::selection::EligibilityError;
    use crate::slots::support::read_scope_charged;
    use crate::slots::SlotWriteError;
    let mut detached = g.clone();
    detached.remove_edges(current, id).unwrap();
    for (doc, count) in [(&missing_owner, 1), (&detached, 2)] {
        for (focus, exclude) in [(&[1][..], &[][..]), (&[2][..], &[1][..])] {
            let mut paid = 0;
            let actual = read_scope_charged(doc, focus, exclude, 1, &mut |n, _| {
                paid += n;
                Ok(())
            });
            assert_eq!(actual, read_scope(doc, focus, exclude, 1));
            assert_eq!(paid, count);
            for err in [EligibilityError::Budget, EligibilityError::Cancelled] {
                let mut left = count - 1;
                let failure = read_scope_charged(doc, focus, exclude, 1, &mut |n, _| {
                    left = left.checked_sub(n).ok_or(err)?;
                    Ok(())
                });
                assert_eq!(failure, Err(SlotWriteError::Eligibility(err)));
            }
        }
    }
}

#[test]
fn detached_history_checks_both_revisions_in_either_arc_order() {
    use crate::effects::state::names::STATE_OF;
    use crate::slots::{
        support::read_scope, versions::names::RELATION, SlotWriteError, VersionError,
    };
    let (mut g, [_, _, _, entity, _]) = graph(32);
    let mention = g.token_nodes()[0];
    let label = g.types.id(crate::cycle::ENTITY_WORD);
    g.set_attr(entity, label, qlm_alu::Value::int(2)).unwrap();
    let revisions = [0, 1].map(|_| {
        apply_writes(
            &mut g,
            None,
            &[set(
                mention,
                &[(Place::Node(entity), 1., IdentityReason::Asserted)],
            )],
        )
        .unwrap();
        revision(&g, mention).unwrap().unwrap()
    });
    let id = g.types.get(IDENTITY).unwrap();
    let owner = g.types.get(STATE_OF).unwrap();
    let field = g.types.get(RELATION).unwrap();
    assert_eq!(g.remove_edges(mention, id).unwrap(), 1);
    for [first, second] in [revisions, [revisions[1], revisions[0]]] {
        assert_eq!(
            g.incoming_sources(mention, owner).collect::<Vec<_>>(),
            [first, second]
        );
        assert!(read_scope(&g, &[1], &[], 1).unwrap().assignments[0]
            .starts
            .is_empty());
        assert_eq!(
            read_scope(&g, &[2, 1], &[], 1),
            Err(SlotWriteError::Dependency)
        );
        for bad in revisions {
            for raw in [-1, 65536] {
                let mut damaged = g.clone();
                damaged
                    .set_attr(bad, field, qlm_alu::Value::int(raw))
                    .unwrap();
                for (focus, exclude) in [
                    (&[1][..], &[][..]),
                    (&[1, 2], &[]),
                    (&[2, 1], &[]),
                    (&[2], &[1]),
                ] {
                    assert_eq!(
                        read_scope(&damaged, focus, exclude, 1),
                        Err(SlotWriteError::IdentityRead(IdentityReadError::History {
                            mention,
                            error: VersionError::NoRelation,
                        }))
                    );
                }
                assert_eq!(
                    read_scope(&damaged, &[2], &[], 1),
                    read_scope(&g, &[2], &[], 1)
                );
            }
        }
        assert_eq!(g.remove_edges(first, owner).unwrap(), 1);
        g.add_edge(first, owner, mention, 1.).unwrap();
    }
}

#[test]
fn revisions_are_readable_only_under_their_own_mentions() {
    use crate::cycle::selection::{is_eligible, EligibilityError};
    use crate::effects::state::names::{STATE_OF, VERSION_OF};
    let (mut g, [a, x, y, _, _]) = graph(12);
    let b = g.add_node(NodeKind::Quantity, prov()).unwrap();
    let bind = |m, t| set(m, &[(Place::Node(t), 1., IdentityReason::Said)]);
    apply_writes(&mut g, None, &[bind(a, x), bind(b, y)]).unwrap();
    let ra = revision(&g, a).unwrap().unwrap();
    let rb = revision(&g, b).unwrap().unwrap();
    for (mention, own, foreign, target) in [(a, ra, rb, x), (b, rb, ra, y)] {
        assert_eq!(
            revision_candidates(&g, mention, own).unwrap()[0].node,
            target
        );
        assert_eq!(
            revision_candidates(&g, mention, foreign),
            Err(IdentityReadError::ForeignRevision {
                mention,
                revision: foreign
            })
        );
    }
    for (src, relation, dst) in [(a, IDENTITY, rb), (ra, STATE_OF, b), (ra, VERSION_OF, rb)] {
        let mut broken = g.clone();
        let rel = broken.types.id(relation);
        broken.add_edge(src, rel, dst, 1.).unwrap();
        let err = history(&broken, a).unwrap_err();
        assert_eq!(revision(&broken, a), Err(err));
        assert_eq!(revision_candidates(&broken, a, ra), Err(err));
        assert_eq!(
            is_eligible(&broken, a),
            Err(EligibilityError::Identity(err))
        );
        let count = broken.len();
        assert_eq!(
            apply_writes(&mut broken, None, &[bind(a, y)]).unwrap_err(),
            WriteRefusal::Identity(IdentityRefusal::Malformed(err))
        );
        assert_eq!(broken.len(), count);
        assert_eq!(history(&broken, a), Err(err));
    }
    apply_writes(&mut g, None, &[bind(a, y)]).unwrap();
    assert_eq!(revision_candidates(&g, a, ra).unwrap()[0].node, x);
    assert_eq!(candidates(&g, a).unwrap()[0].node, y);
}

#[test]
fn latest_mixed_identity_blocks_namesakes_and_labels_until_entity_binding() {
    use crate::slots::support::{focus_set, read_scope, FocusSet};
    for older in [false, true] {
        let (mut g, [_, r, _, e, _]) = graph(40);
        let key = g.types.id(crate::cycle::ENTITY_WORD);
        g.set_attr(e, key, qlm_alu::Value::int(1)).unwrap();
        let bind = |t| set(t, &[(Place::Node(e), 1., IdentityReason::Lexical)]);
        if older {
            let old = g.token_nodes()[0];
            apply_writes(&mut g, None, &[bind(old)]).unwrap();
        }
        g.add(1);
        let latest = g.token_nodes()[1];
        let rel = g.types.id(qlm_wgraph::sequence::PRECEDES);
        g.add_edge(g.token_nodes()[0], rel, latest, 1.).unwrap();
        let mixed = set(
            latest,
            &[
                (Place::Node(e), 1., IdentityReason::Lexical),
                (Place::Node(r), 1., IdentityReason::Said),
            ],
        );
        apply_writes(&mut g, None, &[mixed]).unwrap();
        assert_eq!(
            focus_set(&g, &g.token_sequence().unwrap(), 1).unwrap(),
            FocusSet::Waiting
        );
        assert!(read_scope(&g, &[1], &[], 1)
            .unwrap()
            .assignments
            .iter()
            .all(|a| a.starts.is_empty()));
        apply_writes(&mut g, None, &[bind(latest)]).unwrap();
        assert_eq!(
            focus_set(&g, &g.token_sequence().unwrap(), 1).unwrap(),
            FocusSet::Referents {
                mention: Some(latest),
                members: vec![(e, 1.)]
            }
        );
    }
}

#[test]
fn revision_metadata_cannot_be_mutated_before_a_dependency_write() {
    use crate::effects::state::names::{STATE_OF, VERSION_OF};
    let (mut g, [m, r, c, ..]) = graph(8);
    apply_writes(
        &mut g,
        None,
        &[set(m, &[(Place::Node(r), 1., IdentityReason::Said)])],
    )
    .unwrap();
    let rev = revision(&g, m).unwrap().unwrap();
    for (n, relation) in [
        (rev, STATE_OF),
        (m, IDENTITY),
        (rev, IDENTITY),
        (rev, VERSION_OF),
    ] {
        let mut trial = g.clone();
        let writes = [
            GraphWrite::RemoveEdges {
                from: Place::Node(n),
                relation: relation.into(),
            },
            GraphWrite::Edge {
                from: Place::Node(c),
                relation: DERIVED_FROM.into(),
                to: Place::Node(m),
                weight: 1.,
            },
        ];
        let result = apply_writes(&mut trial, None, &writes);
        for (src, name) in [
            (rev, STATE_OF),
            (rev, IDENTITY),
            (rev, VERSION_OF),
            (c, DERIVED_FROM),
        ] {
            let edges = |graph: &Graph| graph.types.get(name).map(|t| graph.edges(src, t));
            assert_eq!(edges(&trial), edges(&g));
        }
        assert_eq!(revision(&trial, m), Ok(Some(rev)));
        assert!(matches!(result, Err(WriteRefusal::Identity(_))));
    }
}

#[test]
fn slot_focus_and_exclusion_follow_the_sequence_between_namesakes() {
    use crate::slots::support::read_scope;
    let (mut g, [_, _, _, a, _]) = graph(40);
    let b = g.add_node(NodeKind::Entity, prov()).unwrap();
    g.add(1);
    let first = g.token_nodes()[0];
    let second = g.token_nodes()[1];
    apply_writes(
        &mut g,
        None,
        &[
            set(first, &[(Place::Node(a), 1., IdentityReason::Lexical)]),
            set(second, &[(Place::Node(b), 1., IdentityReason::Lexical)]),
        ],
    )
    .unwrap();
    let rel = g.types.id(qlm_wgraph::sequence::PRECEDES);
    for (before, after, expected) in [(second, first, a), (first, second, b)] {
        let mut ordered = g.clone();
        ordered.add_edge(before, rel, after, 1.).unwrap();
        let scope = read_scope(&ordered, &[1], &[], 1).unwrap();
        assert_eq!(scope.assignments[0].starts, [expected]);
        assert_eq!(
            read_scope(&ordered, &[], &[1], 1).unwrap().exclude,
            [expected]
        );
    }
    assert!(matches!(
        read_scope(&g, &[1], &[], 1),
        Err(crate::slots::SlotWriteError::Sequence(
            qlm_wgraph::StateError::Malformed(_)
        ))
    ));
}

#[test]
fn generic_removal_cannot_retire_a_pending_role() {
    for bind in [true, false] {
        let (mut g, [m, r, _, _, sentence]) = graph(4);
        apply_writes(&mut g, None, &[wait(m, sentence)]).unwrap();
        let mut writes = vec![GraphWrite::RemoveEdges {
            from: Place::Node(m),
            relation: AWAITS.into(),
        }];
        if bind {
            writes.push(set(m, &[(Place::Node(r), 1.0, IdentityReason::Asserted)]));
        }
        assert_eq!(
            apply_writes(&mut g, None, &writes),
            Err(WriteRefusal::Identity(IdentityRefusal::NotByEdge))
        );
        assert_eq!(
            resolve(&g, m).unwrap(),
            Resolution::Pending { scope: sentence }
        );
        let binding = set(m, &[(Place::Node(r), 1.0, IdentityReason::Asserted)]);
        let out = apply_writes(&mut g, None, &[binding]).unwrap();
        assert_eq!(out.bound, [(m, PendingRole::Identity)]);
    }
}

#[test]
fn validating_the_incoming_use_never_licenses_a_sibling_or_an_any_candidate() {
    use crate::cycle::selection::{ineligibility, EligibilityError};
    use crate::effects::state::names::STATE_OF;
    let (mut g, [a, end, other, _, _]) = graph(32);
    let mut make = || g.add_node(NodeKind::Quantity, prov()).unwrap();
    let b = make();
    let outer = make();
    let identify = |m, d| set(m, &[(Place::Node(d), 1., IdentityReason::Said)]);
    apply_writes(
        &mut g,
        None,
        &[identify(a, end), identify(b, end), identify(outer, other)],
    )
    .unwrap();
    let first = revision(&g, a).unwrap().unwrap();
    let second = revision(&g, b).unwrap().unwrap();
    let through_any = revision(&g, outer).unwrap().unwrap();
    let of = g.types.get(STATE_OF).unwrap();
    let derived = g.types.id(DERIVED_FROM);
    let use_of = g.types.id(IDENTITY_USE);
    for owner in [derived, use_of] {
        let mut valid = g.clone();
        let mut consumer = |m, pin| {
            let c = valid.add_node(NodeKind::Result, prov()).unwrap();
            valid.add_edge(c, owner, m, 1.).unwrap();
            valid.add_edge(c, derived, pin, 1.).unwrap();
            c
        };
        let left = consumer(a, first);
        let right = consumer(b, second);
        let crossed = consumer(a, second);
        // Consumer order and the first error cannot license a crossed pin.
        let compare = |doc: &Graph| {
            use crate::cycle::selection::Eligibility;
            let sequence = [
                left,
                right,
                crossed,
                first,
                through_any,
                outer,
                second,
                left,
            ];
            let mut reverse = sequence;
            reverse.reverse();
            for order in [sequence, reverse] {
                let mut group = Eligibility::new(doc);
                for n in order {
                    assert_eq!(group.inspect(n, &mut |_, _| Ok(())), ineligibility(doc, n));
                }
            }
            for stop in 1..=3 {
                let mut group = Eligibility::new(doc);
                assert_eq!(
                    group.inspect(left, &mut |_, _| Ok(())),
                    ineligibility(doc, left)
                );
                let mut polls = 0;
                let stopped = group.inspect(right, &mut |_, _| {
                    polls += 1;
                    if polls == stop {
                        Err(EligibilityError::Cancelled)
                    } else {
                        Ok(())
                    }
                });
                assert_eq!(stopped, Err(EligibilityError::Cancelled));
                assert_eq!(group.held(), 0);
                assert_eq!(
                    group.inspect(right, &mut |_, _| Ok(())),
                    ineligibility(doc, right)
                );
            }
        };
        compare(&valid);
        for n in [left, right, first, second, through_any, outer] {
            assert_eq!(ineligibility(&valid, n), Ok(None));
        }
        assert!(ineligibility(&valid, crossed).unwrap().is_some());
        // An Any candidate with another mention's head still requires validation.
        let mut foreign = valid.clone();
        let identity = foreign.types.id(IDENTITY);
        foreign.add_edge(other, identity, first, 1.).unwrap();
        for n in [other, through_any, outer] {
            assert!(matches!(
                ineligibility(&foreign, n),
                Err(EligibilityError::Identity(_))
            ));
        }
        compare(&foreign);
        assert_eq!(ineligibility(&foreign, left), Ok(None));
        for duplicate in [a, b] {
            let mut broken = valid.clone();
            broken.add_edge(first, of, duplicate, 1.).unwrap();
            // Both forms of the consumer edge still require a valid revision.
            for n in [a, first, left] {
                assert!(
                    matches!(
                        ineligibility(&broken, n),
                        Err(EligibilityError::Identity(_))
                    ),
                    "node {n}"
                );
            }
            compare(&broken);
            assert_eq!(ineligibility(&broken, right), Ok(None));
        }
        for replacement in [end, other] {
            let mut changed = valid.clone();
            apply_writes(&mut changed, None, &[identify(a, replacement)]).unwrap();
            assert!(ineligibility(&changed, left).unwrap().is_some());
            compare(&changed);
            assert_eq!(ineligibility(&changed, right), Ok(None));
        }
    }
}

#[test]
fn an_endpoint_check_shares_only_the_last_walk_on_the_same_immutable_graph() {
    use crate::cycle::identity::reference::{current, Refusal};
    use crate::cycle::selection::EligibilityError;
    let (mut g, [a, endpoint, rival, _, _]) = graph(32);
    let b = g.add_node(NodeKind::Quantity, prov()).unwrap();
    let rejected = g.add_node(NodeKind::Quantity, prov()).unwrap();
    let different = g.add_node(NodeKind::Quantity, prov()).unwrap();
    let bind = |owner, to| set(owner, &[(Place::Node(to), 1., IdentityReason::Asserted)]);
    apply_writes(
        &mut g,
        None,
        &[
            bind(a, endpoint),
            bind(b, endpoint),
            bind(rejected, endpoint),
            bind(different, rival),
        ],
    )
    .unwrap();
    // Give the second owner real history. Its supersession scan must
    // still be charged and cancellable on a shared endpoint.
    apply_writes(&mut g, None, &[bind(b, endpoint)]).unwrap();
    let reject = g.types.id(crate::cycle::REJECTED);
    for node in [rival, rejected] {
        g.set_attr(node, reject, qlm_alu::Value::Bool(true))
            .unwrap();
    }
    // Equal mutation counters and equal node IDs do not mean the same graph.
    let mut sibling = g.clone();
    g.set_attr(endpoint, reject, qlm_alu::Value::Bool(false))
        .unwrap();
    sibling
        .set_attr(endpoint, reject, qlm_alu::Value::Bool(true))
        .unwrap();
    assert_eq!(g.mutation_revision(), sibling.mutation_revision());
    fn inspect(_: u64, _: u64) -> Result<(), EligibilityError> {
        Ok(())
    }
    let before = g.clone();
    let sibling_before = sibling.clone();
    let mut prior = None;
    let first = || current(&g, a, None, &mut inspect).unwrap();
    let exact = first().target(&mut None, &mut inspect);
    assert_eq!(exact, Ok(endpoint));
    assert_eq!(first().target(&mut prior, &mut inspect), exact);
    let second = || current(&g, b, None, &mut inspect).unwrap();
    let mut full = 0;
    let exact = second().target(&mut None, &mut |n, _| {
        full += n;
        Ok(())
    });
    assert_eq!(exact, Ok(endpoint));
    let mut paid = 0;
    let shared = second().target(&mut prior, &mut |n, _| {
        paid += n;
        Ok(())
    });
    assert_eq!(shared, exact);
    assert!(paid > 0 && paid < full);
    let mut stop = |_, _| Err(EligibilityError::Cancelled);
    let cancelled = second().target(&mut None, &mut stop);
    assert_eq!(
        cancelled,
        Err(Refusal::Eligibility(EligibilityError::Cancelled))
    );
    assert_eq!(second().target(&mut prior, &mut stop), cancelled);
    assert_eq!(second().target(&mut prior, &mut inspect), exact);
    // Even when the endpoint is valid, another owner can independently fail.
    for (graph, owner) in [(&g, rejected), (&g, different), (&sibling, b)] {
        let resolved = || current(graph, owner, None, &mut inspect).unwrap();
        let exact = resolved().target(&mut None, &mut inspect);
        assert!(matches!(exact, Err(Refusal::Ineligible(_))));
        assert_eq!(resolved().target(&mut prior, &mut inspect), exact);
    }
    for (graph, original) in [(&g, &before), (&sibling, &sibling_before)] {
        assert_eq!(graph.first_difference(original, &|_| false), None);
        assert_eq!(graph.mutation_revision(), original.mutation_revision());
    }
}

#[test]
fn validated_successors_match_general_currency_for_every_rejection_pattern() {
    let (mut g, [mention, a, b, _, _]) = graph(128);
    for endpoint in [a, b, b, a, b] {
        apply_writes(
            &mut g,
            None,
            &[set(
                mention,
                &[(Place::Node(endpoint), 1., IdentityReason::Asserted)],
            )],
        )
        .unwrap();
    }
    let chain = history(&g, mention).unwrap();
    assert_eq!(chain.len(), 5);
    let reject = g.types.id(crate::cycle::REJECTED);
    for mask in 0..1 << chain.len() {
        let mut edited = g.clone();
        for (i, &v) in chain.iter().enumerate() {
            if mask & (1 << i) != 0 {
                edited
                    .set_attr(v, reject, qlm_alu::Value::Bool(true))
                    .unwrap();
            }
        }
        let exact = match crate::slots::versions::current_of(&edited, &chain) {
            Ok(Some(v)) if v == chain[0] => Ok(chain.clone()),
            Ok(_) => Err(IdentityReadError::Head { mention }),
            Err(error) => Err(IdentityReadError::History { mention, error }),
        };
        assert_eq!(history(&edited, mention), exact, "mask {mask}");
    }
}

#[test]
fn indexed_history_and_choices_ignore_noise_but_refuse_an_unqualified_choice() {
    let (mut g, [m, r1, r2, _, sentence]) = graph(128);
    for choice in [r1, r2] {
        apply_writes(
            &mut g,
            None,
            &[set(m, &[(Place::Node(choice), 1., IdentityReason::Said)])],
        )
        .unwrap();
    }
    let read = |g: &Graph| {
        let mut visits = Vec::new();
        let mut charge = |reads, held| {
            visits.push((reads, held));
            Ok::<_, IdentityReadError>(())
        };
        let chain = checked_history(g, m, &mut charge).unwrap();
        let rows = chain
            .iter()
            .map(|&v| checked_candidates(g, m, v, &mut charge))
            .collect::<Result<Vec<_>, _>>()?;
        Ok::<_, IdentityReadError>((chain, rows, visits))
    };
    let clean = read(&g).unwrap();
    assert_eq!(clean.1[0][0].node, r2);
    assert_eq!(clean.1[1][0].node, r1);
    let noise = g.types.id("test.unrelated");
    for &source in clean.0.iter().chain([&m]) {
        for _ in 0..17 {
            g.add_edge(source, noise, sentence, 1.).unwrap();
        }
    }
    assert_eq!(read(&g).unwrap(), clean);
    let rel = g.types.id(IDENTITY);
    g.add_edge(clean.0[1], rel, r2, 1.).unwrap();
    assert_eq!(
        read(&g),
        Err(IdentityReadError::Qualifier {
            mention: m,
            candidate: r2
        })
    );
}

#[test]
fn settled_eligibility_expires_on_relationship_and_state_edits() {
    assert_settled_eligibility(false);
}
#[test]
fn fresh_use_and_trigger_proof_matches_cold_eligibility_at_every_cut() {
    assert_settled_eligibility(true);
}
fn assert_settled_eligibility(fresh: bool) {
    use crate::cycle::selection::{ineligibility, verify_writes, Eligibility, EligibilityError};
    let (mut g, [m, r, other, ..]) = graph(30);
    let rejected = g.types.id(crate::cycle::REJECTED);
    let prior = g.types.id(crate::effects::state::names::VERSION_OF);
    let marker = g.types.id("test unrelated");
    apply_writes(
        &mut g,
        None,
        &[set(m, &[(Place::Node(r), 1., IdentityReason::Said)])],
    )
    .unwrap();
    let event = || GraphWrite::Node {
        kind: NodeKind::Event,
        provenance: prov(),
    };
    let mut list = vec![event()];
    if fresh {
        list.push(event());
        list.push(GraphWrite::Edge {
            from: Place::New(0),
            relation: IDENTITY_USE.into(),
            to: Place::Node(m),
            weight: 1.,
        });
    }
    list.push(GraphWrite::Edge {
        from: Place::New(0),
        relation: DERIVED_FROM.into(),
        to: if fresh { Place::New(1) } else { Place::Node(m) },
        weight: 1.,
    });
    let written = apply_writes(&mut g, None, &list).unwrap();
    let c = written.nodes[0].1;
    let revision = written.pins[0].1;
    let measure = |g: &Graph, hit: bool| {
        let mut reads = 0;
        let checked = Eligibility::new(g).checked(c, &mut |r, _| {
            reads += r;
            Ok(())
        });
        assert_eq!(checked, ineligibility(g, c));
        assert_eq!(reads == 1, hit);
        checked
    };
    assert_eq!(measure(&g, false), Ok(None));
    let mut polls = 0;
    let mut good = g.clone();
    verify_writes(&mut good, &written, &Default::default(), &mut |_, _| {
        polls += 1;
        Ok(())
    })
    .unwrap();
    assert!(polls > 4);
    for cut in 1..=polls {
        let mut calls = 0;
        let mut trial = g.clone();
        assert_eq!(
            verify_writes(&mut trial, &written, &Default::default(), &mut |_, _| {
                calls += 1;
                if calls == cut {
                    Err(EligibilityError::Cancelled)
                } else {
                    Ok(())
                }
            }),
            Err(EligibilityError::Cancelled)
        );
        assert_eq!(measure(&trial, false), Ok(None));
    }
    assert_eq!(measure(&good, true), Ok(None));
    if fresh {
        let mut changed = good.clone();
        changed
            .set_attr(written.nodes[1].1, rejected, qlm_alu::Value::Bool(true))
            .unwrap();
        assert!(measure(&changed, false).unwrap().is_some());
        let mut changed = good.clone();
        let usage = changed.types.get(IDENTITY_USE).unwrap();
        changed.remove_edges(c, usage).unwrap();
        assert!(measure(&changed, false).unwrap().is_some());
    }
    good.add_edge(other, marker, r, 1.).unwrap();
    assert_eq!(measure(&good, true), Ok(None));
    let mut changed = good.clone();
    changed
        .set_attr(r, rejected, qlm_alu::Value::Bool(true))
        .unwrap();
    assert!(measure(&changed, false).unwrap().is_some());
    let mut changed = good.clone();
    changed.add_edge(other, prior, m, 1.).unwrap();
    assert_eq!(measure(&changed, false), Ok(None));
    let mut changed = good.clone();
    let use_rel = changed.types.get(DERIVED_FROM).unwrap();
    changed.remove_edges(c, use_rel).unwrap();
    assert_eq!(measure(&changed, false).unwrap().is_some(), fresh);
    let mut changed = good.clone();
    let identity = changed.types.get(IDENTITY).unwrap();
    changed.add_edge(revision, identity, other, 1.).unwrap();
    // Eligibility still has a live first alternative. Decoding the
    // distribution must inspect and refuse the unqualified second one.
    assert_eq!(measure(&changed, false), Ok(None));
    assert!(candidates(&changed, m).is_err());
    let mut changed = good.clone();
    changed.add_edge(m, identity, revision, 1.).unwrap();
    assert!(measure(&changed, false).is_err());
    let mut changed = good.clone();
    apply_writes(
        &mut changed,
        None,
        &[set(
            m,
            &[(Place::Node(other), 1., IdentityReason::Intervention)],
        )],
    )
    .unwrap();
    assert!(measure(&changed, false).unwrap().is_some());
    assert_eq!(measure(&good, true), Ok(None));
    assert_eq!(measure(&g, false), Ok(None));
}

#[test]
fn repeated_uses_in_a_write_list_pin_the_head_at_each_use() {
    for fresh in [false, true] {
        let (mut g, [m, a, b, ..]) = graph(12);
        let mut writes = vec![];
        let mention = if fresh {
            writes.push(GraphWrite::Node {
                kind: NodeKind::Quantity,
                provenance: prov(),
            });
            Place::New(0)
        } else {
            apply_writes(
                &mut g,
                None,
                &[set(m, &[(Place::Node(a), 1., IdentityReason::Said)])],
            )
            .unwrap();
            Place::Node(m)
        };
        let prior = revision(&g, m).unwrap();
        for i in 0..4 {
            if i == 1 || i == 3 {
                writes.push(GraphWrite::Identity {
                    mention: mention.clone(),
                    candidates: vec![(
                        Place::Node(if i == 1 { b } else { a }),
                        1.,
                        IdentityReason::Said,
                    )],
                });
            }
            writes.push(GraphWrite::Node {
                kind: NodeKind::Result,
                provenance: prov(),
            });
            writes.push(GraphWrite::Edge {
                from: Place::New(usize::from(fresh) + i),
                relation: DERIVED_FROM.into(),
                to: mention.clone(),
                weight: 1.,
            });
        }
        let out = apply_writes(&mut g, None, &writes).unwrap();
        let [(owner, first), (_, second)] = out.revisions[..] else {
            panic!("missing revisions")
        };
        let consumers = &out.nodes[usize::from(fresh)..];
        let mut expected = vec![];
        if let Some(old) = prior {
            expected.push((consumers[0].1, old));
        }
        expected.extend([
            (consumers[1].1, first),
            (consumers[2].1, first),
            (consumers[3].1, second),
        ]);
        assert_eq!(out.pins, expected);
        assert_eq!(
            history(&g, owner).unwrap(),
            [Some(second), Some(first), prior]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>()
        );
        for (consumer, head) in expected {
            assert_eq!(
                crate::cycle::selection::is_eligible(&g, consumer).unwrap(),
                head == second
            );
        }
    }
}

// Start at the writer boundary. The post-write cancellation test above
// exercises the complementary part inside the enclosing transaction.
#[test]
fn preflight_shares_head_validation_and_refuses_before_emission() {
    use crate::cycle::{selection::EligibilityError, writes::apply_checked};
    let (mut g, [m, old, new, ..]) = graph(20);
    for dst in [old, new, old] {
        apply_writes(
            &mut g,
            None,
            &[set(m, &[(Place::Node(dst), 1., IdentityReason::Said)])],
        )
        .unwrap();
    }
    let mut list = Vec::new();
    for i in 0..3 {
        list.push(GraphWrite::Node {
            kind: NodeKind::Event,
            provenance: prov(),
        });
        list.push(GraphWrite::Edge {
            from: Place::New(i),
            relation: DERIVED_FROM.into(),
            to: Place::Node(m),
            weight: 1.,
        });
    }
    let trial = |writes: &[GraphWrite], budget: u64, held: u64, cut: usize| {
        let mut copy = g.clone();
        let mut reads = 0;
        let mut peak = 0;
        let mut calls = 0;
        let out = apply_checked(
            &mut copy,
            None,
            writes,
            &mut |n, h| {
                calls += 1;
                if calls == cut {
                    return Err(EligibilityError::Cancelled);
                }
                if reads + n > budget || h > held {
                    return Err(EligibilityError::Budget);
                }
                reads += n;
                peak = peak.max(h);
                Ok(())
            },
            None,
        );
        if let Ok(actual) = &out {
            let mut expected = g.clone();
            let written = apply_writes(&mut expected, None, writes).unwrap();
            assert_eq!(actual, &written);
            assert_eq!(copy.first_difference(&expected, &|_| false), None);
        } else {
            assert_eq!(copy.mutation_revision(), g.mutation_revision());
            assert_eq!(copy.first_difference(&g, &|_| false), None);
        }
        (out, reads, peak, calls)
    };
    let (_, once, _, _) = trial(&list[..2], u64::MAX, u64::MAX, 0);
    let (written, reads, held, calls) = trial(&list, u64::MAX, u64::MAX, 0);
    assert_eq!(written.unwrap().pins.len(), 3);
    assert_eq!(reads, once);
    assert!(reads > 0 && held > 0);
    assert!(trial(&list, reads, held, 0).0.is_ok());
    for (r, h) in [(reads - 1, held), (reads, held - 1)] {
        assert_eq!(
            trial(&list, r, h, 0).0,
            Err(WriteRefusal::Traversal(EligibilityError::Budget))
        );
    }
    for cut in 1..=calls {
        assert_eq!(
            trial(&list, reads, held, cut).0,
            Err(WriteRefusal::Traversal(EligibilityError::Cancelled))
        );
    }
}

#[test]
fn a_leaf_only_needs_currency_after_a_directed_use() {
    use crate::cycle::selection::{apply_verified, ineligibility, Eligibility};
    let (mut g, [m, r, other, ..]) = graph(24);
    let token = g.token_nodes()[0];
    let version = g.types.id(crate::effects::state::names::VERSION_OF);
    g.add_edge(other, version, r, 1.).unwrap();
    apply_writes(
        &mut g,
        None,
        &[set(m, &[(Place::Node(r), 1., IdentityReason::Said)])],
    )
    .unwrap();
    let event = || GraphWrite::Node {
        kind: NodeKind::Event,
        provenance: prov(),
    };
    let mut list = vec![
        event(),
        event(),
        GraphWrite::Edge {
            from: Place::New(0),
            relation: IDENTITY_USE.into(),
            to: Place::Node(m),
            weight: 1.,
        },
        GraphWrite::Edge {
            from: Place::New(0),
            relation: DERIVED_FROM.into(),
            to: Place::New(1),
            weight: 1.,
        },
    ];
    let mut before = g.clone();
    let out = apply_verified(&mut g, token, &list, &mut |_, _| Ok(())).unwrap();
    let root = out.nodes[0].1;
    let check = |g: &Graph, cached: bool, eligible: bool| {
        let mut reads = 0;
        let answer = Eligibility::new(g).checked(root, &mut |r, _| {
            reads += r;
            Ok(())
        });
        assert_eq!(answer, ineligibility(g, root));
        assert_eq!(reads == 1, cached);
        assert_eq!(answer.unwrap().is_none(), eligible);
    };
    check(&g, true, true);
    let rel = g.types.id(DERIVED_FROM);
    g.add_edge(out.nodes[1].1, rel, r, 1.).unwrap();
    check(&g, false, false);
    // The same use in the original list needs the full currency check.
    list.push(GraphWrite::Edge {
        from: Place::New(1),
        relation: DERIVED_FROM.into(),
        to: Place::Node(r),
        weight: 1.,
    });
    apply_verified(&mut before, token, &list, &mut |_, _| Ok(())).unwrap();
    check(&before, false, false);
    before.remove_edges(other, version).unwrap();
    check(&before, false, true);
    let reject = before.types.id(crate::cycle::REJECTED);
    before
        .set_attr(r, reject, qlm_alu::Value::Bool(true))
        .unwrap();
    check(&before, false, false);
}

#[cfg(test)]
#[path = "identity_settlement_tests.rs"]
mod settlement;
