//! [`super::holders`], [`super::consistent`] and the posterior rule over them.
use super::*;
use crate::cycle::identity::{
    posterior, IdentityReason, PendingRole, PosteriorError, ReweightPolicy,
};
use crate::cycle::{apply_writes, GraphWrite, Place};
use qlm_wgraph::{Mode, Predict, Provenance, StateBudgets};

fn prov() -> Provenance {
    Provenance {
        mode: Mode::Supplied,
        by: None,
        op: "test".into(),
    }
}

/// Three Tokens (ids 0..3), a Sentence, and quantity mentions of the given count.
fn graph(quantities: usize) -> (Graph, Vec<NodeId>, NodeId, Vec<NodeId>) {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 64,
        max_edges: 64,
        max_dense_values: 0,
    });
    for w in [1, 2, 3] {
        g.add(w);
    }
    let tokens = g.token_nodes().to_vec();
    let sentence = g.add_node(NodeKind::Sentence, prov()).unwrap();
    let qs = (0..quantities)
        .map(|_| g.add_node(NodeKind::Quantity, prov()).unwrap())
        .collect();
    (g, tokens, sentence, qs)
}

fn name(g: &mut Graph, token: NodeId, word: u32) -> NodeId {
    let writes = [
        GraphWrite::Node {
            kind: NodeKind::Entity,
            provenance: prov(),
        },
        GraphWrite::Attr {
            at: Place::New(0),
            name: crate::cycle::ENTITY_WORD.into(),
            value: qlm_alu::Value::int(word as i64),
        },
        GraphWrite::Identity {
            mention: Place::Node(token),
            candidates: vec![(Place::New(0), 1.0, IdentityReason::Asserted)],
        },
    ];
    apply_writes(g, None, &writes).unwrap().nodes[0].1
}

fn held_by(m: NodeId, t: NodeId) -> GraphWrite {
    GraphWrite::Edge {
        from: Place::Node(m),
        relation: names::HOLDER.into(),
        to: Place::Node(t),
        weight: 1.0,
    }
}

#[test]
fn joint_holders_are_all_returned_in_edge_order_with_resolves_shares() {
    let (mut g, tk, _, q) = graph(1);
    let first = name(&mut g, tk[0], 1);
    let second = name(&mut g, tk[1], 2);
    let mut w = Vec::new();
    w.extend([held_by(q[0], tk[0]), held_by(q[0], tk[1])]);
    apply_writes(&mut g, None, &w).unwrap();
    let hs = holders(&g, q[0]).unwrap();
    assert_eq!(
        hs.iter().map(|h| h.token).collect::<Vec<_>>(),
        [tk[0], tk[1]]
    );
    assert_eq!(hs[0].referents, [(first, 1.0)]);
    assert_eq!(hs[1].referents, [(second, 1.0)]);
    // no holder said: none, not an error
    let (g2, _, _, q2) = graph(1);
    assert_eq!(holders(&g2, q2[0]), Ok(vec![]));
}

#[test]
fn repointing_the_holders_token_moves_the_holder() {
    let (mut g, tk, _, q) = graph(1);
    let first = name(&mut g, tk[0], 1);
    let w = [held_by(q[0], tk[0])];
    apply_writes(&mut g, None, &w).unwrap();
    assert_eq!(holders(&g, q[0]).unwrap()[0].referents, [(first, 1.0)]);
    let second = name(&mut g, tk[0], 2);
    assert_ne!(first, second);
    assert_eq!(holders(&g, q[0]).unwrap()[0].referents, [(second, 1.0)]);
}

#[test]
fn an_unidentified_pending_or_non_token_holder_is_a_typed_refusal() {
    let (mut g, tk, sentence, q) = graph(3);
    let w = [
        held_by(q[0], tk[0]),
        held_by(q[1], tk[1]),
        GraphWrite::Pending {
            at: Place::Node(tk[1]),
            scope: Place::Node(sentence),
            role: PendingRole::Identity,
        },
        held_by(q[2], sentence),
    ];
    apply_writes(&mut g, None, &w).unwrap();
    assert_eq!(
        holders(&g, q[0]),
        Err(HoldersError::Unidentified { token: tk[0] })
    );
    assert_eq!(
        holders(&g, q[1]),
        Err(HoldersError::Pending {
            token: tk[1],
            scope: sentence
        })
    );
    assert_eq!(
        holders(&g, q[2]),
        Err(HoldersError::NotToken { node: sentence })
    );
}

#[test]
fn a_holder_whose_referent_is_not_an_entity_is_refused() {
    let (mut g, tk, _, q) = graph(1);
    let w = [
        GraphWrite::Node {
            kind: NodeKind::Result,
            provenance: prov(),
        },
        GraphWrite::Identity {
            mention: Place::Node(tk[0]),
            candidates: vec![(Place::New(0), 1.0, IdentityReason::Said)],
        },
        held_by(q[0], tk[0]),
    ];
    let r = apply_writes(&mut g, None, &w).unwrap().nodes[0].1;
    assert_eq!(
        holders(&g, q[0]),
        Err(HoldersError::NotEntity {
            token: tk[0],
            node: r
        })
    );
}

/// Two operand mentions held by Tokens 0 and 1, a Result derived from them, and a total mention identified with it.
fn witness() -> (Graph, Vec<NodeId>, NodeId, NodeId) {
    let (mut g, tk, _, q) = graph(3);
    for (i, &t) in tk.iter().enumerate() {
        name(&mut g, t, i as u32 + 1);
    }
    let mut w = Vec::new();
    w.extend([held_by(q[0], tk[0]), held_by(q[1], tk[1])]);
    w.push(GraphWrite::Node {
        kind: NodeKind::Result,
        provenance: prov(),
    });
    for &o in &q[..2] {
        w.push(GraphWrite::Edge {
            from: Place::New(0),
            relation: names::DERIVED_FROM.into(),
            to: Place::Node(o),
            weight: 1.0,
        });
    }
    w.push(GraphWrite::Identity {
        mention: Place::Node(q[2]),
        candidates: vec![(Place::New(0), 1.0, IdentityReason::Said)],
    });
    let r = apply_writes(&mut g, None, &w).unwrap().nodes[0].1;
    (g, tk, r, q[2])
}

#[test]
fn a_witness_is_consistent_when_its_operands_holders_are_among_the_totals() {
    let (mut g, tk, r, total) = witness();
    apply_writes(
        &mut g,
        None,
        &[held_by(total, tk[0]), held_by(total, tk[1])],
    )
    .unwrap();
    let of = holders(&g, total).unwrap();
    assert_eq!(consistent(&g, r, &of), Ok(true));
    assert_eq!(likelihood(&g, r, &of), Ok(1.0));
    // a superset of holders is consistent; a set missing one is not
    apply_writes(&mut g, None, &[held_by(total, tk[2])]).unwrap();
    assert_eq!(consistent(&g, r, &holders(&g, total).unwrap()), Ok(true));
    let (mut g, tk, r, total) = witness();
    apply_writes(&mut g, None, &[held_by(total, tk[0])]).unwrap();
    assert_eq!(likelihood(&g, r, &holders(&g, total).unwrap()), Ok(0.0));
    // no holder said for the total: no evidence
    let (g, _, r, total) = witness();
    assert_eq!(likelihood(&g, r, &holders(&g, total).unwrap()), Ok(1.0));
}

#[test]
fn an_unheld_operand_is_refused_never_assumed() {
    let (mut g, tk, _, q) = graph(3);
    name(&mut g, tk[0], 1);
    let mut w = Vec::new();
    w.extend([
        held_by(q[0], tk[0]),
        held_by(q[2], tk[0]),
        GraphWrite::Node {
            kind: NodeKind::Result,
            provenance: prov(),
        },
    ]);
    for &o in &q[..2] {
        w.push(GraphWrite::Edge {
            from: Place::New(0),
            relation: names::DERIVED_FROM.into(),
            to: Place::Node(o),
            weight: 1.0,
        });
    }
    let r = apply_writes(&mut g, None, &w).unwrap().nodes[0].1;
    let of = holders(&g, q[2]).unwrap();
    assert_eq!(
        consistent(&g, r, &of),
        Err(HoldersError::Unheld { node: q[1] })
    );
}

#[test]
fn the_posterior_reweights_through_the_one_normaliser_and_refuses_what_it_cannot_form() {
    let (g, _, r, total) = witness();
    let p = ReweightPolicy::new(0.25).unwrap();
    // one candidate: any likelihood above the floor leaves it whole
    assert_eq!(
        posterior(&g, total, &p, |_| Ok::<_, ()>(0.5)),
        Ok(vec![(r, 1.0)])
    );
    assert_eq!(
        posterior(&g, total, &p, |_| Ok::<_, ()>(1.5)),
        Err(PosteriorError::Likelihood {
            candidate: r,
            value: 1.5
        })
    );
    assert_eq!(
        posterior(&g, total, &p, |_| Err(7)),
        Err(PosteriorError::Evidence(7))
    );
    let zero = ReweightPolicy::new(0.0).unwrap();
    assert_eq!(
        posterior(&g, total, &zero, |_| Ok::<_, ()>(0.0)),
        Err(PosteriorError::Unsupported(total))
    );
    // a mention with no identity set has nothing to reweight
    assert_eq!(
        posterior(&g, r, &p, |_| Ok::<_, ()>(1.0)),
        Err(PosteriorError::NotIdentified(r))
    );
    for bad in [-0.1, 1.0, f64::NAN] {
        assert!(matches!(
            ReweightPolicy::new(bad),
            Err(PosteriorError::Floor(_))
        ));
    }
}

/// The guardian's rows (11:12, 15:09): with holder evidence, a witness with no provenance is refused, never full support.
#[test]
fn missing_provenance_is_refused_under_evidence_never_read_as_support() {
    let (mut g, tk, _, q) = graph(2);
    name(&mut g, tk[0], 1);
    let mut w = Vec::new();
    w.extend([held_by(q[0], tk[0]), held_by(q[1], tk[0])]);
    apply_writes(&mut g, None, &w).unwrap();
    let hs = holders(&g, q[0]).unwrap();
    // a Result with no derived_from edge
    let bare = g.add_node(NodeKind::Result, prov()).unwrap();
    assert_eq!(
        likelihood(&g, bare, &hs),
        Err(HoldersError::NoSources { node: bare })
    );
    // a Token, and the quantity itself, are not witnesses
    assert_eq!(
        likelihood(&g, tk[1], &hs),
        Err(HoldersError::NotWitness { node: tk[1] })
    );
    assert_eq!(
        likelihood(&g, q[0], &hs),
        Err(HoldersError::NotWitness { node: q[0] })
    );
    // a nested Result without sources beside a valid sibling: the missing one is refused, not hidden by the sibling
    let edge = |from: usize, to: NodeId| GraphWrite::Edge {
        from: Place::New(from),
        relation: names::DERIVED_FROM.into(),
        to: Place::Node(to),
        weight: 1.0,
    };
    let node = || GraphWrite::Node {
        kind: NodeKind::Result,
        provenance: prov(),
    };
    let nested = apply_writes(
        &mut g,
        None,
        &[
            node(), // 0: the inner Result, with no operand
            node(), // 1: the witness: q[1] and the inner Result
            edge(1, q[1]),
            GraphWrite::Edge {
                from: Place::New(1),
                relation: names::DERIVED_FROM.into(),
                to: Place::New(0),
                weight: 1.0,
            },
        ],
    )
    .unwrap();
    let (inner, outer) = (nested.nodes[0].1, nested.nodes[1].1);
    assert_eq!(
        likelihood(&g, outer, &hs),
        Err(HoldersError::NoSources { node: inner })
    );
    // an operand that is neither a Result nor a quantity
    let odd = apply_writes(&mut g, None, &[node(), edge(0, tk[1])])
        .unwrap()
        .nodes[0]
        .1;
    assert_eq!(
        likelihood(&g, odd, &hs),
        Err(HoldersError::NotQuantity { node: tk[1] })
    );
}

/// The neutral control, kept apart from the refusals above: when no holder was said, there is no evidence, and every
/// witness keeps likelihood one, a sourceless one included (the posterior then equals the prior).
#[test]
fn no_holder_said_is_no_evidence_whatever_the_witness() {
    let (mut g, _, _, _) = graph(0);
    let bare = g.add_node(NodeKind::Result, prov()).unwrap();
    assert_eq!(likelihood(&g, bare, &[]), Ok(1.0));
}

#[test]
fn a_revision_pin_is_evidence_for_its_operand_and_cannot_replace_it() {
    let (mut g, tk, _, q) = graph(2);
    name(&mut g, tk[0], 1);
    let earlier = g.add_node(NodeKind::Result, prov()).unwrap();
    let result = g.add_node(NodeKind::Result, prov()).unwrap();
    let identify = || GraphWrite::Identity {
        mention: Place::Node(q[0]),
        candidates: vec![(Place::Node(earlier), 1., IdentityReason::Said)],
    };
    let writes = [
        held_by(q[0], tk[0]),
        held_by(q[1], tk[0]),
        identify(),
        GraphWrite::Edge {
            from: Place::Node(result),
            relation: names::DERIVED_FROM.into(),
            to: Place::Node(q[0]),
            weight: 1.,
        },
    ];
    let pin = apply_writes(&mut g, None, &writes).unwrap().pins[0].1;
    let of = holders(&g, q[1]).unwrap();
    assert_eq!(likelihood(&g, result, &of), Ok(1.));
    let mut orphan = g.clone();
    let from = orphan.types.id(names::DERIVED_FROM);
    orphan.remove_edges(result, from).unwrap();
    orphan.add_edge(result, from, pin, 1.).unwrap();
    assert_eq!(
        likelihood(&orphan, result, &of),
        Err(HoldersError::InvalidPin { node: pin })
    );
    apply_writes(&mut g, None, &[identify()]).unwrap();
    assert_eq!(
        likelihood(&g, result, &of),
        Err(HoldersError::InvalidPin { node: pin })
    );
}
