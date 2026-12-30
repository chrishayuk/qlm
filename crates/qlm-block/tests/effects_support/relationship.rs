//! Supplied relations and programs. No parsing, fitting, or model claim.
//! An equal third holding permits changing just ONE role edge without
//! accidentally making the sender and receiver the same person.
use super::*;
use qlm_alu::Value;
use qlm_block::effects::EffectNumber;
use qlm_block::reads::Address;
use qlm_block::state::Graph;
use qlm_block::state::{NodeId, TypeId};

fn one(g: &mut Graph, from: NodeId, rel: TypeId) -> NodeId {
    use qlm_block::reads::walk::{EdgeScore, Relations, Walk};
    let hits = Walk {
        starts: &[from],
        exclude: &[],
        second: None,
        relations: Relations::Only(&[rel]),
        through: None,
        scoring: EdgeScore::Weight,
    }
    .scores(g, from)
    .unwrap();
    let edges: Vec<_> = g
        .edges(from, rel)
        .iter()
        .map(|e| (e.dst, e.weight))
        .collect();
    assert_eq!(hits, edges);
    let [(node, _)] = hits[..] else {
        panic!("a role must identify one node")
    };
    node
}

#[test]
fn one_role_edge_changes_only_the_bound_transfer() {
    let (mut base, t) = graph();
    // The same supplied token ids in every arm, including the two occurrences of three.
    for id in [11, 1, 3, 8, 12, 1, 3, 8, 13, 1, 3, 8, 11, 4, 12, 1, 8] {
        base.add(id);
    }
    let owns = base.types.id("owns");
    let from = base.types.id("from");
    let to = base.types.id("to");
    let amount = base.types.id("amount");
    let anchors = base.types.id("mentions");
    let people = entities(&mut base, &t, &[State::Absent; 4]);
    let h = entities(&mut base, &t, &[State::Value(3); 4]);
    let before: Vec<_> = h
        .iter()
        .map(|&n| current_node(&base, &t, n).unwrap().unwrap())
        .collect();
    assert_ne!(before[0], before[2]);
    for (&person, &holding) in people.iter().zip(&h) {
        base.add_edge(person, owns, holding, 1.).unwrap();
    }
    for (i, &state) in before.iter().take(3).enumerate() {
        base.add_edge(base.token_nodes()[4 * i + 2], anchors, state, 1.)
            .unwrap();
    }
    let q = base.add_node(NodeKind::Quantity, observed()).unwrap();
    base.set_attr(q, t.value, Value::int(1)).unwrap();
    base.add_edge(base.token_nodes()[15], anchors, q, 1.)
        .unwrap();
    let fact = base.add_node(NodeKind::Event, observed()).unwrap();
    base.add_edge(fact, amount, q, 1.).unwrap();
    base.add_edge(fact, to, people[1], 1.).unwrap();
    base.add_edge(fact, from, people[0], 1.).unwrap();
    let mut switched = base.clone();
    switched.remove_edges(fact, from).unwrap();
    switched.add_edge(fact, from, people[2], 1.).unwrap();
    let mut restored = switched.clone();
    restored.remove_edges(fact, from).unwrap();
    restored.add_edge(fact, from, people[0], 1.).unwrap();
    assert_eq!(fingerprint(&base), fingerprint(&restored));
    let cap = give(Execution::Supplied);
    let query = EffectCapability::new(total().effect, Execution::Supplied).unwrap();
    let alu = alu();
    for (start, donor) in [(&base, 0), (&switched, 2)] {
        for initial in [3, 7] {
            let mut g = start.clone();
            g.set_attr(before[0], t.value, Value::int(initial)).unwrap();
            let roles = [from, to].map(|rel| {
                let owner = one(&mut g, fact, rel);
                one(&mut g, owner, owns)
            });
            let number = one(&mut g, fact, amount);
            let n = EffectNumber::Node(number);
            let Applied::Event { event, states: new } =
                apply(&mut g, &t, &cap, &roles, n, bounds(&alu)).unwrap()
            else {
                panic!()
            };
            assert_eq!(one(&mut g, event, t.derived_from), q);
            // Expected role indices appear only in the oracle, never in the binding.
            assert_eq!(one(&mut g, event, t.roles[0]), h[donor]);
            assert_eq!(one(&mut g, event, t.roles[1]), h[1]);
            assert_eq!(
                g.provenance(event).unwrap().by,
                Some(ModelRef(cap.id.bytes()))
            );
            for (i, who) in [donor, 1].into_iter().enumerate() {
                assert_eq!(one(&mut g, new[i].unwrap(), t.version_of), before[who]);
                assert_eq!(
                    versions(&g, &t, h[who]).unwrap(),
                    [before[who], new[i].unwrap()]
                );
            }
            assert_eq!(g.attr(before[0], t.value), Some(&Value::int(initial)));
            let mut expected = [initial, 4, 3, 3];
            expected[donor] -= 1;
            assert_eq!(states(&g, &t, &h), expected.map(State::Value));
            assert_eq!(current_node(&g, &t, h[3]).unwrap(), Some(before[3]));
            let pair = [people[0], people[1]].map(|p| one(&mut g, p, owns));
            let Applied::Answer { result, value } =
                apply(&mut g, &t, &query, &pair, 0, bounds(&alu)).unwrap()
            else {
                panic!()
            };
            assert_eq!(value, expected[0] + expected[1]);
            assert_eq!(
                g.provenance(result).unwrap().by,
                Some(ModelRef(query.id.bytes()))
            );
            let sources: Vec<_> = g
                .edges(result, t.derived_from)
                .iter()
                .map(|e| e.dst)
                .collect();
            assert_eq!(
                sources,
                pair.map(|n| current_node(&g, &t, n).unwrap().unwrap())
            );
        }
    }
}

#[test]
fn numeric_edge_is_atomic_and_tracks_identity() {
    let (mut g, t) = graph();
    let alu = alu();
    let es = entities(&mut g, &t, &[State::Value(3); 2]);
    let cap = give(Execution::Supplied);
    let mut narrow = bounds(&alu);
    narrow.region.max_edges = 4; // two roles and two new versions, no room for the source
    let q = g.add_node(NodeKind::Quantity, observed()).unwrap();
    let other = g.add_node(NodeKind::Quantity, observed()).unwrap();
    for id in [q, other] {
        g.set_attr(id, t.value, Value::int(1)).unwrap();
    }
    let before = fingerprint(&g);
    assert!(matches!(
        apply(&mut g, &t, &cap, &es, EffectNumber::Node(other), narrow),
        Err(Refusal::State(StateError::Budget(_)))
    ));
    assert!(matches!(
        apply(
            &mut g,
            &t,
            &cap,
            &es,
            EffectNumber::Node(es[0]),
            bounds(&alu)
        ),
        Err(Refusal::Bindings(_))
    ));
    assert_eq!(fingerprint(&g), before);
    let Applied::Event { event, .. } = apply(
        &mut g,
        &t,
        &cap,
        &es,
        EffectNumber::Node(other),
        bounds(&alu),
    )
    .unwrap() else {
        panic!()
    };
    assert_eq!(one(&mut g, event, t.derived_from), other);
    let query = EffectCapability::new(
        Effect {
            arity: 2,
            updates: vec![Update::Keep; 2],
            query: Some(Term::Number.compile(2, STEPS).unwrap()),
        },
        Execution::Supplied,
    )
    .unwrap();
    let Applied::Answer { result, value } =
        apply(&mut g, &t, &query, &es, EffectNumber::Node(q), bounds(&alu)).unwrap()
    else {
        panic!()
    };
    assert_eq!(value, 1);
    assert_eq!(g.edges(result, t.derived_from).last().unwrap().dst, q);
}

#[test]
fn rejected_numbers_are_never_event_operands() {
    let (mut g, t) = graph();
    let alu = alu();
    let es = entities(&mut g, &t, &[State::Value(3); 2]);
    let cap = give(Execution::Supplied);
    let rejected = g.types.id(qlm_block::cycle::REJECTED);
    for kind in [NodeKind::Quantity, NodeKind::Result] {
        let n = g.add_node(kind, observed()).unwrap();
        g.set_attr(n, t.value, Value::int(1)).unwrap();
        g.set_attr(n, rejected, Value::Bool(true)).unwrap();
        let before = fingerprint(&g);
        assert!(matches!(
            apply(&mut g, &t, &cap, &es, EffectNumber::Node(n), bounds(&alu)),
            Err(Refusal::Bindings(_))
        ));
        assert_eq!(fingerprint(&g), before);
    }
}
