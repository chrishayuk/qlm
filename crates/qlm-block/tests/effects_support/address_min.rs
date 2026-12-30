//! ADDRESS-MIN-001. Supplied facts exercise the production relations, attributes, state-version
//! and effect primitives. The tests prescribe the reads, never a fitted constructor.
use super::*;
use qlm_alu::Value;
use qlm_block::state::Graph;
use qlm_block::state::{NodeId, TypeId};

fn follow(g: &Graph, from: NodeId, rel: TypeId) -> Vec<NodeId> {
    g.outgoing(from).of(rel).map(|e| e.dst).collect()
}

/// Every other node whose `k` equals `from`'s `q`.
fn same(g: &Graph, from: NodeId, q: TypeId, k: TypeId) -> Vec<NodeId> {
    let found = g.with_attr(k, g.attr(from, q).unwrap());
    found.into_iter().filter(|&n| n != from).collect()
}

#[test]
fn equal_names_leave_two_occurrences_and_no_unique_referent() {
    let (mut g, t) = graph();
    // Two attestations and a query with the same lexical evidence.
    for id in [17, 17, 17] {
        g.add(id);
    }
    let tokens = g.token_nodes().to_vec();
    let toms = entities(&mut g, &t, &[State::Absent; 2]);
    let name = g.types.id("label");
    let denotes = g.types.id("denotes");
    let occurrence = g.types.id("attested");
    for &token in &tokens {
        let label = g.token(token).unwrap();
        g.set_attr(token, name, Value::int(label)).unwrap();
    }
    // Neither occurrence order gives the bare query a unique referent.
    for reverse in [false, true] {
        for i in 0..2 {
            g.remove_edges(tokens[i], denotes).unwrap();
            g.add_edge(tokens[i], denotes, toms[i ^ usize::from(reverse)], 1.)
                .unwrap();
            g.set_attr(tokens[i], occurrence, Value::int(17)).unwrap();
        }
        let hits = same(&g, tokens[2], name, occurrence);
        assert_eq!(hits, [tokens[0], tokens[1]]);
        let mut candidates = vec![];
        for token in hits {
            let bound = follow(&g, token, denotes);
            assert_eq!(bound.len(), 1);
            candidates.push(bound[0]);
        }
        candidates.sort_unstable();
        assert_eq!(candidates, [toms[0], toms[1]]);
        assert!(g.edges(tokens[2], denotes).is_empty());
    }
    // Supply, swap, then delete a discriminating role while keeping the words fixed.
    let role = g.types.id("speaker");
    for (i, &target) in toms.iter().enumerate() {
        g.remove_edges(tokens[2], role).unwrap();
        g.add_edge(tokens[2], role, target, 1.).unwrap();
        let supported = follow(&g, tokens[2], role);
        assert_eq!(supported, [target]);
        assert_eq!(g.incoming(supported[0], denotes), [tokens[1 - i]]);
    }
    g.remove_edges(tokens[2], role).unwrap();
    assert!(follow(&g, tokens[2], role).is_empty());
    assert_eq!(
        same(&g, tokens[2], name, occurrence),
        [tokens[0], tokens[1]]
    );
    // Renaming one mention changes the lexical hit, without replacing its referent.
    g.set_attr(tokens[1], occurrence, Value::int(41)).unwrap();
    assert_eq!(same(&g, tokens[2], name, occurrence), [tokens[0]]);
    assert_eq!(follow(&g, tokens[1], denotes), [toms[0]]);
}

#[test]
fn inverse_lookup_resolves_the_object_version_before_filtering_the_holder() {
    let (mut g, t) = graph();
    let people = entities(&mut g, &t, &[State::Absent; 2]);
    let objects = entities(&mut g, &t, &[State::Unknown; 2]);
    let owner = g.types.id("holder");
    let old = current_node(&g, &t, objects[0]).unwrap().unwrap();
    let unchanged = current_node(&g, &t, objects[1]).unwrap().unwrap();
    for n in [old, unchanged] {
        g.add_edge(n, owner, people[0], 1.).unwrap();
    }
    // Two simultaneously true facts are not competing explanations.
    assert_eq!(g.incoming(people[0], owner), [old, unchanged]);
    let new = observe(&mut g, &t, objects[0], State::Unknown, observed(), 16).unwrap();
    g.add_edge(new, owner, people[1], 1.).unwrap();
    // Negative control: traversing the inverse index alone still finds the stale fact.
    assert_eq!(g.incoming(people[0], owner), [old, unchanged]);
    // Discover the scope from the graph, without preselecting objects by owner.
    let scope = g.add_node(NodeKind::Collection, observed()).unwrap();
    let member = g.types.id("member");
    for &o in &objects {
        g.add_edge(scope, member, o, 1.).unwrap();
    }
    let current: Vec<_> = follow(&g, scope, member)
        .into_iter()
        .map(|o| current_node(&g, &t, o).unwrap().unwrap())
        .collect();
    assert_eq!(current, [new, unchanged]);
    for (who, expected) in [(people[0], unchanged), (people[1], new)] {
        let hits: Vec<_> = current
            .iter()
            .copied()
            .filter(|&v| follow(&g, v, owner) == [who])
            .collect();
        assert_eq!(hits, [expected]);
    }
    assert_eq!(versions(&g, &t, objects[0]).unwrap(), [old, new]);
    assert_eq!(follow(&g, old, owner), [people[0]]);
    assert_eq!(versions(&g, &t, objects[1]).unwrap(), [unchanged]);
    // Withdrawal changes the visible version, without deleting the evidence.
    let rejected = g.types.id(qlm_block::cycle::REJECTED);
    g.set_attr(new, rejected, Value::Bool(true)).unwrap();
    assert_eq!(current_node(&g, &t, objects[0]).unwrap(), Some(old));
    assert_eq!(current_node(&g, &t, objects[1]).unwrap(), Some(unchanged));
}

#[test]
fn identical_answers_do_not_revalidate_a_superseded_operand() {
    let (mut g, t) = graph();
    let es = entities(&mut g, &t, &[State::Value(3), State::Value(2)]);
    let alu = alu();
    let cap = EffectCapability::new(total().effect, Execution::Supplied).unwrap();
    let first = current_node(&g, &t, es[0]).unwrap().unwrap();
    let fixed = current_node(&g, &t, es[1]).unwrap().unwrap();
    let Applied::Answer {
        result: old,
        value: prior,
    } = apply(&mut g, &t, &cap, &es, None, bounds(&alu)).unwrap()
    else {
        panic!()
    };
    assert_eq!(prior, 5);
    observe(&mut g, &t, es[0], State::Value(7), observed(), 16).unwrap();
    observe(&mut g, &t, es[0], State::Value(3), observed(), 16).unwrap();
    let visible = current_node(&g, &t, es[0]).unwrap().unwrap();
    assert_ne!(visible, first);
    assert_eq!(g.attr(visible, t.value), g.attr(first, t.value));
    // Check eligibility BEFORE reading an answer. No current computation exists yet.
    assert!(g.incoming(visible, t.derived_from).is_empty());
    assert_eq!(g.incoming(fixed, t.derived_from), [old]);
    let Applied::Answer {
        result: new,
        value: now,
    } = apply(&mut g, &t, &cap, &es, None, bounds(&alu)).unwrap()
    else {
        panic!()
    };
    assert_eq!(now, prior);
    assert_ne!(old, new);
    assert_eq!(g.incoming(fixed, t.derived_from), [old, new]);
    assert_eq!(g.incoming(visible, t.derived_from), [new]);
    assert_eq!(g.incoming(first, t.derived_from), [old]);
    for (result, left) in [(old, first), (new, visible)] {
        assert_eq!(
            g.provenance(result).unwrap().by,
            Some(ModelRef(cap.id.bytes()))
        );
        assert_eq!(
            g.edges(result, t.derived_from)
                .iter()
                .map(|e| e.dst)
                .collect::<Vec<_>>(),
            [left, fixed]
        );
        assert_eq!(g.attr(result, t.value), Some(&Value::int(5)));
    }
}
