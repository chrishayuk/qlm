//! ADDRESS-MIN-001. Supplied facts exercise the production Address, state-version
//! and effect primitives. The tests prescribe the reads, never a fitted constructor.
use super::*;
use qlm_alu::Value;
use qlm_wgraph::{Address, Back, Follow, Same};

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
            g.set_edge(tokens[i], denotes, toms[i ^ usize::from(reverse)], 1.)
                .unwrap();
            g.set_attr(tokens[i], occurrence, Value::int(17)).unwrap();
        }
        let hits = Same {
            q: name,
            k: occurrence,
        }
        .address(&mut g, tokens[2])
        .unwrap();
        assert_eq!(hits, [(tokens[0], 1.), (tokens[1], 1.)]);
        let mut candidates = vec![];
        for (token, w) in hits {
            let bound = Follow { rel: denotes }.address(&mut g, token).unwrap();
            assert_eq!(bound.len(), 1);
            candidates.push((bound[0].0, w));
        }
        candidates.sort_by_key(|x| x.0);
        assert_eq!(candidates, [(toms[0], 1.), (toms[1], 1.)]);
        assert!(g.edges(tokens[2], denotes).is_empty());
    }
    // Supply, swap, then delete a discriminating role while keeping the words fixed.
    let role = g.types.id("speaker");
    for (i, &target) in toms.iter().enumerate() {
        g.set_edge(tokens[2], role, target, 1.).unwrap();
        let supported = Follow { rel: role }.address(&mut g, tokens[2]).unwrap();
        assert_eq!(supported, [(target, 1.)]);
        assert_eq!(
            Back { rel: denotes }
                .address(&mut g, supported[0].0)
                .unwrap(),
            [(tokens[1 - i], 1.)]
        );
    }
    g.remove_edges(tokens[2], role).unwrap();
    assert!(Follow { rel: role }
        .address(&mut g, tokens[2])
        .unwrap()
        .is_empty());
    assert_eq!(
        Same {
            q: name,
            k: occurrence
        }
        .address(&mut g, tokens[2])
        .unwrap(),
        [(tokens[0], 1.), (tokens[1], 1.)]
    );
    // Renaming one mention changes the lexical hit, without replacing its referent.
    g.set_attr(tokens[1], occurrence, Value::int(41)).unwrap();
    assert_eq!(
        Same {
            q: name,
            k: occurrence
        }
        .address(&mut g, tokens[2])
        .unwrap(),
        [(tokens[0], 1.)]
    );
    assert_eq!(
        Follow { rel: denotes }.address(&mut g, tokens[1]).unwrap(),
        [(toms[0], 1.)]
    );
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
    assert_eq!(
        Back { rel: owner }.address(&mut g, people[0]).unwrap(),
        [(old, 1.), (unchanged, 1.)]
    );
    let new = observe(&mut g, &t, objects[0], State::Unknown, observed(), 16).unwrap();
    g.add_edge(new, owner, people[1], 1.).unwrap();
    // Negative control: traversing the inverse index alone still finds the stale fact.
    assert_eq!(
        Back { rel: owner }.address(&mut g, people[0]).unwrap(),
        [(old, 1.), (unchanged, 1.)]
    );
    // Discover the scope from the graph, without preselecting objects by owner.
    let scope = g.add_node(NodeKind::Collection, observed()).unwrap();
    let member = g.types.id("member");
    for &o in &objects {
        g.add_edge(scope, member, o, 1.).unwrap();
    }
    let current: Vec<_> = Follow { rel: member }
        .address(&mut g, scope)
        .unwrap()
        .into_iter()
        .map(|(o, _)| o)
        .map(|o| current_node(&g, &t, o).unwrap().unwrap())
        .collect();
    assert_eq!(current, [new, unchanged]);
    for (who, expected) in [(people[0], unchanged), (people[1], new)] {
        let hits: Vec<_> = current
            .iter()
            .copied()
            .filter(|&v| Follow { rel: owner }.address(&mut g, v).unwrap() == [(who, 1.)])
            .collect();
        assert_eq!(hits, [expected]);
    }
    assert_eq!(versions(&g, &t, objects[0]).unwrap(), [old, new]);
    assert_eq!(
        Follow { rel: owner }.address(&mut g, old).unwrap(),
        [(people[0], 1.)]
    );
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
    let back = Back {
        rel: t.derived_from,
    };
    assert!(back.address(&mut g, visible).unwrap().is_empty());
    assert_eq!(back.address(&mut g, fixed).unwrap(), [(old, 1.)]);
    let Applied::Answer {
        result: new,
        value: now,
    } = apply(&mut g, &t, &cap, &es, None, bounds(&alu)).unwrap()
    else {
        panic!()
    };
    assert_eq!(now, prior);
    assert_ne!(old, new);
    assert_eq!(back.address(&mut g, fixed).unwrap(), [(old, 1.), (new, 1.)]);
    assert_eq!(back.address(&mut g, visible).unwrap(), [(new, 1.)]);
    assert_eq!(back.address(&mut g, first).unwrap(), [(old, 1.)]);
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
