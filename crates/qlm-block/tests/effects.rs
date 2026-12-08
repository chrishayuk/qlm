//! Contracts of effect application on the working graph (`qlm_block::effects`).

mod effects_support;

use effects_support::*;
use qlm_alu::AluOp;
use qlm_block::effects::{
    apply, current_node, current_state, observe, versions, Applied, EffectCapability, Refusal,
    State,
};
use qlm_program::effect::{Effect, Term, Update};
use qlm_program::modes::Mode as Execution;
use qlm_wgraph::{Mode, ModelRef, NodeKind, StateBudgets, StateError};

fn set(t: Term) -> Update {
    Update::Set(t.compile(2, STEPS).unwrap())
}

/// Role 0 gives n to role 1.
fn give(mode: Execution) -> EffectCapability {
    let e = Effect {
        arity: 2,
        updates: vec![
            set(app(AluOp::Sub, Term::Role(0), Term::Number)),
            set(app(AluOp::Add, Term::Role(1), Term::Number)),
        ],
        query: None,
    };
    EffectCapability::new(e, mode).unwrap()
}

fn total() -> EffectCapability {
    let e = Effect {
        arity: 2,
        updates: vec![Update::Keep, Update::Keep],
        query: Some(
            app(AluOp::Add, Term::Role(0), Term::Role(1))
                .compile(2, STEPS)
                .unwrap(),
        ),
    };
    EffectCapability::new(e, Execution::Acquired).unwrap()
}

fn states(g: &qlm_wgraph::Graph, t: &qlm_block::effects::EffectTypes, es: &[usize]) -> Vec<State> {
    es.iter()
        .map(|&e| current_state(g, t, e).unwrap())
        .collect()
}

#[test]
fn an_event_writes_versions_and_its_structure() {
    let alu = alu();
    let (mut g, t) = graph();
    let es = entities(&mut g, &t, &[State::Value(10), State::Value(2)]);
    let old: Vec<_> = es
        .iter()
        .map(|&e| current_node(&g, &t, e).unwrap().unwrap())
        .collect();
    let cap = give(Execution::Supplied);
    let Ok(Applied::Event { event, states: new }) = apply(&mut g, &t, &cap, &es, 3, bounds(&alu))
    else {
        panic!("applied")
    };
    assert_eq!(states(&g, &t, &es), [State::Value(7), State::Value(5)]);
    assert_eq!(g.kind(event), Some(NodeKind::Event));
    let p = g.provenance(event).unwrap();
    assert_eq!(
        (p.mode, p.by),
        (Mode::Supplied, Some(ModelRef(cap.id.bytes())))
    );
    for i in 0..2 {
        assert_eq!(g.edges(event, t.roles[i])[0].dst, es[i]);
        let s = new[i].unwrap();
        assert_eq!(g.edges(s, t.version_of)[0].dst, old[i]);
        assert!(g.edges(event, t.after).iter().any(|e| e.dst == s));
        assert_eq!(g.provenance(s).unwrap().mode, Mode::Supplied);
    }
}

#[test]
fn the_previous_state_stays_addressable() {
    let alu = alu();
    let (mut g, t) = graph();
    let es = entities(&mut g, &t, &[State::Value(10), State::Absent]);
    let first = current_node(&g, &t, es[0]).unwrap().unwrap();
    let mut b = bounds(&alu);
    b.max_versions = 3;
    let lose = Effect {
        arity: 2,
        updates: vec![
            set(app(AluOp::Sub, Term::Role(0), Term::Number)),
            Update::Unknown,
        ],
        query: None,
    };
    let cap = EffectCapability::new(lose, Execution::Acquired).unwrap();
    let mut seen = vec![];
    for _ in 0..2 {
        apply(&mut g, &t, &cap, &es, 4, b).unwrap();
        seen.push(current_state(&g, &t, es[0]).unwrap());
    }
    assert_eq!(seen, [State::Value(6), State::Value(2)]);
    // the chain: oldest first, through version_of
    let chain = versions(&g, &t, es[0]).unwrap();
    assert_eq!(chain.len(), 3);
    assert_eq!(chain[0], first);
    assert_eq!(g.attr(first, t.value).unwrap().to_string(), "10");
    assert_eq!(current_state(&g, &t, es[1]).unwrap(), State::Unknown);
    // the history bound: a fourth version is refused, and nothing changes
    let print = fingerprint(&g);
    assert_eq!(
        apply(&mut g, &t, &cap, &es, 1, b),
        Err(Refusal::Versions { role: 0 })
    );
    assert_eq!(fingerprint(&g), print);
}

#[test]
fn the_order_of_updates_does_not_change_the_result() {
    // the same transfer written with its roles in either order (updates listed and evaluated in the other order)
    let alu = alu();
    let cap = give(Execution::Acquired);
    let swapped = {
        let e = Effect {
            arity: 2,
            updates: vec![
                set(app(AluOp::Add, Term::Role(0), Term::Number)),
                set(app(AluOp::Sub, Term::Role(1), Term::Number)),
            ],
            query: None,
        };
        EffectCapability::new(e, Execution::Acquired).unwrap()
    };
    for (a, b) in [(10, 2), (3, 0), (5, 5)] {
        let (mut g1, t1) = graph();
        let e1 = entities(&mut g1, &t1, &[State::Value(a), State::Value(b)]);
        let r1 = apply(&mut g1, &t1, &cap, &e1, 3, bounds(&alu)).is_ok();
        let (mut g2, t2) = graph();
        let e2 = entities(&mut g2, &t2, &[State::Value(a), State::Value(b)]);
        let r2 = apply(&mut g2, &t2, &swapped, &[e2[1], e2[0]], 3, bounds(&alu)).is_ok();
        assert_eq!(r1, r2);
        assert_eq!(states(&g1, &t1, &e1), states(&g2, &t2, &e2));
    }
    // a role whose update reads the other's value reads it from before the event
    let swap_values = Effect {
        arity: 2,
        updates: vec![set(Term::Role(1)), set(Term::Role(0))],
        query: None,
    };
    let cap = EffectCapability::new(swap_values, Execution::Acquired).unwrap();
    let (mut g, t) = graph();
    let es = entities(&mut g, &t, &[State::Value(1), State::Value(9)]);
    apply(&mut g, &t, &cap, &es, 0, bounds(&alu)).unwrap();
    assert_eq!(states(&g, &t, &es), [State::Value(9), State::Value(1)]);
}

#[test]
fn a_refusal_leaves_the_graph_unchanged() {
    let alu = alu();
    let cap = give(Execution::Acquired);
    let cases = [
        (
            [State::Value(2), State::Value(0)],
            Refusal::Negative { role: Some(0) },
        ),
        (
            [State::Unknown, State::Value(0)],
            Refusal::Unread {
                role: 0,
                read: State::Unknown,
            },
        ),
        (
            [State::Value(9), State::Absent],
            Refusal::Unread {
                role: 1,
                read: State::Absent,
            },
        ),
    ];
    for (before, want) in cases {
        let (mut g, t) = graph();
        let es = entities(&mut g, &t, &before);
        let print = fingerprint(&g);
        assert_eq!(apply(&mut g, &t, &cap, &es, 3, bounds(&alu)), Err(want));
        assert_eq!(fingerprint(&g), print);
    }
    let (mut g, t) = graph();
    let es = entities(&mut g, &t, &[State::Value(9), State::Value(9)]);
    let print = fingerprint(&g);
    let state_node = current_node(&g, &t, es[1]).unwrap().unwrap();
    for bad in [vec![es[0]], vec![es[0], es[0]], vec![es[0], state_node]] {
        assert!(matches!(
            apply(&mut g, &t, &cap, &bad, 1, bounds(&alu)),
            Err(Refusal::Bindings(_))
        ));
    }
    assert_eq!(fingerprint(&g), print);
}

#[test]
fn budgets_are_the_callers_and_refuse_atomically() {
    let alu = alu();
    let cap = give(Execution::Acquired);
    let (mut g, t) = graph();
    let es = entities(&mut g, &t, &[State::Value(9), State::Value(9)]);
    let print = fingerprint(&g);
    // aggregate work for both programs
    let mut b = bounds(&alu);
    b.work = 1;
    assert!(matches!(
        apply(&mut g, &t, &cap, &es, 1, b),
        Err(Refusal::Budget(_))
    ));
    assert_eq!(fingerprint(&g), print);
    // the region: an event and two states are three nodes; the Event takes four edges
    for region in [
        StateBudgets {
            max_nodes: 2,
            max_edges: 8,
            max_dense_values: 0,
        },
        StateBudgets {
            max_nodes: 8,
            max_edges: 3,
            max_dense_values: 0,
        },
    ] {
        let mut b = bounds(&alu);
        b.region = region;
        assert!(matches!(
            apply(&mut g, &t, &cap, &es, 1, b),
            Err(Refusal::State(StateError::Budget(_)))
        ));
        assert_eq!(fingerprint(&g), print);
    }
    let mut b = bounds(&alu);
    b.region = StateBudgets {
        max_nodes: 3,
        max_edges: 4,
        max_dense_values: 0,
    };
    assert!(apply(&mut g, &t, &cap, &es, 1, b).is_ok());
}

#[test]
fn a_query_writes_a_result_and_no_state() {
    let alu = alu();
    let (mut g, t) = graph();
    let es = entities(&mut g, &t, &[State::Value(4), State::Value(5)]);
    let heads: Vec<_> = es
        .iter()
        .map(|&e| current_node(&g, &t, e).unwrap().unwrap())
        .collect();
    let before = g.len();
    let Ok(Applied::Answer { result, value }) = apply(&mut g, &t, &total(), &es, 0, bounds(&alu))
    else {
        panic!("answered")
    };
    assert_eq!(value, 9);
    assert_eq!(g.len(), before + 1);
    assert_eq!(g.kind(result), Some(NodeKind::Result));
    assert_eq!(g.attr(result, t.value).unwrap().to_string(), "9");
    let read: Vec<_> = g
        .edges(result, t.derived_from)
        .iter()
        .map(|e| e.dst)
        .collect();
    assert_eq!(read, heads);
    assert!(g.nodes_of(NodeKind::Event).is_empty());
    for (i, &e) in es.iter().enumerate() {
        assert_eq!(current_node(&g, &t, e).unwrap(), Some(heads[i]));
    }
    // undefined on an unknown count: refused, nothing written
    let es = entities(&mut g, &t, &[State::Value(4), State::Unknown]);
    let print = fingerprint(&g);
    assert_eq!(
        apply(&mut g, &t, &total(), &es, 0, bounds(&alu)),
        Err(Refusal::Unread {
            role: 1,
            read: State::Unknown
        })
    );
    assert_eq!(fingerprint(&g), print);
}

#[test]
fn absent_unknown_and_value_are_distinct_reads() {
    let (mut g, t) = graph();
    let es = entities(
        &mut g,
        &t,
        &[State::Absent, State::Unknown, State::Value(0)],
    );
    assert_eq!(
        states(&g, &t, &es),
        [State::Absent, State::Unknown, State::Value(0)]
    );
    assert!(observe(&mut g, &t, es[0], State::Absent, observed(), 4).is_err());
    // two current states are refused, never guessed
    let s = g.add_node(NodeKind::Quantity, observed()).unwrap();
    g.set_attr(s, t.value, qlm_alu::Value::Int(1.into()))
        .unwrap();
    g.add_edge(s, t.state_of, es[2], 1.0).unwrap();
    assert!(current_state(&g, &t, es[2]).is_err());
}
