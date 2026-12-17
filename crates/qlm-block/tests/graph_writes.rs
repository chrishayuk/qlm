//! Graph-write lists (qlm_block::cycle::apply_writes): the one routine a settlement's writes go through.
//! - Entity nodes are ensured once per word; edges are added or replace their relation's edges;
//! - all or nothing: a list that does not fit the budgets, or names a node or Entity that is not there, is
//!   refused with its cause before anything is written;
//! - what was written is returned in order.

use qlm_block::cycle::{apply_writes, entity, GraphWrite, Place, WriteRefusal};
use qlm_wgraph::{Graph, Mode, Predict, Provenance, StateBudgets};

fn graph(max_nodes: usize, max_edges: usize) -> (Graph, usize) {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes,
        max_edges,
        max_dense_values: 0,
    });
    g.add(7);
    let t = *g.token_nodes().last().unwrap();
    (g, t)
}
fn ensure(word: u32) -> GraphWrite {
    GraphWrite::Entity {
        word,
        provenance: Provenance {
            mode: Mode::Observed,
            by: None,
            op: "test".into(),
        },
    }
}
fn edge(from: Place, relation: &str, to: Place, weight: f64, replace: bool) -> GraphWrite {
    GraphWrite::Edge {
        from,
        relation: relation.into(),
        to,
        weight,
        replace,
    }
}
use Place::{Entity, Node, Token};

#[test]
fn entities_are_ensured_once_and_edges_added_or_replaced() {
    let (mut g, t) = graph(8, 4);
    let list = [
        ensure(3),
        ensure(5),
        ensure(3),
        edge(Entity(3), "slot/1", Entity(5), 1.0, true),
        edge(Token, "read", Entity(5), 0.25, false),
    ];
    let a = apply_writes(&mut g, Some(t), &list).unwrap();
    let (e3, e5) = (entity(&g, 3).unwrap(), entity(&g, 5).unwrap());
    assert_eq!(a.entities, vec![(3, e3), (5, e5)]);
    assert_eq!(
        a.edges,
        vec![
            (e3, "slot/1".to_string(), e5, 1.0, true),
            (t, "read".to_string(), e5, 0.25, false)
        ]
    );
    // a second list: the Entity is there already; the replaced relation keeps one edge, the added one gains one
    let again = [
        ensure(3),
        edge(Entity(3), "slot/1", Entity(3), 2.0, true),
        edge(Token, "read", Node(e3), 0.5, false),
    ];
    let b = apply_writes(&mut g, Some(t), &again).unwrap();
    assert!(b.entities.is_empty());
    let slot = g.types.get("slot/1").unwrap();
    let out: Vec<_> = (g.out_edges(e3).iter()).filter(|e| e.rel == slot).collect();
    assert_eq!((out.len(), out[0].dst, out[0].weight), (1, e3, 2.0));
    assert_eq!(g.out_edges(t).len(), 2);
    assert!(apply_writes(&mut g, Some(t), &[]).unwrap().is_empty());
    // no word is being accepted: a write naming its Token is refused
    assert_eq!(
        apply_writes(&mut g, None, &[edge(Token, "read", Node(e3), 1.0, false)]),
        Err(WriteRefusal::NoToken)
    );
}

#[test]
fn a_refused_list_names_its_cause_and_writes_nothing() {
    let unchanged = |g: &Graph, t| {
        assert!(entity(g, 3).is_none() && entity(g, 5).is_none());
        assert!(g.out_edges(t).is_empty());
    };
    // nodes: one Entity fits (the budget counts typed nodes, not Tokens), a second does not
    let (mut g, t) = graph(1, 4);
    let two = [
        ensure(3),
        edge(Token, "read", Entity(3), 1.0, false),
        ensure(5),
    ];
    assert_eq!(
        apply_writes(&mut g, Some(t), &two),
        Err(WriteRefusal::Budget("max_nodes"))
    );
    unchanged(&g, t);
    // edges of an existing source: one fits, two do not
    let (mut g, t) = graph(8, 1);
    let fan = [
        ensure(3),
        ensure(5),
        edge(Token, "read", Entity(3), 1.0, false),
        edge(Token, "read", Entity(5), 1.0, false),
    ];
    assert_eq!(
        apply_writes(&mut g, Some(t), &fan),
        Err(WriteRefusal::Budget("max_edges"))
    );
    unchanged(&g, t);
    // edges of an Entity the list itself adds
    let wide = [
        ensure(3),
        ensure(5),
        edge(Entity(3), "slot/1", Entity(5), 1.0, true),
        edge(Entity(3), "slot/2", Entity(5), 1.0, true),
    ];
    assert_eq!(
        apply_writes(&mut g, Some(t), &wide),
        Err(WriteRefusal::Budget("max_edges"))
    );
    unchanged(&g, t);
    // a replaced relation the source already holds takes no room
    let first = [ensure(3), edge(Token, "focus", Entity(3), 1.0, true)];
    apply_writes(&mut g, Some(t), &first).unwrap();
    let over = [ensure(5), edge(Token, "focus", Entity(5), 2.0, true)];
    apply_writes(&mut g, Some(t), &over).unwrap();
    assert_eq!(g.out_edges(t).len(), 1);
    // what is not there
    let (mut g, t) = graph(8, 4);
    for (list, cause) in [
        (
            vec![edge(Token, "read", Entity(3), 1.0, false)],
            WriteRefusal::NoEntity(3),
        ),
        (
            // ensured only after the edge that names it
            vec![edge(Token, "read", Entity(3), 1.0, false), ensure(3)],
            WriteRefusal::NoEntity(3),
        ),
        (
            vec![ensure(3), edge(Token, "read", Node(99), 1.0, false)],
            WriteRefusal::NoNode(99),
        ),
        (
            vec![ensure(3), edge(Token, "read", Entity(3), f64::NAN, false)],
            WriteRefusal::Weight,
        ),
    ] {
        assert_eq!(apply_writes(&mut g, Some(t), &list), Err(cause));
        unchanged(&g, t);
    }
}

/// Removals and attributes: a relation's edges are cleared (the room they held is free for edges a later write of the
/// same list adds), an attribute is set, and the Token before the accepted one is named by `Earlier`, each resolved
/// to its node id in what was written.
#[test]
fn removals_free_room_attributes_are_set_and_earlier_tokens_resolve() {
    let (mut g, first) = graph(8, 2);
    g.add(8);
    let t = *g.token_nodes().last().unwrap();
    let full = [
        edge(Token, "offer", Node(first), 1.0, false),
        edge(Token, "offer", Node(first), 2.0, false),
    ];
    apply_writes(&mut g, Some(t), &full).unwrap();
    // the node holds its budget: an added edge is refused, nothing written
    let more = [edge(Token, "other", Node(first), 1.0, false)];
    assert_eq!(
        apply_writes(&mut g, Some(t), &more),
        Err(WriteRefusal::Budget("max_edges"))
    );
    // removed first, the same edges fit: the list's peak is checked, not its sum
    let moved = [
        GraphWrite::RemoveEdges {
            from: Token,
            relation: "offer".into(),
        },
        edge(Token, "other", Node(first), 1.0, false),
        edge(Token, "offer", Node(first), 3.0, false),
        GraphWrite::Attr {
            at: Place::Earlier(1),
            name: "mark".into(),
            value: qlm_alu::Value::Bool(true),
        },
    ];
    let a = apply_writes(&mut g, Some(t), &moved).unwrap();
    assert_eq!(a.removed, vec![(t, "offer".to_string())]);
    assert_eq!(
        a.attrs,
        vec![(first, "mark".to_string(), qlm_alu::Value::Bool(true))]
    );
    let offer = g.types.get("offer").unwrap();
    assert_eq!(g.edges(t, offer).len(), 1);
    assert_eq!(g.out_edges(t).len(), 2);
    let mark = g.types.get("mark").unwrap();
    assert_eq!(g.attr(first, mark), Some(&qlm_alu::Value::Bool(true)));
    // added before the removal, the peak is over the budget: refused whole
    let late = [
        edge(Token, "other", Node(first), 1.0, false),
        GraphWrite::RemoveEdges {
            from: Token,
            relation: "offer".into(),
        },
    ];
    let edges = g.out_edges(t).len();
    assert_eq!(
        apply_writes(&mut g, Some(t), &late),
        Err(WriteRefusal::Budget("max_edges"))
    );
    assert_eq!(g.out_edges(t).len(), edges, "nothing written");
    // a Token before the first, or none accepted, names no node
    for (token, back) in [(Some(t), 2), (None, 1), (Some(t), 0)] {
        let w = [GraphWrite::Attr {
            at: Place::Earlier(back),
            name: "mark".into(),
            value: qlm_alu::Value::Bool(false),
        }];
        assert_eq!(apply_writes(&mut g, token, &w), Err(WriteRefusal::NoToken));
    }
    assert_eq!(g.attr(first, mark), Some(&qlm_alu::Value::Bool(true)));
}
