//! Graph-write lists (qlm_block::cycle::apply_writes): the one routine a settlement's writes go through.
//! - nodes are added by `Node` writes and named by the writes after them (`Place::New`); an Entity is a node like any
//!   other (no write finds one by its word, C3); edges are added beside their relation's edges, and a pointer moves by
//!   an explicit removal then an edge (there is no overwrite);
//! - all or nothing: a list that does not fit the budgets, or names a node that is not there, is refused with its
//!   cause before anything is written;
//! - what was written is returned in order.

use qlm_block::cycle::{apply_writes, GraphWrite, Place, WriteRefusal};
use qlm_block::state::{Graph, Mode, NodeKind, Provenance, StateBudgets};

fn graph(max_nodes: usize, max_edges: usize) -> (Graph, usize) {
    let mut g = Graph::new();
    g.set_state_budgets(StateBudgets {
        max_nodes,
        max_edges,
        max_dense_values: 0,
    });
    g.add(7);
    let t = *g.token_nodes().last().unwrap();
    (g, t)
}
fn entity() -> GraphWrite {
    GraphWrite::Node {
        kind: NodeKind::Entity,
        provenance: Provenance {
            mode: Mode::Observed,
            by: None,
            op: "test".into(),
        },
    }
}
fn edge(from: Place, relation: &str, to: Place, weight: f64) -> GraphWrite {
    GraphWrite::Edge {
        from,
        relation: relation.into(),
        to,
        weight,
    }
}
/// Every `relation` edge out of `from` removed: with an edge after it, the relation's pointer moves (there is no
/// edge overwrite).
fn remove(from: Place, relation: &str) -> GraphWrite {
    GraphWrite::RemoveEdges {
        from,
        relation: relation.into(),
    }
}
use Place::{New, Node, Token};

#[test]
fn nodes_are_added_and_edges_added_or_moved() {
    let (mut g, t) = graph(8, 4);
    let list = [
        entity(),
        entity(),
        remove(New(0), "slot/1"),
        edge(New(0), "slot/1", New(1), 1.0),
        edge(Token, "read", New(1), 0.25),
    ];
    let a = apply_writes(&mut g, Some(t), &list).unwrap();
    let (e3, e5) = (a.nodes[0].1, a.nodes[1].1);
    assert_eq!(
        a.nodes,
        vec![(NodeKind::Entity, e3), (NodeKind::Entity, e5)]
    );
    assert_eq!(
        a.edges,
        vec![
            (e3, "slot/1".to_string(), e5, 1.0),
            (t, "read".to_string(), e5, 0.25)
        ]
    );
    // a second list on the nodes already there: the moved relation keeps one edge, the added one gains one
    let again = [
        remove(Node(e3), "slot/1"),
        edge(Node(e3), "slot/1", Node(e3), 2.0),
        edge(Token, "read", Node(e3), 0.5),
    ];
    let b = apply_writes(&mut g, Some(t), &again).unwrap();
    assert!(b.nodes.is_empty());
    let slot = g.types.get("slot/1").unwrap();
    let out: Vec<_> = (g.outgoing(e3).as_slice().iter())
        .filter(|e| e.rel == slot)
        .collect();
    assert_eq!((out.len(), out[0].dst, out[0].weight), (1, e3, 2.0));
    assert_eq!(g.outgoing(t).as_slice().len(), 2);
    assert!(apply_writes(&mut g, Some(t), &[]).unwrap().is_empty());
    // no word is being accepted: a write naming its Token is refused
    assert_eq!(
        apply_writes(&mut g, None, &[edge(Token, "read", Node(e3), 1.0)]),
        Err(WriteRefusal::NoToken)
    );
}

#[test]
fn a_refused_list_names_its_cause_and_writes_nothing() {
    // the graph holds only its Token
    let unchanged = |g: &Graph, t| {
        assert_eq!(g.len(), 1);
        assert!(g.outgoing(t).as_slice().is_empty());
    };
    // nodes: one Entity fits (the budget counts typed nodes, not Tokens), a second does not
    let (mut g, t) = graph(1, 4);
    let two = [entity(), edge(Token, "read", New(0), 1.0), entity()];
    assert_eq!(
        apply_writes(&mut g, Some(t), &two),
        Err(WriteRefusal::Budget("max_nodes"))
    );
    unchanged(&g, t);
    // edges of an existing source: one fits, two do not
    let (mut g, t) = graph(8, 1);
    let fan = [
        entity(),
        entity(),
        edge(Token, "read", New(0), 1.0),
        edge(Token, "read", New(1), 1.0),
    ];
    assert_eq!(
        apply_writes(&mut g, Some(t), &fan),
        Err(WriteRefusal::Budget("max_edges"))
    );
    unchanged(&g, t);
    // edges of a node the list itself adds
    let wide = [
        entity(),
        entity(),
        remove(New(0), "slot/1"),
        edge(New(0), "slot/1", New(1), 1.0),
        remove(New(0), "slot/2"),
        edge(New(0), "slot/2", New(1), 1.0),
    ];
    assert_eq!(
        apply_writes(&mut g, Some(t), &wide),
        Err(WriteRefusal::Budget("max_edges"))
    );
    unchanged(&g, t);
    // a moved relation the source already holds takes no room
    let first = [
        entity(),
        remove(Token, "focus"),
        edge(Token, "focus", New(0), 1.0),
    ];
    apply_writes(&mut g, Some(t), &first).unwrap();
    let over = [
        entity(),
        remove(Token, "focus"),
        edge(Token, "focus", New(0), 2.0),
    ];
    apply_writes(&mut g, Some(t), &over).unwrap();
    assert_eq!(g.outgoing(t).as_slice().len(), 1);
    // what is not there
    let (mut g, t) = graph(8, 4);
    for (list, cause) in [
        (
            vec![edge(Token, "read", New(0), 1.0)],
            WriteRefusal::NoNew(0),
        ),
        (
            // added only after the edge that names it
            vec![edge(Token, "read", New(0), 1.0), entity()],
            WriteRefusal::NoNew(0),
        ),
        (
            vec![entity(), edge(Token, "read", Node(99), 1.0)],
            WriteRefusal::NoNode(99),
        ),
        (
            vec![entity(), edge(Token, "read", New(0), f64::NAN)],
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
        edge(Token, "offer", Node(first), 1.0),
        edge(Token, "offer", Node(first), 2.0),
    ];
    apply_writes(&mut g, Some(t), &full).unwrap();
    // the node holds its budget: an added edge is refused, nothing written
    let more = [edge(Token, "other", Node(first), 1.0)];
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
        edge(Token, "other", Node(first), 1.0),
        edge(Token, "offer", Node(first), 3.0),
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
    assert_eq!(g.outgoing(t).as_slice().len(), 2);
    let mark = g.types.get("mark").unwrap();
    assert_eq!(g.attr(first, mark), Some(&qlm_alu::Value::Bool(true)));
    // added before the removal, the peak is over the budget: refused whole
    let late = [
        edge(Token, "other", Node(first), 1.0),
        GraphWrite::RemoveEdges {
            from: Token,
            relation: "offer".into(),
        },
    ];
    let edges = g.outgoing(t).as_slice().len();
    assert_eq!(
        apply_writes(&mut g, Some(t), &late),
        Err(WriteRefusal::Budget("max_edges"))
    );
    assert_eq!(g.outgoing(t).as_slice().len(), edges, "nothing written");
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

fn attr(at: Place, name: &str, value: qlm_alu::Value) -> GraphWrite {
    GraphWrite::Attr {
        at,
        name: name.into(),
        value,
    }
}

/// An attribute is checked before anything is written, as an edge is: on a node outside the open region, or with a
/// reference to a node that is not on the graph, the list is refused whole (the edge before it is not written).
#[test]
fn attributes_are_checked_before_anything_is_written() {
    let (mut g, first) = graph(8, 4);
    let _region = g
        .open_region(StateBudgets {
            max_nodes: 4,
            max_edges: 4,
            max_dense_values: 0,
        })
        .unwrap();
    let prov = Provenance {
        mode: Mode::Observed,
        by: None,
        op: "test".into(),
    };
    let (a, b) = (
        g.add_node(qlm_block::state::NodeKind::Goal, prov.clone())
            .unwrap(),
        g.add_node(qlm_block::state::NodeKind::Goal, prov).unwrap(),
    );
    let outside = [
        edge(Node(a), "link", Node(b), 1.0),
        attr(Node(first), "mark", qlm_alu::Value::Bool(true)),
    ];
    assert!(matches!(
        apply_writes(&mut g, None, &outside),
        Err(WriteRefusal::State(_))
    ));
    assert!(g.outgoing(a).as_slice().is_empty(), "nothing written");
    let dangling = [
        edge(Node(a), "link", Node(b), 1.0),
        attr(Node(a), "points", qlm_alu::Value::Ref(qlm_alu::NodeId(99))),
    ];
    assert_eq!(
        apply_writes(&mut g, None, &dangling),
        Err(WriteRefusal::NoReference)
    );
    assert!(g.outgoing(a).as_slice().is_empty(), "nothing written");
    // a reference to a node that is there is set
    let ok = [attr(
        Node(a),
        "points",
        qlm_alu::Value::Ref(qlm_alu::NodeId(b as u64)),
    )];
    assert_eq!(apply_writes(&mut g, None, &ok).unwrap().attrs.len(), 1);
}

/// What is not there: an attribute or a removal on a node that is not on the graph is refused, naming it. A removal
/// of a relation the graph has never named is a no-op that is still recorded, and names no new type.
#[test]
fn missing_nodes_are_refused_and_unknown_relations_are_not_interned() {
    let (mut g, t) = graph(8, 4);
    for w in [
        attr(Node(99), "mark", qlm_alu::Value::Bool(true)),
        GraphWrite::RemoveEdges {
            from: Node(99),
            relation: "offer".into(),
        },
    ] {
        assert_eq!(
            apply_writes(&mut g, Some(t), &[w]),
            Err(WriteRefusal::NoNode(99))
        );
    }
    let never = [GraphWrite::RemoveEdges {
        from: Token,
        relation: "never/named".into(),
    }];
    let a = apply_writes(&mut g, Some(t), &never).unwrap();
    assert_eq!(a.removed, vec![(t, "never/named".to_string())]);
    assert!(g.types.get("never/named").is_none());
}

/// `Earlier` names an edge's target as it names a source; removals and edges in one list apply in order.
#[test]
fn earlier_targets_and_moves_by_removal() {
    let (mut g, first) = graph(8, 4);
    g.add(8);
    let t = *g.token_nodes().last().unwrap();
    let list = [
        edge(Token, "back", Place::Earlier(1), 0.5),
        remove(Token, "focus"),
        edge(Token, "focus", Node(first), 1.0),
        remove(Token, "focus"),
        edge(Token, "focus", Place::Earlier(1), 2.0),
    ];
    let a = apply_writes(&mut g, Some(t), &list).unwrap();
    assert_eq!(a.edges[0], (t, "back".to_string(), first, 0.5));
    let focus = g.types.get("focus").unwrap();
    let out = g.edges(t, focus);
    assert_eq!((out.len(), out[0].dst, out[0].weight), (1, first, 2.0));
}

/// A dense row is written as data: declared at its width, recorded by node; a row of another width than its type's,
/// a value that is not finite, or more values than the scope's budget is refused before anything is written.
#[test]
fn rows_are_checked_and_recorded() {
    let mut g = Graph::new();
    g.set_state_budgets(StateBudgets {
        max_nodes: 8,
        max_edges: 4,
        max_dense_values: 3,
    });
    g.add(7);
    let t = *g.token_nodes().last().unwrap();
    let row = |values: Vec<f64>| GraphWrite::Row {
        at: Token,
        name: "posterior".into(),
        values,
    };
    let a = apply_writes(&mut g, Some(t), &[row(vec![0.25, 0.75])]).unwrap();
    assert_eq!(a.rows, vec![(t, "posterior".to_string())]);
    let p = g.types.get("posterior").unwrap();
    assert_eq!(g.dense(t, p), Some(&[0.25, 0.75][..]));
    let mark = [attr(Token, "mark", qlm_alu::Value::Bool(true))];
    for (bad, cause) in [
        (row(vec![1.0]), WriteRefusal::RowWidth("posterior".into())),
        (row(vec![f64::NAN, 1.0]), WriteRefusal::Weight),
        (row(vec![]), WriteRefusal::RowWidth("posterior".into())),
    ] {
        let list = [mark[0].clone(), bad];
        assert_eq!(apply_writes(&mut g, Some(t), &list), Err(cause));
        assert!(
            (g.types.get("mark")).and_then(|m| g.attr(t, m)).is_none(),
            "nothing written"
        );
    }
    // the same row again overwrites (no new values); a new row of 2 more values is past the budget of 3
    apply_writes(&mut g, Some(t), &[row(vec![0.5, 0.5])]).unwrap();
    let other = GraphWrite::Row {
        at: Token,
        name: "other".into(),
        values: vec![1.0, 2.0],
    };
    assert_eq!(
        apply_writes(&mut g, Some(t), &[mark[0].clone(), other]),
        Err(WriteRefusal::Budget("max_dense_values"))
    );
    assert_eq!(g.dense(t, p), Some(&[0.5, 0.5][..]));
}

/// One list, one pre-check: two rows of a type the list declares must have one width, and rows on a node the list
/// adds count against the dense budget like any other new row.
#[test]
fn rows_of_a_new_type_agree_and_new_nodes_rows_are_counted() {
    let mut g = Graph::new();
    g.set_state_budgets(StateBudgets {
        max_nodes: 8,
        max_edges: 4,
        max_dense_values: 2,
    });
    g.add(7);
    g.add(8);
    let nodes = g.token_nodes().to_vec();
    let row = |at: Place, values: Vec<f64>| GraphWrite::Row {
        at,
        name: "fresh".into(),
        values,
    };
    let two_widths = [
        row(Node(nodes[0]), vec![1.0]),
        row(Node(nodes[1]), vec![1.0, 2.0]),
    ];
    assert_eq!(
        apply_writes(&mut g, None, &two_widths),
        Err(WriteRefusal::RowWidth("fresh".into()))
    );
    assert!(g.types.get("fresh").is_none(), "nothing declared");
    // an Entity the list adds, with a row of 2 values, beside a Token row of 1: 3 values, over the budget of 2
    let before = g.len();
    let on_new = [
        entity(),
        GraphWrite::Row {
            at: New(0),
            name: "wide".into(),
            values: vec![1.0, 2.0],
        },
        GraphWrite::Row {
            at: Node(nodes[0]),
            name: "narrow".into(),
            values: vec![1.0],
        },
    ];
    assert_eq!(
        apply_writes(&mut g, None, &on_new),
        Err(WriteRefusal::Budget("max_dense_values"))
    );
    assert_eq!(g.len(), before, "nothing written");
}

fn node(kind: qlm_block::state::NodeKind) -> GraphWrite {
    GraphWrite::Node {
        kind,
        provenance: Provenance {
            mode: Mode::Observed,
            by: None,
            op: "test".into(),
        },
    }
}

/// A list adds nodes: later writes name them `Place::New(i)`, and the record lists them in order.
#[test]
fn a_list_adds_nodes_that_later_writes_name() {
    use qlm_block::state::NodeKind::{Goal, Result};
    let (mut g, t) = graph(4, 4);
    let w = apply_writes(
        &mut g,
        Some(t),
        &[
            node(Goal),
            node(Result),
            edge(Place::New(0), "test/has", Place::New(1), 0.5),
            edge(Token, "test/asks", Place::New(0), 1.0),
        ],
    )
    .unwrap();
    let [(k0, goal), (k1, result)] = w.nodes[..] else {
        panic!("two nodes: {:?}", w.nodes)
    };
    assert_eq!((k0, k1), (Goal, Result));
    assert_eq!(g.kind(goal), Some(Goal));
    let has = g.types.get("test/has").unwrap();
    assert_eq!(g.edges(goal, has)[0].dst, result);
    assert_eq!(w.edges[1], (t, "test/asks".into(), goal, 1.0));
}

/// Node writes are all or nothing with the rest of the list, count against the node and edge budgets, may not add
/// Tokens, and may not be named before they are added.
#[test]
fn node_writes_are_checked_before_anything_is_written() {
    use qlm_block::state::NodeKind::{Goal, Token as TokenKind};
    let (mut g, t) = graph(2, 1);
    let before = g.len();
    let refused = |g: &mut Graph, w: &[GraphWrite]| apply_writes(g, Some(t), w).unwrap_err();
    assert_eq!(
        refused(&mut g, &[node(TokenKind)]),
        WriteRefusal::Kind(TokenKind)
    );
    assert_eq!(
        refused(&mut g, &[edge(Token, "r", Place::New(0), 1.0), node(Goal)]),
        WriteRefusal::NoNew(0)
    );
    // a budget of one state node: two do not fit
    let (mut small, s) = graph(1, 1);
    assert!(matches!(
        apply_writes(&mut small, Some(s), &[node(Goal), node(Goal)]).unwrap_err(),
        WriteRefusal::Budget(_) | WriteRefusal::State(_)
    ));
    // a new node's edges count against max_edges
    assert_eq!(
        refused(
            &mut g,
            &[
                node(Goal),
                edge(Place::New(0), "r", Token, 1.0),
                edge(Place::New(0), "r", Token, 1.0),
            ]
        ),
        WriteRefusal::Budget("max_edges")
    );
    assert_eq!(g.len(), before, "nothing written");
}

#[test]
fn generic_clears_cannot_remove_version_or_dependency_edges() {
    use qlm_block::cycle::selection::names::DERIVED_FROM;
    use qlm_block::slots::versions::names::VALUE_OF;
    use qlm_block::slots::versions::names::{STATE_OF, VERSION_OF};
    use Place::*;
    for relation in [VALUE_OF, VERSION_OF, STATE_OF, DERIVED_FROM] {
        let (mut g, token) = graph(10, 8);
        apply_writes(
            &mut g,
            Some(token),
            &[entity(), edge(Token, relation, New(0), 1.0)],
        )
        .unwrap();
        let rel = g.types.get(relation).unwrap();
        let before = g.edges(token, rel);
        let size = (g.len(), g.types.len());
        for writes in [
            vec![remove(Token, relation)],
            vec![
                entity(),
                edge(Token, "unrelated", New(0), 1.0),
                remove(Token, relation),
                edge(Token, relation, New(0), 1.0),
            ],
        ] {
            assert_eq!(
                apply_writes(&mut g, Some(token), &writes),
                Err(WriteRefusal::ProtectedRelation(relation.into()))
            );
            assert_eq!((g.len(), g.types.len()), size);
            assert_eq!(g.edges(token, rel), before);
        }
    }
}
