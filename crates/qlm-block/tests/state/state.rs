//! Contracts of typed working-graph state and the common addressing interface.

use qlm_alu::{BigInt, NodeId as AluNode, Value as Exact};
use qlm_block::state::*;

fn prov(op: &str) -> Provenance {
    Provenance {
        mode: Mode::Observed,
        by: None,
        op: op.into(),
    }
}

fn graph() -> Graph {
    let mut g = Graph::new();
    g.set_state_budgets(StateBudgets {
        max_nodes: 4,
        max_edges: 2,
        max_dense_values: 0,
    });
    g
}

fn int(i: i64) -> Exact {
    Exact::Int(BigInt::from(i))
}

#[test]
fn typed_state_needs_budgets() {
    let mut g = Graph::new();
    g.add(1);
    assert_eq!(
        g.add_node(NodeKind::Entity, prov("e")),
        Err(StateError::NoBudgets)
    );
    let t = g.types.id("v");
    assert_eq!(g.set_attr(0, t, int(1)), Err(StateError::NoBudgets));
    assert_eq!(g.add_edge(0, t, 0, 1.0), Err(StateError::NoBudgets));
}

#[test]
fn node_budget_and_kinds() {
    let mut g = graph();
    g.add(1);
    assert!(matches!(
        g.add_node(NodeKind::Token, prov("t")),
        Err(StateError::Budget(_))
    ));
    for _ in 0..4 {
        g.add_node(NodeKind::Quantity, prov("q")).unwrap();
    }
    assert_eq!(
        g.add_node(NodeKind::Quantity, prov("q")),
        Err(StateError::Budget("max_nodes"))
    );
    assert_eq!(g.kind(0), Some(NodeKind::Token));
    assert_eq!(g.kind(1), Some(NodeKind::Quantity));
    assert_eq!(g.nodes_of(NodeKind::Quantity), vec![1, 2, 3, 4]);
    assert_eq!(g.provenance(2).unwrap().op, "q");
    assert_eq!(g.kind(99), None);
}

#[test]
fn attributes_set_replace_and_index() {
    let mut g = graph();
    let a = g.add_node(NodeKind::Quantity, prov("a")).unwrap();
    let b = g.add_node(NodeKind::Quantity, prov("b")).unwrap();
    let v = g.types.id("value");
    g.set_attr(a, v, int(7)).unwrap();
    g.set_attr(b, v, int(7)).unwrap();
    assert_eq!(g.with_attr(v, &int(7)), vec![a, b]);
    g.set_attr(a, v, int(9)).unwrap(); // replaces, and leaves the old value's index
    assert_eq!(g.attr(a, v), Some(&int(9)));
    assert_eq!(g.with_attr(v, &int(7)), vec![b]);
    assert_eq!(g.with_attr(v, &int(9)), vec![a]);
    assert_eq!(g.set_attr(42, v, int(1)), Err(StateError::NoNode(42)));
}

#[test]
fn edges_add_set_remove_and_reverse() {
    let mut g = graph();
    let e = g.add_node(NodeKind::Entity, prov("mary")).unwrap();
    let k = g.add_node(NodeKind::Entity, prov("kitchen")).unwrap();
    let h = g.add_node(NodeKind::Entity, prov("hall")).unwrap();
    let at = g.types.id("at");
    g.add_edge(e, at, k, 1.0).unwrap();
    assert_eq!(g.incoming(k, at), vec![e]);
    g.set_edge(e, at, h, 1.0).unwrap(); // a slot overwrite
    assert_eq!(g.edges(e, at).len(), 1);
    assert_eq!(g.edges(e, at)[0].dst, h);
    assert!(g.incoming(k, at).is_empty());
    assert_eq!(g.incoming(h, at), vec![e]);
    let holds = g.types.id("holds");
    g.add_edge(e, holds, k, 0.5).unwrap();
    assert_eq!(
        g.add_edge(e, holds, h, 0.5),
        Err(StateError::Budget("max_edges"))
    );
    assert_eq!(g.add_edge(e, holds, h, f64::NAN), Err(StateError::Weight));
    assert_eq!(g.remove_edges(e, holds), Ok(1));
    assert_eq!(g.remove_edges(99, holds), Ok(0));
}

#[test]
fn identity_is_shared_with_the_computation_crates() {
    let mut g = graph();
    g.add(3);
    let r = g.add_node(NodeKind::Result, prov("add")).unwrap();
    let alu = AluNode::from_index(r);
    assert_eq!(alu, AluNode::from_index(r));
    // A reference held as an exact value resolves back to the same node.
    let as_value = Exact::Ref(alu);
    let Exact::Ref(back) = as_value else {
        unreachable!()
    };
    assert_eq!(g.resolve(back), Some(r));
    assert_eq!(g.resolve(AluNode(1_000)), None);
    assert_eq!(g.resolve(AluNode::from_index(1_000)), None);
    let m = ModelRef([7; 32]);
    g.set_model_ref(r, m).unwrap();
    assert_eq!(g.model_ref(r), Some(m));
}

#[test]
fn equal_values_and_both_ends_of_a_relation_are_found() {
    let mut g = graph();
    g.add(1);
    let v = g.types.id("value");
    let [a, b, c] = ["a", "b", "c"].map(|op| g.add_node(NodeKind::Quantity, prov(op)).unwrap());
    for (n, x) in [(a, 5), (b, 5), (c, 6)] {
        g.set_attr(n, v, int(x)).unwrap();
    }
    assert_eq!(g.with_attr(v, &int(5)), [a, b]);
    let r = g.types.id("derived_from");
    g.add_edge(c, r, a, 0.25).unwrap();
    g.add_edge(c, r, b, 0.75).unwrap();
    let to: Vec<_> = g.edges(c, r).iter().map(|e| (e.dst, e.weight)).collect();
    assert_eq!(to, [(a, 0.25), (b, 0.75)]);
    assert_eq!(g.incoming(a, r), [c]);
}

/// An overwrite refused for the edge budget keeps the old value; a refused multi-item write can be
/// checked first with `room_for`.
#[test]
fn a_refused_overwrite_keeps_the_old_value() {
    let mut g = Graph::new();
    g.set_state_budgets(StateBudgets {
        max_nodes: 4,
        max_edges: 1,
        max_dense_values: 0,
    });
    let (a, b, c) = (
        g.add_node(NodeKind::Entity, prov("e")).unwrap(),
        g.add_node(NodeKind::Entity, prov("e")).unwrap(),
        g.add_node(NodeKind::Entity, prov("e")).unwrap(),
    );
    let (slot, other) = (g.types.id("slot/0"), g.types.id("other"));
    g.set_edge(a, slot, b, 1.0).unwrap();
    g.set_edge(a, slot, c, 2.0).unwrap(); // an overwrite within the budget
    assert_eq!(g.edges(a, slot).len(), 1);
    assert_eq!(g.edges(a, slot)[0].dst, c);
    g.remove_edges(a, slot).unwrap();
    g.add_edge(a, other, b, 1.0).unwrap(); // the budget is now used by another relation
    assert!(g.set_edge(a, slot, c, 3.0).is_err());
    assert_eq!(g.edges(a, other).len(), 1);
    assert!(g.set_edge(a, other, c, f64::NAN).is_err());
    assert_eq!(
        g.edges(a, other)[0].dst,
        b,
        "a refused overwrite keeps the old value"
    );
    assert!(g.room_for(1, &[(b, 1)]).is_ok());
    assert!(g.room_for(2, &[]).is_err());
    assert!(g.room_for(0, &[(a, 1)]).is_err());
    assert!(g.room_for(0, &[(99, 0)]).is_err());
}

#[test]
fn every_mode_has_one_name_and_names_round_trip() {
    let names: Vec<&str> = Mode::ALL.iter().map(|m| m.name()).collect();
    assert_eq!(
        names,
        [
            "statistical",
            "supplied",
            "acquired",
            "verified",
            "unverified-native",
            "observed",
            "intervention"
        ]
    );
    for m in Mode::ALL {
        assert_eq!(Mode::from_name(m.name()), Some(m));
    }
    assert_eq!(Mode::from_name("native"), None);
    assert_eq!(Mode::from_name("Supplied"), None);
}

#[test]
fn a_substituted_value_is_recorded_as_unverified_native() {
    let mut g = graph();
    let n = g
        .add_node(
            NodeKind::Result,
            Provenance {
                mode: Mode::UnverifiedNative,
                by: None,
                op: "MUL".into(),
            },
        )
        .unwrap();
    assert_eq!(g.provenance(n).unwrap().mode, Mode::UnverifiedNative);
}
