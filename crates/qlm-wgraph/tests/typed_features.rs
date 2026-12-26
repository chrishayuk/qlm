//! Contracts of statistical features on typed nodes (`qlm_wgraph::typed_features`): scoring, isolation from token
//! prediction (also tested in `state.rs`), errors, and region lifetime.

use qlm_wgraph::basics::{NodeId, TypeId};
use qlm_wgraph::*;

fn prov(op: &str) -> Provenance {
    Provenance {
        mode: Mode::Supplied,
        by: None,
        op: op.into(),
    }
}

/// A graph with tokens 1, 3 (current) and three typed Result nodes, and a lift table from word 3.
fn setup() -> (Graph, NodeId, [NodeId; 3], LiftTable, TypeId, TypeId) {
    let mut g = Graph::new(&[], vec![], vec![0; 10], 9, true, Predict::Final);
    g.budgets.max_nodes = 100;
    g.budgets.max_addr = 10;
    g.set_state_budgets(StateBudgets {
        max_nodes: 8,
        max_edges: 4,
        max_dense_values: 0,
    });
    g.add(1);
    let r0 = g.add_node(NodeKind::Result, prov("a")).unwrap();
    g.add(3);
    let qn = g.current().unwrap();
    let r1 = g.add_node(NodeKind::Result, prov("b")).unwrap();
    let r2 = g.add_node(NodeKind::Result, prov("c")).unwrap();
    let (w, val) = (g.types.id("w"), g.types.id("val"));
    g.set_features(r0, val, &[(5, 1.0)]).unwrap();
    g.set_features(r1, val, &[(5, 0.5), (6, 1.0)]).unwrap();
    g.set_features(r2, val, &[(7, 1.0)]).unwrap();
    let mut lift = LiftTable::default();
    lift.map.insert((3, 5), 3.0);
    lift.map.insert((3, 6), 2.0);
    lift.map.insert((3, 7), 0.5); // below 1: never addresses
    (g, qn, [r0, r1, r2], lift, w, val)
}

#[test]
fn typed_nodes_are_scored_as_token_nodes_are() {
    let (mut g, qn, [r0, r1, _r2], lift, w, val) = setup();
    // r0: 1·1·(3−1) = 2; r1: 1·0.5·(3−1) + 1·1·(2−1) = 2; tied, so by node id.
    assert_eq!(
        g.address_typed(qn, w, val, &lift),
        vec![(r0, 2.0), (r1, 2.0)]
    );
    let via_contract = LiftTyped {
        q: w,
        k: val,
        table: &lift,
    }
    .address(&mut g, qn)
    .unwrap();
    assert_eq!(via_contract, vec![(r0, 2.0), (r1, 2.0)]);
    // Token addressing does not see typed features.
    assert!(g.address_from(qn, w, val, &lift).is_empty());
    // The query may be a typed node too: r1 has no `w` features, so it addresses nothing.
    assert!(g.address_typed(r1, w, val, &lift).is_empty());
}

#[test]
fn the_addressing_window_and_max_addr_apply() {
    let (mut g, qn, [_r0, r1, _r2], lift, w, val) = setup();
    g.budgets.max_nodes = 0; // no earlier token in the window: it starts at the current token, so r0 is out
    assert_eq!(g.address_typed(qn, w, val, &lift), vec![(r1, 2.0)]);
    g.budgets.max_nodes = 100;
    g.budgets.max_addr = 1;
    assert_eq!(g.address_typed(qn, w, val, &lift).len(), 1);
}

#[test]
fn rewriting_features_replaces_their_index_entries() {
    let (mut g, qn, [r0, r1, _r2], lift, w, val) = setup();
    g.set_features(r0, val, &[(7, 1.0)]).unwrap();
    assert_eq!(g.address_typed(qn, w, val, &lift), vec![(r1, 2.0)]);
    assert_eq!(g.features(r0, "val").get(&7), Some(&1.0));
    assert_eq!(g.features(r0, "val").get(&5), None);
}

#[test]
fn errors() {
    let (mut g, qn, [r0, ..], _lift, _w, val) = setup();
    let malformed = |m| Err(StateError::Malformed(m));
    assert_eq!(
        g.set_features(qn, val, &[(1, 1.0)]),
        malformed("token features are written by the token passes")
    );
    assert_eq!(
        g.set_features(r0, val, &[(1, f64::NAN)]),
        Err(StateError::Weight)
    );
    assert_eq!(
        g.set_features(r0, val, &[(1, 0.0)]),
        Err(StateError::Weight)
    );
    assert_eq!(
        g.set_features(r0, val, &[(1, 1.0), (1, 2.0)]),
        malformed("a feature value given twice")
    );
    assert_eq!(
        g.set_features(99, val, &[(1, 1.0)]),
        Err(StateError::NoNode(99))
    );
    let r = g
        .open_region(StateBudgets {
            max_nodes: 2,
            max_edges: 1,
            max_dense_values: 0,
        })
        .unwrap();
    assert_eq!(
        g.set_features(r0, val, &[(1, 1.0)]),
        malformed("a write outside the open region")
    );
    g.discard_region(&r).unwrap();
    let mut bare = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    assert_eq!(bare.set_features(0, val, &[]), Err(StateError::NoBudgets));
}

#[test]
fn regions_release_and_reindex_typed_features() {
    let (mut g, qn, [r0, r1, _r2], lift, w, val) = setup();
    let budgets = StateBudgets {
        max_nodes: 4,
        max_edges: 2,
        max_dense_values: 0,
    };
    let r = g.open_region(budgets).unwrap();
    let a = g.add_node(NodeKind::Result, prov("x")).unwrap();
    let b = g.add_node(NodeKind::Result, prov("y")).unwrap();
    g.set_features(a, val, &[(6, 4.0)]).unwrap();
    g.set_features(b, val, &[(5, 4.0)]).unwrap();
    assert_eq!(g.address_typed(qn, w, val, &lift)[0], (b, 8.0));
    g.discard_region(&r).unwrap();
    assert_eq!(
        g.address_typed(qn, w, val, &lift),
        vec![(r0, 2.0), (r1, 2.0)]
    );
    let r = g.open_region(budgets).unwrap();
    let a = g.add_node(NodeKind::Result, prov("x")).unwrap();
    let b = g.add_node(NodeKind::Result, prov("y")).unwrap();
    g.set_features(a, val, &[(6, 4.0)]).unwrap();
    g.set_features(b, val, &[(5, 4.0)]).unwrap();
    let m = g.commit_region(&r, &[b]).unwrap();
    let kept = m.get(b).unwrap();
    assert_eq!(kept, a); // compacted to the region's start
    assert_eq!(
        g.address_typed(qn, w, val, &lift),
        vec![(kept, 8.0), (r0, 2.0), (r1, 2.0)]
    );
}

#[test]
fn lift_overflow_is_distinct_from_no_match() {
    let (mut g, qn, [r0, r1, _], lift, q, k) = setup();
    let address = LiftTyped { q, k, table: &lift };
    assert_eq!(address.address(&mut g, r1), Ok(vec![]));
    g.budgets.max_addr = 1;
    g.set_features(r0, k, &[(5, -f64::MAX)]).unwrap();
    assert_eq!(address.address(&mut g, qn), Err(StateError::Weight));
}

#[test]
fn vacated_token_keys_keep_their_place_but_typed_keys_reenter_last() {
    let (mut g, q, [owner, ..], _, word, _) = setup();
    let token = g.token_nodes()[0];
    let key = g.types.id("posting-order");
    let mut lift = LiftTable::default();
    // With weight 1/8 these contribute 2^53, 1, and 1. The last two
    // disappear if added separately after the first contribution.
    let large = (1_u64 << 53) as f64;
    lift.map.insert((3, 7), large * 8.);
    lift.map.insert((3, 8), 9.);
    lift.map.insert((3, 9), 9.);
    let first = [(7, 0.125)];
    let again = [(9, 0.125), (8, 0.125), (7, 0.125)];
    let limit = g.budgets.max_feat;
    g.budgets.max_feat = 0;
    g.write(token, key, &first.into_iter().collect()).unwrap();
    g.budgets.max_feat = limit;
    g.set_features(owner, key, &first).unwrap();
    g.set_features(owner, key, &[]).unwrap();
    assert!(g.address_from(q, word, key, &lift).is_empty());
    assert!(g.address_typed(q, word, key, &lift).is_empty());

    g.write(token, key, &again.into_iter().collect()).unwrap();
    g.set_features(owner, key, &again).unwrap();
    assert_eq!(g.address_from(q, word, key, &lift), [(token, large)]);
    assert_eq!(g.address_typed(q, word, key, &lift), [(owner, large + 2.)]);
}

#[test]
fn a_released_middle_value_leaves_the_order_of_the_others() {
    let (mut g, q, [owner, other, _], _, word, _) = setup();
    let key = g.types.id("posting-order");
    let mut lift = LiftTable::default();
    // Values 5, 7 and 8 contribute 1, 1 and 2^53. Their sum is exact only
    // while 8 stays last: moving it into the place of 6 loses both ones.
    let large = (1_u64 << 53) as f64;
    for (value, l) in [(5, 9.), (6, 9.), (7, 9.), (8, large * 8.)] {
        lift.map.insert((3, value), l);
    }
    let kept = [(5, 0.125), (7, 0.125), (8, 0.125)];
    g.set_features(owner, key, &kept[..1]).unwrap();
    g.set_features(other, key, &[(6, 0.125)]).unwrap();
    g.set_features(owner, key, &kept).unwrap();
    g.set_features(other, key, &[]).unwrap();
    let exact = [(owner, large + 2.)];
    assert_eq!(g.address_typed(q, word, key, &lift), exact);

    // The same through a region that releases one node and renumbers another.
    let region = g
        .open_region(StateBudgets {
            max_nodes: 2,
            max_edges: 0,
            max_dense_values: 0,
        })
        .unwrap();
    let dropped = g.add_node(NodeKind::Result, prov("dropped")).unwrap();
    let inner = g.add_node(NodeKind::Result, prov("kept")).unwrap();
    g.set_features(dropped, key, &[(6, 0.125)]).unwrap();
    g.set_features(inner, key, &kept).unwrap();
    let moved = g.commit_region(&region, &[inner]).unwrap().get(inner);
    assert_eq!(moved, Some(dropped));
    let both = [exact[0], (dropped, large + 2.)];
    assert_eq!(g.address_typed(q, word, key, &lift), both);
}
