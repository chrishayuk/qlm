//! Contracts of scoped regions (`qlm_block::state::region`): lifetime, isolation, reference validity, provenance and
//! bounds.

use qlm_alu::{BigInt, NodeId as AluNode, Value as Exact};
use qlm_block::state::NodeId;
use qlm_block::state::*;

fn prov(mode: Mode, op: &str) -> Provenance {
    Provenance {
        mode,
        by: None,
        op: op.into(),
    }
}

fn int(i: i64) -> Exact {
    Exact::Int(BigInt::from(i))
}

fn budgets(max_nodes: usize, max_edges: usize) -> StateBudgets {
    StateBudgets {
        max_nodes,
        max_edges,
        max_dense_values: 0,
    }
}

/// A document graph with two persistent nodes: an entity and a quantity linked to it.
fn document() -> (Graph, NodeId, NodeId) {
    let mut g = Graph::new();
    g.set_state_budgets(budgets(8, 4));
    let e = g
        .add_node(NodeKind::Entity, prov(Mode::Observed, "e"))
        .unwrap();
    let q = g
        .add_node(NodeKind::Quantity, prov(Mode::Observed, "q"))
        .unwrap();
    let value = g.types.id("value");
    let of = g.types.id("of");
    g.set_attr(q, value, int(3)).unwrap();
    g.add_edge(q, of, e, 1.0).unwrap();
    (g, e, q)
}

/// Everything observable about a node: kind, provenance, model reference, attributes and edges.
fn snapshot(g: &Graph, n: NodeId) -> String {
    let attrs: Vec<String> = ["value", "of", "from", "ref", "level"]
        .iter()
        .filter_map(|t| {
            let t = g.types.get(t)?;
            g.attr(n, t).map(|v| format!("{t}={v:?}"))
        })
        .collect();
    format!(
        "{:?} {:?} {:?} {attrs:?} {:?}",
        g.kind(n),
        g.provenance(n),
        g.model_ref(n),
        g.outgoing(n).as_slice()
    )
}

#[test]
fn a_discarded_region_releases_its_nodes_and_their_index_entries() {
    let (mut g, e, q) = document();
    let (value, from) = (g.types.id("value"), g.types.id("from"));
    let before = (
        g.len(),
        snapshot(&g, e),
        snapshot(&g, q),
        g.with_attr(value, &int(3)),
    );
    let r = g.open_region(budgets(16, 4)).unwrap();
    assert_eq!(r.start(), 2);
    for i in 0..10 {
        let n = g
            .add_node(NodeKind::Result, prov(Mode::Supplied, "add"))
            .unwrap();
        g.set_attr(n, value, int(3 + i)).unwrap();
        g.add_edge(n, from, q, 1.0).unwrap();
    }
    assert_eq!(g.with_attr(value, &int(3)).len(), 2);
    assert_eq!(g.incoming(q, from).len(), 10);
    g.discard_region(&r).unwrap();
    assert_eq!(g.open_regions(), 0);
    let after = (
        g.len(),
        snapshot(&g, e),
        snapshot(&g, q),
        g.with_attr(value, &int(3)),
    );
    assert_eq!(before, after);
    assert!(g.incoming(q, from).is_empty());
    assert!(g.with_attr(value, &int(7)).is_empty());
    // The released typed nodes no longer count against the document's budget: six more fit.
    g.room_for(6, &[]).unwrap();
    assert_eq!(g.room_for(7, &[]), Err(StateError::Budget("max_nodes")));
}

#[test]
fn a_kept_region_leaves_every_node_with_its_id_and_content() {
    let (mut g, _e, q) = document();
    let (value, from, rf) = (g.types.id("value"), g.types.id("from"), g.types.id("ref"));
    let r = g.open_region(budgets(16, 4)).unwrap();
    let a = g
        .add_node(NodeKind::Result, prov(Mode::Supplied, "add"))
        .unwrap();
    g.set_attr(a, value, int(5)).unwrap();
    g.add_edge(a, from, q, 1.0).unwrap();
    let b = g
        .add_node(NodeKind::Result, prov(Mode::Acquired, "cap"))
        .unwrap();
    g.set_model_ref(b, ModelRef([7; 32])).unwrap();
    g.add_edge(b, from, a, 0.5).unwrap();
    let goal = g
        .add_node(NodeKind::Goal, prov(Mode::Observed, "question"))
        .unwrap();
    g.set_attr(goal, rf, Exact::Ref(AluNode::from_index(b)))
        .unwrap();
    let before = g.clone();
    let revision = g.mutation_revision();
    g.keep_region(&r).unwrap();
    assert_eq!(g.first_difference(&before, &|_| false), None);
    assert_ne!(g.mutation_revision(), revision);
    assert_eq!((g.open_regions(), g.len()), (0, 5));
    // The indexes answer as before.
    assert_eq!(g.with_attr(value, &int(5)), vec![a]);
    assert_eq!(
        (g.incoming(a, from), g.incoming(q, from)),
        (vec![b], vec![a])
    );
    assert_eq!(g.nodes_of(NodeKind::Result), vec![a, b]);
    // The kept nodes count against the document's budget (2 + 3 of 8), and can be written again.
    g.room_for(3, &[]).unwrap();
    assert!(g.room_for(4, &[]).is_err());
    g.set_attr(a, value, int(6)).unwrap();
}

#[test]
fn only_the_regions_own_nodes_can_be_written() {
    let (mut g, e, q) = document();
    let (value, from) = (g.types.id("value"), g.types.id("from"));
    let before = snapshot(&g, q);
    let r = g.open_region(budgets(4, 4)).unwrap();
    let n = g
        .add_node(NodeKind::Result, prov(Mode::Supplied, "x"))
        .unwrap();
    let outside = Err(StateError::Malformed("a write outside the open region"));
    assert_eq!(g.set_attr(q, value, int(9)), outside);
    assert_eq!(g.add_edge(q, from, n, 1.0), outside);
    assert_eq!(g.remove_edges(q, from), outside.clone().map(|_: ()| 0));
    assert_eq!(g.set_provenance(e, prov(Mode::Statistical, "y")), outside);
    assert_eq!(g.set_model_ref(e, ModelRef([1; 32])), outside);
    assert_eq!(g.room_for(0, &[(q, 1)]), outside);
    // Pointing at a node outside is allowed.
    g.add_edge(n, from, q, 1.0).unwrap();
    assert_eq!(snapshot(&g, q), before);
    g.discard_region(&r).unwrap();
    g.set_attr(q, value, int(9)).unwrap();
}

#[test]
fn a_region_is_bounded_by_its_own_budgets_and_a_kept_one_by_the_enclosing_ones() {
    let (mut g, _e, q) = document();
    let from = g.types.id("from");
    let r = g.open_region(budgets(7, 2)).unwrap();
    let mut made = Vec::new();
    for _ in 0..7 {
        made.push(
            g.add_node(NodeKind::Result, prov(Mode::Supplied, "x"))
                .unwrap(),
        );
    }
    assert_eq!(
        g.add_node(NodeKind::Result, prov(Mode::Supplied, "x")),
        Err(StateError::Budget("max_nodes"))
    );
    g.add_edge(made[0], from, q, 1.0).unwrap();
    g.add_edge(made[0], from, q, 1.0).unwrap();
    assert_eq!(
        g.add_edge(made[0], from, q, 1.0),
        Err(StateError::Budget("max_edges"))
    );
    // The document holds 2 of 8: keeping 7 does not fit, and the refusal changes nothing.
    let before = g.clone();
    let full = Err(StateError::Budget("max_nodes"));
    assert_eq!(g.keep_region(&r), full);
    assert_eq!(g.first_difference(&before, &|_| false), None);
    assert_eq!((g.len(), g.open_regions()), (9, 1));
    g.discard_region(&r).unwrap();
    let r = g.open_region(budgets(7, 2)).unwrap();
    for _ in 0..6 {
        g.add_node(NodeKind::Result, prov(Mode::Supplied, "x"))
            .unwrap();
    }
    g.keep_region(&r).unwrap();
    assert_eq!((g.room_for(0, &[]), g.room_for(1, &[])), (Ok(()), full));
}

#[test]
fn a_kept_node_must_fit_the_enclosing_edge_budget() {
    let (mut g, _e, q) = document();
    let from = g.types.id("from");
    let r = g.open_region(budgets(4, 8)).unwrap();
    let n = g
        .add_node(NodeKind::Result, prov(Mode::Supplied, "x"))
        .unwrap();
    for _ in 0..5 {
        g.add_edge(n, from, q, 1.0).unwrap();
    }
    assert_eq!(g.keep_region(&r), Err(StateError::Budget("max_edges")));
    g.remove_edges(n, from).unwrap();
    g.keep_region(&r).unwrap();
}

#[test]
fn regions_nest_and_close_innermost_first() {
    let (mut g, _e, q) = document();
    let from = g.types.id("from");
    let outer = g.open_region(budgets(4, 4)).unwrap();
    let a = g
        .add_node(NodeKind::Result, prov(Mode::Supplied, "a"))
        .unwrap();
    let inner = g.open_region(budgets(4, 4)).unwrap();
    assert_eq!(inner.start(), a + 1);
    // The outer region's nodes are outside the inner one.
    assert!(g.add_edge(a, from, q, 1.0).is_err());
    let b = g
        .add_node(NodeKind::Result, prov(Mode::Supplied, "b"))
        .unwrap();
    g.add_edge(b, from, a, 1.0).unwrap();
    let _c = g
        .add_node(NodeKind::Result, prov(Mode::Supplied, "c"))
        .unwrap();
    let early = Err(StateError::Malformed(
        "a region closed before the regions inside it",
    ));
    assert_eq!(g.keep_region(&outer), early);
    assert_eq!(g.discard_region(&outer), early);
    g.keep_region(&inner).unwrap();
    // A closed handle is refused; the kept nodes now belong to the outer region.
    let closed = Err(StateError::Malformed("a region that is not open"));
    assert_eq!(g.keep_region(&inner), closed);
    assert_eq!(g.discard_region(&inner), closed);
    g.add_edge(b, from, q, 1.0).unwrap();
    g.discard_region(&outer).unwrap();
    assert_eq!(g.len(), 2);
    assert!(g.incoming(q, from).is_empty());
}

#[test]
fn regions_need_budgets() {
    let mut g = Graph::new();
    assert_eq!(g.open_region(budgets(1, 1)), Err(StateError::NoBudgets));
}

#[test]
#[should_panic(expected = "a token added while a working-graph region is open")]
fn tokens_cannot_enter_an_open_region() {
    let mut g = Graph::new();
    g.set_state_budgets(budgets(4, 4));
    g.add(1);
    let _r = g.open_region(budgets(4, 4)).unwrap();
    g.add(2);
}

#[test]
fn a_released_id_is_reused_and_old_references_are_not_confused_with_it() {
    let (mut g, _e, q) = document();
    let value = g.types.id("value");
    let r = g.open_region(budgets(4, 4)).unwrap();
    let old = g
        .add_node(NodeKind::Result, prov(Mode::Supplied, "x"))
        .unwrap();
    g.set_attr(old, value, int(41)).unwrap();
    g.discard_region(&r).unwrap();
    let new = g
        .add_node(NodeKind::Result, prov(Mode::Supplied, "y"))
        .unwrap();
    assert_eq!(new, old);
    assert_eq!(g.attr(new, value), None);
    assert!(g.with_attr(value, &int(41)).is_empty());
    assert_eq!(g.attr(q, value), Some(&int(3)));
}

/// A region's dense rows are the last ones (what discarding it relies on, visiting them from the end): a
/// dense write to a node before the open region is refused, in an inner region to a node of the outer one too.
/// A kept region leaves every row as it was; a discarded one releases its rows and no other. The rows stay readable
/// by node and in order.
#[test]
fn a_dense_write_before_the_open_region_is_refused_and_closing_keeps_or_releases_all_its_rows() {
    let (mut g, e, q) = document();
    let dense = |n| StateBudgets {
        max_nodes: n,
        max_edges: 4,
        max_dense_values: 64,
    };
    g.set_state_budgets(dense(16));
    let (t, u) = (
        g.declare_dense("t", 2).unwrap(),
        g.declare_dense("u", 1).unwrap(),
    );
    g.set_dense(q, t, &[1.0, 2.0]).unwrap();
    g.set_dense(e, u, &[9.0]).unwrap();
    let outside = Err(StateError::Malformed("a write outside the open region"));
    let r = g.open_region(dense(8)).unwrap();
    assert_eq!(g.set_dense(q, t, &[3.0, 4.0]), outside);
    assert_eq!(g.set_dense(e, t, &[3.0, 4.0]), outside);
    let node = |g: &mut Graph| {
        g.add_node(NodeKind::Result, prov(Mode::Supplied, "x"))
            .unwrap()
    };
    let (a, b, c) = (node(&mut g), node(&mut g), node(&mut g));
    g.set_dense(a, t, &[5.0, 6.0]).unwrap();
    g.set_dense(c, t, &[7.0, 8.0]).unwrap();
    g.set_dense(b, u, &[1.5]).unwrap();
    g.set_dense(c, u, &[2.5]).unwrap();
    g.set_dense(a, t, &[5.5, 6.5]).unwrap();
    // an inner region: the outer region's nodes are before it
    let inner = g.open_region(dense(4)).unwrap();
    assert_eq!(g.set_dense(a, t, &[0.0, 0.0]), outside);
    let d = node(&mut g);
    g.set_dense(d, t, &[3.5, 4.5]).unwrap();
    g.discard_region(&inner).unwrap();
    assert_eq!(g.dense(a, t), Some(&[5.5, 6.5][..]));
    g.keep_region(&r).unwrap();
    assert_eq!(
        (g.dense(c, t), g.dense(c, u), g.dense(b, u)),
        (Some(&[7.0, 8.0][..]), Some(&[2.5][..]), Some(&[1.5][..]))
    );
    assert_eq!(
        (g.dense(q, t), g.dense(e, u)),
        (Some(&[1.0, 2.0][..]), Some(&[9.0][..]))
    );
    let rows = g.dense_rows(t).unwrap();
    assert_eq!(
        (0..rows.len()).map(|i| rows.row(i)).collect::<Vec<_>>(),
        [[1.0, 2.0], [5.5, 6.5], [7.0, 8.0]]
    );
    assert_eq!(g.dense_rows(u).unwrap().len(), 3);
    // a second region takes back only its own row
    let r = g.open_region(dense(4)).unwrap();
    let f = node(&mut g);
    g.set_dense(f, t, &[0.5, 0.5]).unwrap();
    g.discard_region(&r).unwrap();
    assert_eq!(g.dense_rows(t).unwrap().len(), 3);
    assert_eq!(g.dense(c, t), Some(&[7.0, 8.0][..]));
}

/// Node ids only grow: whatever regions open and are kept or discarded, a node made later has a larger
/// id than every live node made before it. A temporal check by id (a re-point refused to a Result written after
/// its mention) depends on it, and ids released by a closed region are reused.
#[test]
fn node_ids_follow_creation_order_through_region_reuse() {
    let mut g = Graph::new();
    g.set_state_budgets(budgets(10_000, 4));
    let seq = g.types.id("seq");
    let mut made = 0i64;
    let (mut highest, mut reused) = (None::<NodeId>, 0usize);
    let mut open: Vec<Region> = Vec::new();
    let mut rng = 0x2545f4914f6cdd1du64;
    let mut next = |n: u64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng % n
    };
    let order_holds = |g: &Graph| {
        let seqs: Vec<i64> = (0..g.len() as NodeId)
            .filter_map(|n| match g.attr(n, seq) {
                Some(Exact::Int(i)) => Some(i64::try_from(i.clone()).unwrap()),
                _ => None,
            })
            .collect();
        seqs.windows(2).all(|w| w[0] < w[1])
    };
    for _ in 0..3000 {
        match next(6) {
            0..=2 => {
                let n = g
                    .add_node(NodeKind::Result, prov(Mode::Supplied, "n"))
                    .unwrap();
                // an id a released node once had
                reused += usize::from(highest.is_some_and(|h| n <= h));
                highest = highest.max(Some(n));
                g.set_attr(n, seq, int(made)).unwrap();
                made += 1;
            }
            3 if open.len() < 3 => open.push(g.open_region(budgets(10_000, 4)).unwrap()),
            4 if !open.is_empty() => {
                let r = open.pop().unwrap();
                g.keep_region(&r).unwrap();
            }
            5 if !open.is_empty() => {
                let r = open.pop().unwrap();
                g.discard_region(&r).unwrap();
            }
            _ => {}
        }
        assert!(
            order_holds(&g),
            "ids out of creation order after {made} nodes"
        );
    }
    assert!(made > 500);
    assert!(reused > 0, "the walk reused a released id");
}

#[test]
fn reverse_links_keep_their_order_through_nested_regions() {
    let (mut g, e, q) = document();
    let (of, alt) = (g.types.id("of"), g.types.id("alt"));
    let add = |g: &mut Graph| {
        g.add_node(NodeKind::Entity, prov(Mode::Observed, "test"))
            .unwrap()
    };
    let start = g.clone();
    for keep in [false, true] {
        let outer = g.open_region(budgets(4, 4)).unwrap();
        let source = add(&mut g);
        let inner = g.open_region(budgets(3, 4)).unwrap();
        let first = add(&mut g);
        let dest = add(&mut g);
        // The later node points first.
        g.add_edge(dest, of, e, 1.).unwrap();
        g.add_edge(first, of, e, 1.).unwrap();
        g.add_edge(dest, of, dest, 1.).unwrap();
        g.keep_region(&inner).unwrap();
        // Two uses of one role and one of another, by one node.
        g.add_edge(source, of, dest, 1.).unwrap();
        g.add_edge(source, of, dest, 2.).unwrap();
        g.add_edge(source, alt, dest, 3.).unwrap();
        g.add_edge(source, of, e, 1.).unwrap();
        let check = |g: &Graph| {
            assert_eq!(g.incoming(e, of), [q, dest, first, source]);
            assert_eq!(g.incoming(dest, of), [dest, source, source]);
            assert_eq!(g.incoming(dest, alt), [source]);
        };
        check(&g);
        if keep {
            g.keep_region(&outer).unwrap();
            check(&g);
            assert_eq!(g.remove_edges(source, of).unwrap(), 3);
            assert_eq!(g.incoming(dest, of), [dest]);
            assert_eq!(g.incoming(dest, alt), [source]);
            assert_eq!(g.incoming(e, of), [q, dest, first]);
        } else {
            g.discard_region(&outer).unwrap();
            assert_eq!(g.first_difference(&start, &|_| false), None);
            assert_eq!(g.incoming(e, of), [q]);
        }
    }
}

#[test]
fn entity_count_tracks_only_retained_entities_across_nested_scopes() {
    let mut g = Graph::new();
    g.set_state_budgets(budgets(4, 4));
    let add = |g: &mut Graph, kind| g.add_node(kind, prov(Mode::Observed, "count"));
    let check = |g: &Graph, expected| {
        assert_eq!(g.entity_count(), expected);
        assert_eq!(g.nodes_of(NodeKind::Entity).len(), expected);
    };
    g.add(1);
    add(&mut g, NodeKind::Entity).unwrap();
    g.add(2);
    add(&mut g, NodeKind::Quantity).unwrap();
    let full = Err(StateError::Budget("max_nodes"));
    let outer = g.open_region(budgets(3, 4)).unwrap();
    add(&mut g, NodeKind::Entity).unwrap();
    let inner = g.open_region(budgets(4, 4)).unwrap();
    for kind in [NodeKind::Entity, NodeKind::Entity, NodeKind::Result] {
        add(&mut g, kind).unwrap();
    }
    check(&g, 4);
    let rev = g.mutation_revision();
    assert_eq!(g.keep_region(&inner), full);
    assert_eq!(g.mutation_revision(), rev);
    check(&g, 4);
    g.discard_region(&inner).unwrap();
    check(&g, 2);
    let inner = g.open_region(budgets(4, 4)).unwrap();
    add(&mut g, NodeKind::Entity).unwrap();
    g.keep_region(&inner).unwrap();
    check(&g, 3);
    let mut discard = g.clone();
    discard.discard_region(&outer).unwrap();
    check(&discard, 1);
    g.keep_region(&outer).unwrap();
    check(&g, 3);
    assert_eq!(add(&mut g, NodeKind::Entity), full.map(|_| 0));
    let noise = g.open_region(budgets(4096, 1)).unwrap();
    for _ in 0..4096 {
        add(&mut g, NodeKind::Quantity).unwrap();
    }
    check(&g, 3);
    assert_eq!(g.token_nodes().len(), 2);
    g.discard_region(&noise).unwrap();
    check(&g, 3);
}

#[test]
fn append_reserves_only_surviving_rows_and_requires_the_whole_stack_in_order() {
    let (mut g, e, _) = document();
    let limits = StateBudgets {
        max_dense_values: 4,
        ..budgets(2, 1)
    };
    g.set_state_budgets(limits);
    g.add(7);
    let t = g.declare_dense("test", 2).unwrap();
    g.set_dense(e, t, &[1., 2.]).unwrap();
    let old = g.open_region(limits).unwrap();
    g.discard_region(&old).unwrap();
    let outer = g.open_region(limits).unwrap();
    let temp = g
        .add_node(NodeKind::Result, prov(Mode::Observed, "position"))
        .unwrap();
    g.set_dense(temp, t, &[1., 2.]).unwrap();
    let inner = g.open_region(limits).unwrap();
    let goal = g
        .add_node(NodeKind::Goal, prov(Mode::Observed, "goal"))
        .unwrap();
    g.set_dense(goal, t, &[3., 4.]).unwrap();
    let before = g.clone();
    assert_eq!(g.room_for_token_after_discard(&[&inner, &outer], 2), Ok(()));
    assert_eq!(
        g.room_for_token_after_discard(&[&inner, &outer], 3),
        Err(StateError::Budget("max_dense_values"))
    );
    for wrong in [[&outer, &inner], [&inner, &old], [&inner, &inner]] {
        assert!(matches!(
            g.room_for_token_after_discard(&wrong, 0),
            Err(StateError::Malformed(_))
        ));
    }
    assert!(matches!(
        g.room_for_token_after_discard(&[&inner], 0),
        Err(StateError::Malformed(_))
    ));
    assert_eq!(g.mutation_revision(), before.mutation_revision());
    assert_eq!(g.first_difference(&before, &|_| false), None);
    g.discard_region(&inner).unwrap();
    g.discard_region(&outer).unwrap();
    assert_eq!(g.room_for_token_after_discard(&[], 2), Ok(()));
    assert_eq!(g.room_for_dense(2), Ok(()));
}
