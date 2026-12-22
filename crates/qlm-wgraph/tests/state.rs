//! Contracts of typed working-graph state and the common addressing interface.

use qlm_alu::{BigInt, NodeId as AluNode, Value as Exact};
use qlm_wgraph::*;

fn prov(op: &str) -> Provenance {
    Provenance {
        mode: Mode::Observed,
        by: None,
        op: op.into(),
    }
}

fn program(c: &bench_data::Corpus) -> std::sync::Arc<Program> {
    let l1 = count_lift(&c.stories[..20], &[], &[], "w", "w", &c.cls, c.end, false);
    let op = Op::new("w", "w", ValueKind::Successor);
    let l2 = count_lift(
        &c.stories[..20],
        std::slice::from_ref(&op),
        std::slice::from_ref(&l1),
        "p1",
        "p1b",
        &c.cls,
        c.end,
        false,
    );
    Program::new(
        &[op, Op::new("p1", "p1b", ValueKind::Word)],
        vec![l1, l2],
        c.cls.clone(),
        c.end,
        false,
        Predict::Final,
    )
}

fn graph() -> Graph {
    let mut g = Graph::new(&[], vec![], vec![0; 10], 10, false, Predict::Final);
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
    let mut g = Graph::new(&[], vec![], vec![0; 10], 10, false, Predict::Final);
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
    let alu = g.node_ref(r).unwrap();
    assert_eq!(alu, AluNode::from_index(r));
    // A reference held as an exact value resolves back to the same node.
    let as_value = Exact::Ref(alu);
    let Exact::Ref(back) = as_value else {
        unreachable!()
    };
    assert_eq!(g.resolve(back), Some(r));
    assert_eq!(g.resolve(AluNode(1_000)), None);
    assert_eq!(g.node_ref(1_000), None);
    let m = ModelRef([7; 32]);
    g.set_model_ref(r, m).unwrap();
    assert_eq!(g.model_ref(r), Some(m));
}

/// Typed nodes interleaved with tokens change nothing about token prediction or lift addressing.
#[test]
fn typed_nodes_leave_token_prediction_unchanged() {
    let c = bench_data::corpus(3, 30, 6, 400);
    let prog = program(&c);
    let p_uni = c.p_uni.clone();
    let s = c.flat()[25].clone();
    let mut plain = Graph::from_program(prog.clone());
    let mut mixed = Graph::from_program(prog);
    mixed.set_state_budgets(StateBudgets {
        max_nodes: 1_000,
        max_edges: 4,
        max_dense_values: 0,
    });
    let v = mixed.types.id("value");
    for (i, &tok) in s.iter().enumerate() {
        let a = plain.dist(&p_uni);
        let b = mixed.dist(&p_uni);
        assert_eq!(a.rest, b.rest);
        assert_eq!(a.explicit, b.explicit);
        plain.add(tok);
        mixed.add(tok);
        if i % 3 == 0 {
            let q = mixed.add_node(NodeKind::Quantity, prov("q")).unwrap();
            mixed.set_attr(q, v, int(i as i64)).unwrap();
        }
    }
    let cur = mixed.current().unwrap();
    assert_eq!(mixed.kind(cur), Some(NodeKind::Token));
    assert_eq!(mixed.token(cur), s.last().copied());
}

#[test]
fn address_implementations() {
    let mut g = graph();
    g.add(1);
    let v = g.types.id("value");
    let a = g.add_node(NodeKind::Quantity, prov("a")).unwrap();
    let b = g.add_node(NodeKind::Quantity, prov("b")).unwrap();
    let c = g.add_node(NodeKind::Quantity, prov("c")).unwrap();
    g.set_attr(a, v, int(5)).unwrap();
    g.set_attr(b, v, int(5)).unwrap();
    g.set_attr(c, v, int(6)).unwrap();
    assert_eq!(
        Same { q: v, k: v }.address(&mut g, a).unwrap(),
        vec![(b, 1.0)]
    );
    assert_eq!(
        HasValue {
            k: v,
            value: int(5)
        }
        .address(&mut g, 0)
        .unwrap(),
        vec![(a, 1.0), (b, 1.0)]
    );
    let r = g.types.id("derived_from");
    g.add_edge(c, r, a, 0.25).unwrap();
    g.add_edge(c, r, b, 0.75).unwrap();
    assert_eq!(
        Follow { rel: r }.address(&mut g, c).unwrap(),
        vec![(b, 0.75), (a, 0.25)]
    );
    assert_eq!(Back { rel: r }.address(&mut g, a).unwrap(), vec![(c, 1.0)]);
}

#[test]
fn lift_address_is_graph_address() {
    let c = bench_data::corpus(5, 30, 8, 400);
    let prog = program(&c);
    let s = c.flat()[26].clone();
    let mut g = Graph::from_program(prog.clone());
    for &t in &s[..s.len() - 1] {
        g.add(t);
    }
    let (q, k) = (g.types.id(&prog.ops[0].q), g.types.id(&prog.ops[0].k));
    let want = g.address(q, k, &prog.lifts[0]);
    let cur = g.current().unwrap();
    let got = Lift {
        q,
        k,
        table: &prog.lifts[0],
    }
    .address(&mut g, cur)
    .unwrap();
    assert_eq!(want, got);
}

#[test]
fn normalisation() {
    let xs = vec![(3, 2.0), (1, 1.0), (2, -1.0)];
    assert_eq!(normalise(&xs, Norm::Raw).unwrap(), xs);
    assert_eq!(normalise(&xs, Norm::TopK(1)).unwrap(), vec![(3, 2.0)]);
    let s = normalise(&xs, Norm::Sum).unwrap();
    assert_eq!(s.len(), 2);
    assert!((s[0].1 - 2.0 / 3.0).abs() < 1e-15);
    let sm = normalise(&xs, Norm::Softmax { temperature: 1.0 }).unwrap();
    let z: f64 = sm.iter().map(|x| x.1).sum();
    assert!((z - 1.0).abs() < 1e-12);
    assert!(sm[0].1 > sm[1].1 && sm[1].1 > sm[2].1);
    assert!(normalise(&[], Norm::Softmax { temperature: 1.0 })
        .unwrap()
        .is_empty());
    assert!(normalise(&[(1, 0.0)], Norm::Sum).unwrap().is_empty());
    for t in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(normalise(&xs, Norm::Softmax { temperature: t }).is_err());
    }
}

/// The addressing window counts tokens: with a short window (`budgets.max_nodes`) and a typed
/// node after every token, carrying statistical features of the token types, prediction and addressing equal the
/// token-only graph's.
#[test]
fn typed_nodes_do_not_shorten_the_addressing_window() {
    let c = bench_data::corpus(3, 30, 6, 400);
    let prog = program(&c);
    let p_uni = c.p_uni.clone();
    let s = c.flat()[25].clone();
    for window in [1, 3, 8] {
        let mut plain = Graph::from_program(prog.clone());
        let mut mixed = Graph::from_program(prog.clone());
        plain.budgets.max_nodes = window;
        mixed.budgets.max_nodes = window;
        mixed.set_state_budgets(StateBudgets {
            max_nodes: 1_000,
            max_edges: 4,
            max_dense_values: 0,
        });
        let mut map = Vec::new(); // plain node id -> mixed node id
        for &tok in &s {
            let a = plain.dist(&p_uni);
            let b = mixed.dist(&p_uni);
            assert_eq!(a.rest, b.rest, "window {window}");
            assert_eq!(a.explicit, b.explicit, "window {window}");
            let (pa, ma) = (plain.run(), mixed.run());
            let pa: Vec<_> = pa.into_iter().map(|(n, w)| (map[n], w)).collect();
            assert_eq!(pa, ma, "window {window}");
            plain.add(tok);
            mixed.add(tok);
            map.push(mixed.current().unwrap());
            let q = mixed.add_node(NodeKind::Quantity, prov("q")).unwrap();
            // Typed statistical features (even on the token types) are invisible to token prediction.
            let (w, p1) = (mixed.types.id("w"), mixed.types.id("p1"));
            mixed.set_features(q, w, &[(tok, 1.0)]).unwrap();
            mixed
                .set_features(q, p1, &[(tok, 0.5), (tok + 1, 0.5)])
                .unwrap();
        }
    }
}

/// An overwrite refused for the edge budget keeps the old value; a refused multi-item write can be
/// checked first with `room_for`.
#[test]
fn a_refused_overwrite_keeps_the_old_value() {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, qlm_wgraph::Predict::Final);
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

#[test]
fn growing_attributes_preserves_order_replacement_and_index() {
    let mut g = graph();
    let a = g.add_node(NodeKind::Quantity, prov("a")).unwrap();
    let b = g.add_node(NodeKind::Quantity, prov("b")).unwrap();
    let keys: Vec<_> = (0..32).map(|i| g.types.id(&format!("test_{i}"))).collect();
    let rev = g.mutation_revision();
    for (i, &t) in keys.iter().enumerate() {
        g.set_attr(b, t, int(i as i64)).unwrap();
        g.set_attr(a, t, int(i as i64)).unwrap();
        // Replace the first attribute after each growth boundary.
        g.set_attr(a, keys[0], int(-1 - i as i64)).unwrap();
        assert_eq!(g.with_attr(keys[0], &int(0)), [b]);
        assert_eq!(g.with_attr(keys[0], &int(-1 - i as i64)), [a]);
        if i > 0 {
            assert!(g.with_attr(keys[0], &int(-(i as i64))).is_empty());
        }
        for (j, &k) in keys[..=i].iter().enumerate().skip(1) {
            assert_eq!(g.attr(a, k), Some(&int(j as i64)));
            assert!(g.matching_nodes(k, &int(j as i64)).eq([a, b]));
        }
    }
    assert_eq!(g.mutation_revision() - rev, 3 * keys.len() as u64);
}
