//! Contracts of dense node features: storage errors and limits, budgets, region lifetime and revisions.

use qlm_block::state::*;

fn prov(op: &str) -> Provenance {
    Provenance {
        mode: Mode::Supplied,
        by: None,
        op: op.into(),
    }
}

fn budgets(max_nodes: usize, max_dense_values: usize) -> StateBudgets {
    StateBudgets {
        max_nodes,
        max_edges: 4,
        max_dense_values,
    }
}

fn typed(b: StateBudgets) -> Graph {
    let mut g = Graph::new();
    g.set_state_budgets(b);
    g
}

#[test]
fn declarations() {
    let mut g = typed(budgets(4, 100));
    let t = g.declare_dense("h", 3).unwrap();
    assert_eq!(
        g.declare_dense("h", 3),
        Ok(t),
        "re-declared with the same width"
    );
    assert_eq!(g.dense_width(t), Some(3));
    assert!(matches!(
        g.declare_dense("h", 4),
        Err(StateError::Malformed(_))
    ));
    assert!(matches!(
        g.declare_dense("z", 0),
        Err(StateError::Malformed(_))
    ));
    assert_eq!(
        g.types.get("z"),
        None,
        "a refused declaration interns nothing"
    );
    // A name already used for other state is a separate dense declaration of that name.
    let a = g.types.id("attr");
    assert_eq!(g.declare_dense("attr", 2), Ok(a));
    let never = g.types.id("never");
    assert_eq!(g.dense_width(never), None);
}

#[test]
fn writes_are_checked_and_refusals_change_nothing() {
    let mut g = typed(budgets(4, 100));
    let t = g.declare_dense("h", 3).unwrap();
    let undeclared = g.types.id("plain");
    let n = g.add_node(NodeKind::Entity, prov("n")).unwrap();
    let declared = g.mutation_revision();
    assert!(matches!(
        g.set_dense(n, t, &[1.0, 2.0]),
        Err(StateError::Malformed(_))
    ));
    assert!(matches!(
        g.set_dense(n, t, &[1.0, 2.0, 3.0, 4.0]),
        Err(StateError::Malformed(_))
    ));
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(g.set_dense(n, t, &[1.0, bad, 3.0]), Err(StateError::Weight));
    }
    assert!(matches!(
        g.set_dense(n, undeclared, &[1.0]),
        Err(StateError::Malformed(_))
    ));
    assert_eq!(
        g.set_dense(99, t, &[1.0, 2.0, 3.0]),
        Err(StateError::NoNode(99))
    );
    assert_eq!(g.dense(n, t), None);
    assert_eq!(g.dense_values(), 0);
    assert_eq!(g.mutation_revision(), declared);
    g.set_dense(n, t, &[1.0, 2.0, 3.0]).unwrap();
    let inserted = g.mutation_revision();
    assert_ne!(inserted, declared);
    g.set_dense(n, t, &[4.0, 5.0, 6.0]).unwrap();
    assert_ne!(g.mutation_revision(), inserted);
    assert_eq!(g.dense(n, t), Some(&[4.0, 5.0, 6.0][..]));
    assert_eq!(
        g.set_dense(n, t, &[0.0, f64::NAN, 0.0]),
        Err(StateError::Weight)
    );
    assert_eq!(g.dense(n, t), Some(&[4.0, 5.0, 6.0][..]));
    assert_eq!(g.dense_values(), 3);
    assert_eq!(g.dense_nodes(t), vec![n]);
}

#[test]
fn writes_need_budgets_and_honour_them() {
    let mut g = Graph::new();
    g.add(1);
    let t = g.declare_dense("h", 2).unwrap();
    assert_eq!(g.set_dense(0, t, &[1.0, 2.0]), Err(StateError::NoBudgets));
    g.set_state_budgets(budgets(4, 5));
    g.set_dense(0, t, &[1.0, 2.0]).unwrap(); // a token node: any kind can carry dense features
    let a = g.add_node(NodeKind::Entity, prov("a")).unwrap();
    g.set_dense(a, t, &[3.0, 4.0]).unwrap(); // 4 of 5
    let b = g.add_node(NodeKind::Entity, prov("b")).unwrap();
    assert_eq!(
        g.set_dense(b, t, &[5.0, 6.0]),
        Err(StateError::Budget("max_dense_values"))
    );
    assert_eq!(g.dense(b, t), None);
    // An overwrite adds no values, so it fits a full budget.
    g.set_dense(a, t, &[7.0, 8.0]).unwrap();
    assert_eq!(g.dense_values(), 4);
    // A budget of 0 refuses every dense write.
    let mut z = typed(budgets(4, 0));
    let tz = z.declare_dense("h", 1).unwrap();
    let n = z.add_node(NodeKind::Entity, prov("n")).unwrap();
    assert_eq!(
        z.set_dense(n, tz, &[1.0]),
        Err(StateError::Budget("max_dense_values"))
    );
}

/// Discarding a region releases its rows; keeping it leaves them on their nodes.
#[test]
fn regions_release_or_keep_dense_rows() {
    let mut g = typed(budgets(16, 100));
    let t = g.declare_dense("h", 2).unwrap();
    let base = g.add_node(NodeKind::Goal, prov("q")).unwrap();
    g.set_dense(base, t, &[1.0, 0.0]).unwrap();

    let r = g.open_region(budgets(4, 4)).unwrap();
    let a = g.add_node(NodeKind::Result, prov("a")).unwrap();
    g.set_dense(a, t, &[3.0, 0.0]).unwrap();
    // The region's own budget: 4 values.
    let b = g.add_node(NodeKind::Result, prov("b")).unwrap();
    g.set_dense(b, t, &[2.0, 0.0]).unwrap();
    let c = g.add_node(NodeKind::Result, prov("c")).unwrap();
    assert_eq!(
        g.set_dense(c, t, &[1.0, 1.0]),
        Err(StateError::Budget("max_dense_values"))
    );
    // Isolation: a node outside the region cannot be written.
    assert!(g.set_dense(base, t, &[0.0, 0.0]).is_err());
    assert_eq!(g.dense_values(), 6);
    g.discard_region(&r).unwrap();
    assert_eq!(g.dense_values(), 2);
    assert_eq!(g.dense_nodes(t), vec![base]);
    assert_eq!(g.dense(base, t), Some(&[1.0, 0.0][..]));

    let r = g.open_region(budgets(4, 8)).unwrap();
    let x = g.add_node(NodeKind::Result, prov("x")).unwrap();
    let y = g.add_node(NodeKind::Result, prov("y")).unwrap();
    g.set_dense(y, t, &[7.0, 1.0]).unwrap();
    g.set_dense(x, t, &[5.0, 0.0]).unwrap();
    g.keep_region(&r).unwrap();
    assert_eq!(g.dense(x, t), Some(&[5.0, 0.0][..]));
    assert_eq!(g.dense(y, t), Some(&[7.0, 1.0][..]));
    assert_eq!(g.dense_values(), 6);
    assert_eq!(g.dense_nodes(t), [base, x, y]);

    // A kept region must fit the enclosing scope's dense budget, and a refusal changes nothing.
    let mut h = typed(budgets(16, 3));
    let th = h.declare_dense("h", 2).unwrap();
    let r = h.open_region(budgets(4, 4)).unwrap();
    let p = h.add_node(NodeKind::Result, prov("p")).unwrap();
    let q = h.add_node(NodeKind::Result, prov("q")).unwrap();
    h.set_dense(p, th, &[1.0, 1.0]).unwrap();
    h.set_dense(q, th, &[2.0, 2.0]).unwrap();
    let full = Err(StateError::Budget("max_dense_values"));
    assert_eq!(h.keep_region(&r), full);
    assert_eq!((h.open_regions(), h.dense_values()), (1, 4));
    assert_eq!(h.dense(q, th), Some(&[2.0, 2.0][..]));
    h.discard_region(&r).unwrap();
    assert_eq!(h.dense_values(), 0);
}

/// Nested regions: a kept inner region's rows count against the outer one, and the outer discard releases them.
#[test]
fn nested_regions_count_and_release_rows() {
    let mut g = typed(budgets(16, 100));
    let t = g.declare_dense("h", 1).unwrap();
    let outer = g.open_region(budgets(8, 3)).unwrap();
    let a = g.add_node(NodeKind::Result, prov("a")).unwrap();
    g.set_dense(a, t, &[1.0]).unwrap();
    let inner = g.open_region(budgets(8, 8)).unwrap();
    let b = g.add_node(NodeKind::Result, prov("b")).unwrap();
    let c = g.add_node(NodeKind::Result, prov("c")).unwrap();
    let d = g.add_node(NodeKind::Result, prov("d")).unwrap();
    for (n, v) in [(b, 2.0), (c, 3.0), (d, 4.0)] {
        g.set_dense(n, t, &[v]).unwrap();
    }
    // 1 in the outer region + 3 kept would exceed its 3.
    assert_eq!(
        g.keep_region(&inner),
        Err(StateError::Budget("max_dense_values"))
    );
    g.discard_region(&inner).unwrap();
    let inner = g.open_region(budgets(8, 8)).unwrap();
    for v in [3.0, 4.0] {
        let n = g.add_node(NodeKind::Result, prov("n")).unwrap();
        g.set_dense(n, t, &[v]).unwrap();
    }
    g.keep_region(&inner).unwrap();
    assert_eq!(g.dense(a, t), Some(&[1.0][..]));
    assert_eq!(g.dense_values(), 3);
    g.discard_region(&outer).unwrap();
    assert_eq!(g.dense_values(), 0);
    assert!(g.dense_nodes(t).is_empty());
}

/// Rows from before the outer region count against neither region: an inner one that just fits is kept.
#[test]
fn rows_before_the_outer_region_do_not_count_against_a_kept_inner_one() {
    let mut g = typed(budgets(16, 100));
    let t = g.declare_dense("h", 1).unwrap();
    let row = |g: &mut Graph, v| {
        let n = g.add_node(NodeKind::Result, prov("n")).unwrap();
        g.set_dense(n, t, &[v]).unwrap();
    };
    for v in [1.0, 2.0, 3.0] {
        row(&mut g, v);
    }
    let outer = g.open_region(budgets(8, 3)).unwrap();
    row(&mut g, 4.0);
    for made in [2, 3] {
        let inner = g.open_region(budgets(8, 8)).unwrap();
        for _ in 0..made {
            row(&mut g, 5.0);
        }
        let mut kept = g.clone();
        let fits = kept.keep_region(&inner);
        match made {
            2 => assert_eq!(fits, Ok(())),
            _ => assert_eq!(fits, Err(StateError::Budget("max_dense_values"))),
        }
        g.discard_region(&inner).unwrap();
    }
    g.discard_region(&outer).unwrap();
    assert_eq!(g.dense_values(), 3);
}

/// A type of log-values holds −∞ (the log of zero) and nothing else that is not finite; it is stored and read
/// back; and a type is one kind or the other.
#[test]
fn a_log_valued_type_holds_negative_infinity() {
    let mut g = typed(budgets(4, 16));
    let (plain, log) = (
        g.declare_dense("plain", 2).unwrap(),
        g.declare_dense_log("log", 2).unwrap(),
    );
    assert!(g.dense_is_log(log) && !g.dense_is_log(plain));
    let n = g.add_node(NodeKind::Result, prov("t")).unwrap();
    let row = [f64::NEG_INFINITY, -1.5];
    assert_eq!(g.set_dense(n, plain, &row), Err(StateError::Weight));
    assert!(g.dense(n, plain).is_none());
    g.set_dense(n, log, &row).unwrap();
    assert_eq!(g.dense(n, log).unwrap(), &row);
    for bad in [f64::INFINITY, f64::NAN] {
        assert_eq!(g.set_dense(n, log, &[bad, 0.0]), Err(StateError::Weight));
        assert_eq!(g.dense(n, log).unwrap(), &row);
    }

    // one kind or the other; the same kind again is the same type
    assert!(g.declare_dense("log", 2).is_err() && g.declare_dense_log("plain", 2).is_err());
    assert_eq!(g.declare_dense_log("log", 2), Ok(log));
}

#[test]
fn region_rows_and_closing_advance_the_graph_revision() {
    let mut g = typed(budgets(4, 100));
    let t = g.declare_dense("h", 1).unwrap();
    let region = g.open_region(budgets(2, 10)).unwrap();
    let n = g.add_node(NodeKind::Entity, prov("n")).unwrap();
    let before = g.mutation_revision();
    g.set_dense(n, t, &[2.0]).unwrap();
    let inserted = g.mutation_revision();
    assert_ne!(before, inserted);
    g.set_dense(n, t, &[3.0]).unwrap();
    let replaced = g.mutation_revision();
    assert_ne!(inserted, replaced);
    g.keep_region(&region).unwrap();
    assert_ne!(g.mutation_revision(), replaced);
    assert_eq!(g.dense(n, t), Some(&[3.0][..]));
}

#[test]
fn successful_writes_advance_the_revision_and_refusals_preserve_it() {
    let mut g = typed(budgets(4, 100));
    let start = g.mutation_revision();
    let t = g.types.id("test");
    assert_ne!(g.mutation_revision(), start);
    let n = g.add_node(NodeKind::Entity, prov("n")).unwrap();
    let mut last = g.mutation_revision();
    let mut changed = |g: &Graph| {
        let next = g.mutation_revision();
        assert_ne!(last, next);
        last = next;
    };
    g.set_attr(n, t, qlm_alu::Value::int(4)).unwrap();
    changed(&g);
    g.add_edge(n, t, n, 1.0).unwrap();
    changed(&g);
    g.remove_edges(n, t).unwrap();
    changed(&g);
    g.set_provenance(n, prov("new")).unwrap();
    changed(&g);
    let before = g.mutation_revision();
    assert!(g.add_edge(n, t, n, f64::NAN).is_err());
    assert_eq!(g.mutation_revision(), before);
}
