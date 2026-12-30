//! Differential checks for typed edit failure, including physical order.
use super::*;
use crate::state::{Mode, ModelRef, StateBudgets};

struct Proof;

fn event() -> Provenance {
    Provenance {
        mode: Mode::Observed,
        by: None,
        op: "observation".into(),
    }
}

fn sample() -> Graph {
    let mut g = Graph::new();
    g.set_state_budgets(StateBudgets {
        max_nodes: 256,
        max_edges: 256,
        max_dense_values: 0,
    });
    for _ in 0..6 {
        g.add_node(NodeKind::Event, event()).unwrap();
    }
    let a = g.types.id("a");
    let b = g.types.id("b");
    let c = g.types.id("c");
    for (src, r, to) in [
        (0, a, 1),
        (3, b, 1),
        (0, b, 1),
        (4, a, 1),
        (0, a, 1),
        (0, a, 0),
        (0, c, 4),
        (5, b, 1),
    ] {
        g.add_qualified_edge(src, r, to, -0., Some(c)).unwrap();
    }
    g.set_attr(0, a, Exact::int(1)).unwrap();
    g.set_attr(0, b, Exact::int(2)).unwrap();
    g.set_attr(1, b, Exact::int(2)).unwrap();
    g.remember_checked(
        Proof,
        &[(0, None)].into(),
        &[1].into(),
        crate::state::Watched {
            edges: &["a", "b"],
            reverse: "c",
            attributes: &["a", "b"],
        },
        &[].into(),
    );
    assert!(g.checked(Proof, 0));
    g
}

fn same(a: &Graph, b: &Graph) {
    assert_eq!(a.first_difference(b, &|_| false), None);
    assert_eq!(a.mutation_revision(), b.mutation_revision());
    assert_eq!(a.entity_count(), b.entity_count());
    assert_eq!(a.state.attrs, b.state.attrs);
    assert_eq!(a.types.len(), b.types.len());
    assert_eq!(a.checked(Proof, 0), b.checked(Proof, 0));
    let rels = ["a", "b", "c", "fresh"].map(|name| a.types.get(name));
    for n in 0..a.len() {
        assert_eq!(a.state.links.outgoing(n), b.state.links.outgoing(n));
        assert!(a
            .arrivals(n)
            .typed_visits(rels)
            .eq(b.arrivals(n).typed_visits(rels)));
    }
}

fn mutations(mut g: TypedWrite<'_>) -> Result<(), StateError> {
    let [a, b, c] = ["a", "b", "c"].map(|k| g.types.get(k).unwrap());
    let fresh = g.intern("fresh")?;
    assert_eq!(fresh, g.intern("fresh")?);
    g.add_qualified_edge(0, a, 1, 0.25, Some(c))?;
    assert!(!g.checked(Proof, 0));
    g.set_attr(0, a, Exact::int(2))?;
    g.set_attr(0, b, Exact::int(1))?;
    g.set_attr(0, a, Exact::int(3))?;
    let n = g.add_node(NodeKind::Entity, event())?;
    g.set_attr(n, fresh, Exact::int(3))?;
    assert_eq!(g.remove_edges(0, a)?, 4);
    g.add_edge(0, a, 1, 0.1)?;
    g.add_edge(n, b, n, 0.5)?;
    g.add_edge(n, b, 1, 1.)?;
    g.add_edge(0, c, n, 1.)?;
    g.remove_edges(0, c)?;
    g.remove_edges(n, b)?;
    Ok(())
}

#[test]
fn every_short_journal_refuses_atomically_and_exact_capacity_agrees_with_direct_writes() {
    let base = sample();
    let mut control = base.clone();
    mutations(TypedWrite::direct(&mut control)).unwrap();
    let mut work = WriteWork::default();
    let mut g = base.clone();
    g.try_typed(128, &mut work, mutations).unwrap();
    same(&g, &control);
    assert_eq!(work.restored, 0);
    let exact = work.undo_values;
    assert!(exact > 0);
    let mut g = base.clone();
    for limit in 0..exact {
        assert_eq!(
            g.try_typed(limit, &mut work, mutations),
            Err(StateError::Budget("typed undo values"))
        );
        assert!(work.undo_values <= limit);
        assert_eq!(work.restored, work.changes);
        assert!(g.types.get("fresh").is_none());
        same(&g, &base);
    }
    g.try_typed(exact, &mut work, mutations).unwrap();
    same(&g, &control);
}

#[test]
fn no_escape_after_a_late_error_and_unrelated_edits_keep_their_proof() {
    let mut g = sample();
    let base = g.clone();
    let mut work = WriteWork::default();
    for error in [
        StateError::NoNode(500),
        StateError::Weight,
        StateError::Malformed("operation outside typed transaction"),
    ] {
        let result = g.try_typed(128, &mut work, |mut w| {
            let a = w.types.get("a").unwrap();
            let c = w.types.get("c").unwrap();
            w.remove_edges(0, a)?;
            assert!(!w.checked(Proof, 0));
            match error {
                StateError::NoNode(n) => w.add_edge(0, c, n, 1.),
                StateError::Weight => w.add_edge(0, c, 1, f64::NAN),
                _ => w.direct_graph().map(drop),
            }
        });
        assert_eq!(result, Err(error));
        assert_eq!(work.restored, 3);
        same(&g, &base);
    }
    g.try_typed(1, &mut work, |mut w| {
        let c = w.types.get("c").unwrap();
        w.add_edge(4, c, 2, 1.)
    })
    .unwrap();
    assert!(g.checked(Proof, 0));
}

#[test]
fn interleaved_writes_restore_reverse_ordinals_and_every_witness() {
    let base = sample();
    let mut graph = base.clone();
    let mut work = WriteWork::default();
    let mut seed = 37u64;
    for _ in 0..128 {
        let result = graph.try_typed(4096, &mut work, |mut g| {
            let names = ["a", "b", "c"].map(|k| g.types.get(k).unwrap());
            for _ in 0..96 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let n = (seed >> 16) as usize % 6;
                let dst = (seed >> 25) as usize % 6;
                let t = names[(seed >> 37) as usize % 3];
                match seed >> 62 {
                    0 => {
                        g.remove_edges(n, t)?;
                    }
                    1 => g.set_attr(n, t, Exact::int(seed % 4))?,
                    _ => g.add_qualified_edge(n, t, dst, (seed % 3) as f64, Some(names[0]))?,
                }
            }
            Err::<(), _>(StateError::Malformed("test refusal"))
        });
        assert_eq!(result, Err(StateError::Malformed("test refusal")));
        assert_eq!(work.changes, work.restored);
        same(&graph, &base);
    }
}

#[test]
fn scratch_and_inverse_records_share_one_limit() {
    let base = sample();
    let mut g = base.clone();
    let mut work = WriteWork::default();
    let result = g.try_typed(6, &mut work, |mut w| {
        let a = w.types.get("a").unwrap();
        assert_eq!(w.scratch(), (0, 6));
        w.reserve_scratch(5)?;
        w.add_edge(0, a, 2, 1.)?;
        assert_eq!(w.scratch(), (6, 0));
        assert!(w.reserve_scratch(u64::MAX).is_err());
        assert_eq!(w.scratch(), (6, 0));
        w.reserve_scratch(1)?;
        w.set_attr(0, a, Exact::int(3))?;
        assert_eq!(w.scratch(), (6, 0));
        w.add_edge(1, a, 3, 1.)
    });
    assert_eq!(result, Err(StateError::Budget("typed undo values")));
    assert_eq!(
        (work.peak_values, work.undo_values, work.restored),
        (6, 5, 2)
    );
    same(&g, &base);
}

#[test]
fn callback_unwind_undoes_before_propagating() {
    let mut g = sample();
    let base = g.clone();
    let mut work = WriteWork::default();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        g.try_typed(128, &mut work, |w| -> Result<(), StateError> {
            mutations(w)?;
            panic!("failure after changes")
        })
    }));
    assert!(result.is_err());
    assert!(work.restored > 0);
    assert_eq!(work.restored, work.changes);
    same(&g, &base);
}

#[test]
fn a_revision_seen_inside_a_refused_edit_can_recur_with_different_contents() {
    let mut g = sample();
    let base = g.clone();
    let mut work = WriteWork::default();
    let a = g.types.get("a").unwrap();
    let mut observed = None;
    let result = g.try_typed(128, &mut work, |mut tx| {
        tx.set_attr(0, a, Exact::int(7))?;
        observed = Some((*tx).clone());
        Err::<(), _>(StateError::Budget("late refusal"))
    });
    assert_eq!(result, Err(StateError::Budget("late refusal")));
    same(&g, &base);
    let abandoned = observed.unwrap();
    assert_ne!(abandoned.mutation_revision(), base.mutation_revision());
    g.try_typed(128, &mut work, |mut tx| tx.set_attr(0, a, Exact::int(8)))
        .unwrap();
    assert_eq!(g.mutation_revision(), abandoned.mutation_revision());
    assert!(g.first_difference(&abandoned, &|_| false).is_some());
}

#[test]
fn repeated_names_and_empty_removals_need_no_undo_space() {
    let mut g = sample();
    let base = g.clone();
    let a = g.types.get("a").unwrap();
    let mut work = WriteWork::default();
    let result = g.try_typed(0, &mut work, |mut w| {
        assert_eq!(w.intern("a")?, a);
        assert_eq!(w.remove_edges(2, a)?, 0);
        assert_eq!(w.scratch(), (0, 0));
        w.intern("unseen")
    });
    assert_eq!(result, Err(StateError::Budget("typed undo values")));
    assert_eq!(work, WriteWork::default());
    same(&g, &base);
}

#[test]
fn unwinding_with_a_full_reservation_restores_interleaved_edges_and_names() {
    let mut g = sample();
    let base = g.clone();
    let a = g.types.get("a").unwrap();
    let mut work = WriteWork::default();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        g.try_typed(25, &mut work, |mut w| -> Result<(), StateError> {
            w.reserve_scratch(3)?;
            let t = w.intern("late")?;
            assert_eq!(w.intern("late")?, t);
            assert_eq!(w.remove_edges(0, a)?, 3);
            assert_eq!(w.scratch(), (25, 0));
            panic!("after a multi-edge removal")
        })
    }));
    assert!(result.is_err());
    assert_eq!(
        work,
        WriteWork {
            changes: 4,
            restored: 4,
            undo_values: 22,
            peak_values: 25
        }
    );
    same(&g, &base);
}

/// The exact attribute index against a scan of the nodes, through edits, refusals and regions: a value nobody holds
/// leaves nothing behind, and owners come in node order.
#[test]
fn the_attribute_index_is_a_scan_of_the_nodes_after_every_edit() {
    let mut g = sample();
    let types = ["a", "b", "c"].map(|k| g.types.get(k).unwrap());
    let scan = |g: &Graph| {
        for t in types {
            for v in (0..4).map(Exact::int) {
                let held: Vec<_> = (0..g.len()).filter(|&n| g.attr(n, t) == Some(&v)).collect();
                assert_eq!(g.with_attr(t, &v), held);
            }
        }
        let mut fresh = knotrail::attributes::Attributes::new();
        (0..g.len()).for_each(|_| _ = fresh.add());
        for n in 0..g.len() {
            for (t, v) in g.state.attrs.of(n) {
                fresh.set(n, *t, v.clone()).unwrap();
            }
        }
        assert_eq!(g.state.attrs, fresh);
    };
    scan(&g);
    let (mut x, mut work) = (7u64, WriteWork::default());
    let mut next = |below: usize| {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 40) as usize % below
    };
    for step in 0..400 {
        let edits: Vec<_> = (0..1 + next(4))
            .map(|_| (next(6), types[next(3)], Exact::int(next(4) as i64)))
            .collect();
        let before = g.clone();
        // half of the transactions have no room for their last edit
        let short = step % 2 == 0;
        let room = 4 * edits.len() as u64 - u64::from(short);
        let done: Result<(), StateError> = g.try_typed(room, &mut work, |mut w| {
            for (n, t, v) in &edits {
                w.set_attr(*n, *t, v.clone())?;
            }
            Ok(())
        });
        assert_eq!(done.is_err(), short);
        if short {
            same(&g, &before);
        }
        scan(&g);
    }
    let region = g.open_region(g.state_budgets().unwrap()).unwrap();
    let nodes = [0, 1, 2].map(|_| g.add_node(NodeKind::Event, event()).unwrap());
    for (i, n) in nodes.into_iter().enumerate() {
        g.set_attr(n, types[0], Exact::int(i as i64)).unwrap();
    }
    scan(&g);
    let kept = g.len();
    g.keep_region(&region).unwrap();
    assert_eq!(g.len(), kept);
    scan(&g);
}

/// Every id is given once. The name after the last is refused, in a direct write and in a transaction, and a rollback
/// gives its ids back without giving an old proof a new meaning.
#[test]
fn the_name_after_the_last_id_is_refused() {
    let mut g = sample();
    let known = g.types.len();
    let last = usize::from(TypeId::MAX);
    for i in known..last {
        assert_eq!(usize::from(g.types.id(&format!("t{i}"))), i);
    }
    let (base, mut work) = (g.clone(), WriteWork::default());
    let full = Err(StateError::Budget("type names"));
    // the first of the two fits, and is taken back with the second
    let grouped = |mut w: TypedWrite<'_>| {
        assert_eq!(w.intern("last")?, TypeId::MAX);
        w.intern("a")?;
        w.intern("one more")
    };
    assert_eq!(g.try_typed(8, &mut work, grouped), full);
    assert_eq!((work.changes, work.restored), (1, 1));
    same(&g, &base);
    assert_eq!(g.types.get("last"), None);
    g.types.id("last");
    let stamp = g.types.stamp();
    assert_eq!(TypedWrite::direct(&mut g).intern("one more"), full);
    let row = g.declare_dense("one more", 1);
    assert_eq!(row, Err(StateError::Budget("type names")));
    assert_eq!(g.types.try_id("a"), g.types.get("a"));
    assert_eq!(g.types.len(), last + 1);
    assert_eq!(g.types.name(0), base.types.name(0));
    g.types.truncate(last);
    assert_eq!(g.types.id("another"), TypeId::MAX);
    assert!(!g.types.is_known(&stamp) && g.types.is_known(&base.types.stamp()));
}

/// Nodes by kind and by the object they stand for, against a scan of the nodes, through writes that stay, refused
/// ones and nested regions that keep some of their nodes under new ids.
#[test]
fn the_node_index_is_a_scan_of_the_nodes_after_every_edit() {
    const KINDS: [NodeKind; 4] = [
        NodeKind::Token,
        NodeKind::Entity,
        NodeKind::Form,
        NodeKind::Result,
    ];
    let object = |i: usize| ModelRef([i as u8; 32]);
    let scan = |g: &Graph| {
        for kind in KINDS {
            let held: Vec<_> = (0..g.len()).filter(|&n| g.kind(n) == Some(kind)).collect();
            assert_eq!(g.nodes_of(kind), held);
        }
        assert_eq!(g.entity_count(), g.nodes_of(NodeKind::Entity).len());
        for m in (0..5).map(object) {
            let held: Vec<_> = (0..g.len())
                .filter(|&n| g.model_ref(n) == Some(m))
                .collect();
            assert_eq!(g.nodes_named(&m).collect::<Vec<_>>(), held);
        }
    };
    let prov = || Provenance {
        mode: Mode::Observed,
        by: None,
        op: String::new(),
    };
    let mut g = sample();
    let wide = StateBudgets {
        max_nodes: 4096,
        max_edges: 64,
        max_dense_values: 0,
    };
    g.set_state_budgets(wide);
    let mut x = 11u64;
    let mut next = |below: usize| {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 40) as usize % below
    };
    let mut open = vec![];
    let (mut kept, mut refused, mut closed) = (0, 0, 0);
    for step in 0..600 {
        let adds: Vec<_> = (0..1 + next(3))
            .map(|_| (KINDS[1 + next(3)], next(5)))
            .collect();
        let refuse = next(3) == 0;
        let done = g.try_typed(4096, &mut WriteWork::default(), |mut w| {
            for &(kind, _) in &adds {
                w.add_node(kind, prov())?;
            }
            match refuse {
                true => Err(StateError::Weight),
                false => Ok(()),
            }
        });
        assert_eq!(done.is_err(), refuse);
        match refuse {
            true => refused += 1,
            false => {
                kept += 1;
                // named after the fact, and sometimes named again
                for (i, &(_, m)) in adds.iter().enumerate() {
                    let n = g.len() - 1 - i;
                    g.set_model_ref(n, object(m)).unwrap();
                    if next(4) == 0 {
                        g.set_model_ref(n, object(next(5))).unwrap();
                    }
                }
            }
        }
        scan(&g);
        match step % 7 {
            2 => open.push(g.open_region(wide).unwrap()),
            5 if open.len() > next(3) => {
                let region = open.pop().unwrap();
                match next(2) {
                    0 => g.keep_region(&region).unwrap(),
                    _ => g.discard_region(&region).unwrap(),
                }
                closed += 1;
                scan(&g);
            }
            _ => {}
        }
        if open.is_empty() && next(5) == 0 {
            g.add(1);
            scan(&g);
        }
    }
    assert!(
        kept > 100 && refused > 100 && closed > 20,
        "{kept} {refused} {closed}"
    );
}
