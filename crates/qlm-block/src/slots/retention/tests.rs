//! What the span policy may retire: never a version something depends on, and never past the allowance.
use super::*;
use crate::cycle::apply_writes;
use crate::slots::versions::{declare_relations, BindingWrite, Declared, Retain};
use qlm_alu::Value;
use qlm_wgraph::{Graph, Mode, NodeKind, Predict, Provenance, StateBudgets};

const MAX: usize = 2;

fn said() -> Provenance {
    Provenance {
        mode: Mode::Observed,
        by: None,
        op: super::super::TRANSITION.into(),
    }
}

/// A holder and four values, with the slot full: values 1 and 2 at revisions 1 and 2.
fn full() -> (Graph, [NodeId; 5]) {
    let mut g = Graph::new(&[], vec![], vec![0; 4], 3, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 64,
        max_edges: 128,
        max_dense_values: 0,
    });
    declare_relations(&mut g, &[Declared::SlotClasses(1)]);
    let mut entities = vec![];
    for word in 0..5 {
        entities.push(GraphWrite::Node {
            kind: NodeKind::Entity,
            provenance: said(),
        });
        entities.push(GraphWrite::Attr {
            at: Place::New(word as usize),
            name: crate::cycle::ENTITY_WORD.into(),
            value: Value::int(word),
        });
    }
    let first = g.len();
    apply_writes(&mut g, None, &entities).unwrap();
    let nodes = std::array::from_fn(|i| first + i);
    for revision in 1..=MAX {
        bind(&mut g, &nodes, revision, &Pins::default(), u64::MAX).unwrap();
    }
    (g, nodes)
}

/// Bind the value of that number at that revision, with `allowed` reads to choose what makes room.
fn bind(
    g: &mut Graph,
    nodes: &[NodeId; 5],
    revision: usize,
    pins: &Pins,
    mut allowed: u64,
) -> Result<u64, SlotWriteError> {
    let mut reads = 0;
    let writes = SlotView::of(g).plan_binding(
        Place::Node(nodes[0]),
        Some(nodes[0]),
        0,
        Place::Node(nodes[revision]),
        Retain::Span {
            max: MAX,
            pins,
            restate: &[],
            again: false,
            charge: &mut |n, _| {
                allowed = allowed.checked_sub(n).ok_or(EligibilityError::Budget)?;
                reads += n;
                Ok(())
            },
        },
        BindingWrite {
            revision: revision as u64,
            new: 0,
            observed_at: None,
            provenance: said(),
        },
    )?;
    apply_writes(g, None, &writes)?;
    Ok(reads)
}

fn versions(g: &Graph, holder: NodeId) -> Vec<(u64, bool, NodeId)> {
    let chain = SlotView::of(g).chain(holder, 0).unwrap();
    (chain.iter())
        .map(|v| (v.revision, v.target.is_some(), v.node))
        .collect()
}

fn depend(g: &mut Graph, version: NodeId) {
    let consumer = g.add_node(NodeKind::Event, said()).unwrap();
    let derived = g.types.id(DERIVED_FROM);
    g.add_edge(consumer, derived, version, 1.).unwrap();
}

#[test]
fn what_the_planned_observation_reads_is_not_retired() {
    let (g, nodes) = full();
    let [newer, older] = versions(&g, nodes[0])[..] else {
        panic!()
    };
    for (kept, gone) in [(older, newer), (newer, older)] {
        let mut g = g.clone();
        let mut pins = Pins::default();
        pins.0.insert(kept.2);
        bind(&mut g, &nodes, 3, &pins, u64::MAX).unwrap();
        let after = versions(&g, nodes[0]);
        let live = |v: (u64, bool, NodeId)| after.iter().any(|a| a.2 == v.2 && a.1);
        assert!(live(kept) && !live(gone));
    }
    let mut both = Pins::default();
    both.0.extend([newer.2, older.2]);
    let e = bind(&mut g.clone(), &nodes, 3, &both, u64::MAX).unwrap_err();
    assert!(matches!(e, SlotWriteError::AllVersionsRequired { .. }));
}

#[test]
fn a_dependency_on_a_retired_version_is_refused_once_it_can_be_read() {
    let (mut g, nodes) = full();
    bind(&mut g, &nodes, 3, &Pins::default(), u64::MAX).unwrap();
    let retired = versions(&g, nodes[0])[2];
    assert_eq!((retired.0, retired.1), (1, false));
    let before = g.clone();
    bind(&mut g.clone(), &nodes, 4, &Pins::default(), u64::MAX).unwrap();
    depend(&mut g, retired.2);
    // the links of the retired version are read first, one read each, up to the consumer's
    let links = (g.incoming_visits(retired.2, [g.types.get(DERIVED_FROM)])).len() as u64;
    let mut refusals = vec![];
    for allowed in 0..=links {
        let copy = g.clone();
        refusals.push(bind(&mut g, &nodes, 4, &Pins::default(), allowed).unwrap_err());
        assert_eq!(copy.first_difference(&g, &|_| false), None);
    }
    let found = refusals
        .iter()
        .position(|e| *e == SlotWriteError::Dependency);
    let found = found.expect("the dependency is found within the links of the version");
    assert!(found > 0);
    for (i, e) in refusals.iter().enumerate() {
        let short = SlotWriteError::Eligibility(EligibilityError::Budget);
        let expected = if i < found {
            short
        } else {
            SlotWriteError::Dependency
        };
        assert_eq!(*e, expected, "{i}");
    }
    assert_eq!(versions(&before, nodes[0]), versions(&g, nodes[0]));
}
