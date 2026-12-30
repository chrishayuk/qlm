//! Versioned relations (C2) under supplied identity. No lexical rule chooses a referent.
//! - every binding is a version node: `state_of` its holder, `value_of` its value, `version_of` its predecessor, an
//!   exact `revision`; the holder's slot edge points at the current version;
//! - recency is the revision, the slot edge's weight is confidence: one never stands in for the other (LI-8);
//! - as-of reads follow the chain, never eligibility; a retired version holds no value and is never claimed.
use qlm_block::slots::{
    self, commit_binding, is_current, is_version, Binding, SlotView, SlotWriteError,
};
use qlm_block::state::{Graph, Mode, NodeKind, Provenance, StateBudgets};
use qlm_block::SlotConfig;

/// One Entity per word, created at its first mention: the identity policy these tests declare (C3, S2a).
const IDENTITY: qlm_block::compose::IdentityPolicy = qlm_block::compose::IdentityPolicy {
    lexical: 1.0,
    introduced: 1.0,
    introduced_beside: 0.0,
    max_candidates: 1,
    max_assignments: 1,
};
fn fixture(max_edges: usize) -> Graph {
    let mut g = Graph::new();
    g.set_state_budgets(StateBudgets {
        max_nodes: 5 + 16,
        max_edges,
        max_dense_values: 0,
    });
    // the classes these tests bind (0 and 1); class 2 stays undeclared
    qlm_block::slots::declare_relations(&mut g, &[qlm_block::slots::Declared::SlotClasses(2)]);
    let label = g.types.id(qlm_block::cycle::ENTITY_WORD);
    for w in [1, 1, 2, 2, 3] {
        let n = g
            .add_node(
                NodeKind::Entity,
                Provenance {
                    mode: Mode::Supplied,
                    by: None,
                    op: "fixture".into(),
                },
            )
            .unwrap();
        g.set_attr(n, label, qlm_alu::Value::int(w)).unwrap();
    }
    g
}
fn cfg() -> SlotConfig {
    SlotConfig {
        slot_of: vec![0; 8],
        value: vec![true; 8],
        addressable: vec![true; 8],
        recency: 0.5,
        rho: 0.,
        carry: false,
        consume: false,
    }
}
fn fact(source: usize, target: usize, revision: u64) -> Binding {
    Binding {
        source,
        class: 0,
        target,
        revision,
    }
}
#[test]
fn identities_versions_and_current_inverse_are_independent_of_labels() {
    let mut g = fixture(4);
    for b in [fact(0, 2, 1), fact(1, 3, 1), fact(0, 3, 3), fact(0, 2, 5)] {
        commit_binding(&mut g, b, 3).unwrap();
    }
    // each holder's slot points at its current version, which holds the value
    let (rel, value_of) = (
        g.types.get("slot/0").unwrap(),
        g.types.get("value_of").unwrap(),
    );
    let current = |g: &Graph, holder: usize| g.edges(g.edges(holder, rel)[0].dst, value_of)[0].dst;
    assert_eq!((current(&g, 0), current(&g, 1)), (2, 3));
    let label = g.types.id(qlm_block::cycle::ENTITY_WORD);
    g.set_attr(0, label, qlm_alu::Value::int(6)).unwrap();
    let view = SlotView::of(&g);
    assert_eq!(view.binding_at(0, 0, 0).unwrap(), None);
    for (at, expected) in [
        (1, fact(0, 2, 1)),
        (2, fact(0, 2, 1)),
        (4, fact(0, 3, 3)),
        (5, fact(0, 2, 5)),
    ] {
        assert_eq!(view.binding_at(0, 0, at).unwrap(), Some(expected));
    }
    assert_eq!(view.binding_at(1, 0, 5).unwrap(), Some(fact(1, 3, 1)));
    assert_eq!(
        view.paths_from(0, &cfg(), &[], 1).unwrap()[0].destination(),
        2
    );
    assert_eq!(
        view.paths_from(1, &cfg(), &[], 1).unwrap()[0].destination(),
        3
    );
    // a word-keyed transition onto a supplied entity is a new version of its slot, never an overwrite
    let writes = view.transition(6, &[3], &cfg(), 6, (3, &IDENTITY)).unwrap();
    assert!(writes
        .iter()
        .any(|w| matches!(w, qlm_block::cycle::GraphWrite::Node { .. })));
}
#[test]
fn refused_update_keeps_current_and_prior_occurrences() {
    let mut g = fixture(qlm_block::slots::VERSION_EDGES);
    commit_binding(&mut g, fact(0, 2, 1), 2).unwrap();
    // a revision is exact and must follow the newest: 0 and a restatement of 1 are refused (no float limit)
    for rev in [0, 1] {
        assert!(commit_binding(&mut g, fact(0, 4, rev), 2).is_err())
    }
    // an explicit binding keeps its hard bound: only the span policy retires, and only an unpinned occurrence
    assert!(commit_binding(&mut g, fact(0, 4, 2), 1).is_err());
    assert!(commit_binding(&mut g, fact(0, 4, 2), 0).is_err());
    assert!(commit_binding(&mut g, fact(0, 99, 2), 2).is_err());
    commit_binding(&mut g, fact(0, 4, 2), 2).unwrap();
    // the hard bound holds: a third live version under a bound of two is refused, nothing retired
    assert!(commit_binding(&mut g, fact(0, 2, 3), 2).is_err());
    let view = SlotView::of(&g);
    assert_eq!(view.binding_at(0, 0, 1).unwrap(), Some(fact(0, 2, 1)));
    assert_eq!(view.binding_at(0, 0, 3).unwrap(), Some(fact(0, 4, 2)));
    let rel = g.types.id("slot/0");
    g.add_edge(1, rel, 2, 1.).unwrap();
    assert!(SlotView::of(&g).binding_at(1, 0, 1).is_err());
    assert!(commit_binding(&mut g, fact(1, 4, 2), 3).is_err());
    // a version stripped of its value is an incomplete history, refused, not read as absent
    let head = g.edges(0, g.types.get("slot/0").unwrap())[0].dst;
    let value_of = g.types.get("value_of").unwrap();
    g.remove_edges(head, value_of).unwrap();
    assert!(SlotView::of(&g).binding_at(0, 0, 3).is_err());
}

#[test]
fn aliases_and_self_edges_cannot_split_current_and_historical_reads() {
    for alias in ["slot/00", "slot/+0"] {
        let mut g = fixture(4);
        assert!(commit_binding(&mut g, fact(0, 0, 1), 2).is_err());
        let r = g.types.id(alias);
        g.add_edge(0, r, 2, 1.).unwrap();
        assert!(SlotView::of(&g).binding_at(0, 0, 2).is_err());
        assert!(commit_binding(&mut g, fact(0, 1, 2), 2).is_err());
        g.remove_edges(0, r).unwrap();
        // Equal words on distinct nodes remain legal.
        commit_binding(&mut g, fact(0, 1, 2), 2).unwrap();
        g.add_edge(0, r, 2, 3.).unwrap();
        assert!(SlotView::of(&g).binding_at(0, 0, 3).is_err());
        assert!(commit_binding(&mut g, fact(0, 3, 3), 2).is_err());
    }
}

#[test]
fn interventions_are_versions_and_keep_bound_history() {
    use qlm_block::compose::slot_edit::{clear_slot, move_slot, set_slot};
    let mut g = fixture(qlm_block::slots::VERSION_EDGES);
    let label = g.types.id(qlm_block::cycle::ENTITY_WORD);
    for n in 0..5 {
        g.set_attr(n, label, qlm_alu::Value::int(n as i64)).unwrap();
    }
    let cfg = cfg();
    commit_binding(&mut g, fact(0, 2, 1), 2).unwrap();
    commit_binding(&mut g, fact(0, 3, 2), 2).unwrap();
    // set: a new version restated at the slot's newest revision; the earlier versions stay readable
    set_slot(&mut g, &cfg, (3, &IDENTITY), 0, 0, 4).unwrap();
    let view = SlotView::of(&g);
    assert_eq!(view.binding_at(0, 0, 1).unwrap(), Some(fact(0, 2, 1)));
    assert_eq!(view.slots(0).unwrap().unwrap()[&0].value, 4);
    // move: one write list, the key's slot emptied by the intervention, the other key's new version holds it
    move_slot(&mut g, &cfg, (3, &IDENTITY), 0, 0, 1).unwrap();
    let view = SlotView::of(&g);
    assert!(view.slots(0).unwrap().is_none_or(|s| !s.contains_key(&0)));
    assert_eq!(view.slots(1).unwrap().unwrap()[&0].value, 4);
    assert_eq!(view.binding_at(0, 0, 1).unwrap(), Some(fact(0, 2, 1)));
    // clear: the current version superseded by one that holds nothing; nothing left to clear
    clear_slot(&mut g, &cfg, 1, 0).unwrap();
    assert!(clear_slot(&mut g, &cfg, 1, 0).is_err());
    assert!(SlotView::of(&g)
        .slots(1)
        .unwrap()
        .is_none_or(|s| s.is_empty()));
    // each cause a node is not current for, told apart: the cleared version is superseded and keeps its value
    {
        use qlm_block::slots::{not_current, NotCurrentCause as Cause};
        let class0 = g.types.get("slot/0").unwrap();
        let version_of = g.types.get("version_of").unwrap();
        let value_of = g.types.get("value_of").unwrap();
        let emptied = g.edges(1, class0)[0].dst;
        let cleared = g.edges(emptied, version_of)[0].dst;
        assert_eq!(not_current(&g, emptied), Some(Cause::Retired));
        assert!(g.edges(emptied, value_of).is_empty());
        assert_eq!(not_current(&g, cleared), Some(Cause::Superseded));
        assert_eq!(g.edges(cleared, value_of)[0].dst, 4);
        assert_eq!(not_current(&g, g.len()), Some(Cause::Absent));
        assert_eq!(not_current(&g, 4), None);
        let rejected = g.types.id(qlm_block::cycle::REJECTED);
        let evidence = g
            .add_node(NodeKind::Goal, g.provenance(4).unwrap().clone())
            .unwrap();
        g.set_attr(evidence, rejected, qlm_alu::Value::Bool(true))
            .unwrap();
        assert_eq!(not_current(&g, evidence), Some(Cause::Rejected));
    }
    // an entity as its own value and a move onto itself are refused, writing nothing
    let before = g.len();
    assert!(set_slot(&mut g, &cfg, (3, &IDENTITY), 2, 0, 2).is_err());
    assert!(move_slot(&mut g, &cfg, (3, &IDENTITY), 2, 0, 2).is_err());
    assert_eq!(g.len(), before);
}

/// LI-8: the slot edge's weight is the relation's confidence and the version's revision is its clock; changing
/// either leaves the other's reading unchanged.
#[test]
fn recency_is_the_revision_and_confidence_the_edge_weight() {
    let mut g = fixture(qlm_block::slots::VERSION_EDGES);
    commit_binding(&mut g, fact(0, 2, 1), 2).unwrap();
    let mut c = Binding {
        class: 1,
        ..fact(0, 3, 3)
    };
    commit_binding(&mut g, c, 2).unwrap();
    let walk = |g: &Graph| -> Vec<(usize, f64)> {
        let mut p: Vec<_> = (SlotView::of(g)
            .paths_from(0, &cfg(), &[], 4)
            .unwrap()
            .iter())
        .map(|p| (p.destination(), p.weight))
        .collect();
        p.sort_by_key(|x| x.0);
        p
    };
    // class 0 is two ticks older than class 1
    assert_eq!(walk(&g), [(2, 0.25), (3, 1.)]);
    // lowering the class-0 edge's confidence leaves its recency as it was
    let slot0 = g.types.get("slot/0").unwrap();
    let head = g.edges(0, slot0)[0].dst;
    g.remove_edges(0, slot0).unwrap();
    g.add_edge(0, slot0, head, 0.1).unwrap();
    assert_eq!(walk(&g), [(2, 0.25), (3, 1.)]);
    // a newer revision of class 1 is a new version: class 0 ages, no weight changes
    c.revision = 4;
    commit_binding(&mut g, c, 2).unwrap();
    assert_eq!(walk(&g), [(2, 0.125), (3, 1.)]);
    assert_eq!(g.edges(0, slot0)[0].weight, 0.1);
}

/// C6: a node is current until something supersedes it or it retires; a slot's superseded versions stay on the graph
/// and are read as of their revision, never as current. The same definition holds for any kind.
#[test]
fn only_the_head_version_is_current() {
    let mut g = fixture(qlm_block::slots::VERSION_EDGES);
    commit_binding(&mut g, fact(0, 2, 1), 2).unwrap();
    let slot0 = g.types.get("slot/0").unwrap();
    let first = g.edges(0, slot0)[0].dst;
    assert!(is_version(&g, first) && is_current(&g, first));
    commit_binding(&mut g, fact(0, 3, 2), 2).unwrap();
    let second = g.edges(0, slot0)[0].dst;
    assert_ne!(first, second);
    assert!(is_version(&g, first) && !is_current(&g, first));
    assert!(is_current(&g, second));
    // a node never superseded is current, whatever its kind; supersede makes it not current and keeps its edges
    assert!(!is_version(&g, 2) && is_current(&g, 2));
    let label = g.types.id(qlm_block::cycle::ENTITY_WORD);
    let held = g.outgoing(2).as_slice().len();
    qlm_block::cycle::apply_writes(
        &mut g,
        None,
        &[qlm_block::slots::supersede(
            qlm_block::cycle::Place::Node(2),
            qlm_block::cycle::Place::Node(3),
        )],
    )
    .unwrap();
    assert!(!is_current(&g, 2) && is_current(&g, 3));
    // decidable from the graph alone, for any id: a node not on the graph is not current
    assert!(!is_current(&g, g.len()) && !is_current(&g, usize::MAX));
    assert_eq!(g.outgoing(2).as_slice().len(), held);
    assert!(
        g.attr(2, label).is_some(),
        "the superseded node keeps what it held"
    );
    let view = SlotView::of(&g);
    assert_eq!(view.binding_at(0, 0, 1).unwrap(), Some(fact(0, 2, 1)));
    assert_eq!(view.binding_at(0, 0, 2).unwrap(), Some(fact(0, 3, 2)));
}

/// A binding the graph has no room for is refused with the write routine's typed refusal (a budget), not a message:
/// resource exhaustion stays distinguishable from a malformed history, and nothing is written.
#[test]
fn a_binding_over_the_graph_budget_is_a_typed_write_refusal() {
    use qlm_block::cycle::WriteRefusal;
    use qlm_block::slots::SlotWriteError;
    // no edge budget at all (max_edges counts per node)
    let mut g = fixture(0);
    let before = g.len();
    let e = commit_binding(&mut g, fact(0, 2, 1), 3).unwrap_err();
    assert!(
        matches!(e, SlotWriteError::Write(WriteRefusal::Budget(_))),
        "{e:?}"
    );
    assert_eq!(g.len(), before);
    assert!(
        (0..g.len()).all(|n| g.outgoing(n).as_slice().is_empty()),
        "nothing written"
    );
}

/// A relation is model data (C2): a class the stage did not declare is refused when the write is planned, with
/// nothing written, never interned by the write.
#[test]
fn an_undeclared_class_is_refused_at_plan_time() {
    let mut g = fixture(qlm_block::slots::VERSION_EDGES);
    let (nodes, types) = (g.len(), g.types.len());
    let b = Binding {
        class: 2,
        ..fact(0, 2, 1)
    };
    assert_eq!(
        commit_binding(&mut g, b, 2),
        Err(SlotWriteError::Undeclared { class: 2 })
    );
    assert_eq!((g.len(), g.types.len()), (nodes, types));
    assert!(g.types.get("slot/2").is_none());
}

/// A relation is a declared relation's type, not any interned type: a version whose relation attribute is the
/// valid id of an undeclared name (an edge type, a non-canonical slot name) has no relation.
#[test]
fn a_relation_id_of_an_undeclared_name_is_refused() {
    let mut g = fixture(qlm_block::slots::VERSION_EDGES);
    commit_binding(&mut g, fact(0, 2, 1), 2).unwrap();
    let slot0 = g.types.get("slot/0").unwrap();
    let v = g.edges(0, slot0)[0].dst;
    let key = slots::version_relation(&g, v).unwrap();
    assert_eq!(g.types.name(key.0), "slot/0");
    let relation = g.types.get(slots::versions::names::RELATION).unwrap();
    for name in ["state_of", "slot/00", "slot/x"] {
        let other = g.types.id(name);
        g.set_attr(v, relation, qlm_alu::Value::Int(other.into()))
            .unwrap();
        assert_eq!(
            slots::version_relation(&g, v),
            Err(slots::VersionError::NoRelation),
            "{name}"
        );
        assert!(!is_version(&g, v), "{name}");
    }
}

/// The slot edge is an address and currency is derived: after every write (new, superseding, of a second class,
/// of a second holder) the head each holder's slot edge points at is the one current version of that relation.
#[test]
fn the_slot_head_is_always_the_derived_current_version() {
    let mut g = fixture(qlm_block::slots::VERSION_EDGES);
    let writes = [
        fact(0, 2, 1),
        fact(0, 3, 2),
        Binding {
            class: 1,
            ..fact(0, 4, 3)
        },
        fact(1, 2, 4),
        fact(0, 4, 5),
    ];
    for b in writes {
        commit_binding(&mut g, b, 3).unwrap();
        for holder in 0..2 {
            for class in 0..2u32 {
                let name = format!("slot/{class}");
                let key = slots::RelationKey(g.types.get(&name).unwrap());
                let members: Vec<_> = (g
                    .incoming(holder, g.types.get("state_of").unwrap())
                    .into_iter())
                .filter(|&v| slots::version_relation(&g, v) == Ok(key))
                .collect();
                let head = (g.edges(holder, g.types.get(&name).unwrap()).first()).map(|e| e.dst);
                assert_eq!(
                    slots::current_of(&g, &members).unwrap(),
                    head,
                    "{holder}/{class}"
                );
                for &v in &members {
                    assert_eq!(slots::version_relation(&g, v), Ok(key));
                }
            }
        }
    }
}

#[test]
fn a_cyclic_dependency_is_preserved_as_the_cause_of_a_failed_current_read() {
    use qlm_block::cycle::selection::{names::DERIVED_FROM, EligibilityError};
    let mut g = fixture(slots::VERSION_EDGES + 1);
    commit_binding(&mut g, fact(4, 2, 1), 3).unwrap();
    let v = SlotView::of(&g).version_at(4, 0, 1).unwrap().unwrap();
    let rel = g.types.id(DERIVED_FROM);
    g.add_edge(v, rel, v, 1.).unwrap();
    let before = g.mutation_revision();
    let view = SlotView::of(&g);
    assert!(
        matches!(view.slots(3), Err(SlotWriteError::Eligibility(EligibilityError::Cycle{node})) if node==v)
    );
    assert_eq!(view.version_at(4, 0, 1).unwrap(), Some(v));
    assert_eq!(g.mutation_revision(), before);
}
/// LARQL CONVERGE-020: Yellow names Emma, whose identifier is K. Renaming Yellow to John gives R. Moving K to
/// John gives K again. The answer is the first one and the computation is not: only the path tells them apart.
#[test]
fn an_answer_restored_through_another_person_is_another_computation() {
    const NAMES: [&str; 5] = ["Yellow", "Emma", "John", "K", "R"];
    let [yellow, emma, john, k, r] = [0, 1, 2, 3, 4];
    let edits = [
        fact(yellow, emma, 1),
        fact(emma, k, 1),
        fact(john, r, 1),
        fact(yellow, john, 11),
        fact(john, k, 12),
        fact(emma, r, 12),
    ];
    // two reads, the second at the address the first one returned: the nodes read and the revisions used
    let answer = |g: &Graph, at: u64| {
        let view = SlotView::of(g);
        let person = view.binding_at(yellow, 0, at).unwrap().unwrap();
        let code = view.binding_at(person.target, 0, at).unwrap().unwrap();
        (
            [person, code].map(|b| NAMES[b.target]),
            [person, code].map(|b| b.revision),
        )
    };
    let original = (["Emma", "K"], [1, 1]);
    let renamed = (["John", "R"], [11, 1]);
    let compensated = (["John", "K"], [11, 12]);

    let mut g = fixture(64);
    for (done, &edit) in edits.iter().enumerate() {
        commit_binding(&mut g, edit, 4).unwrap();
        // every earlier answer stays readable, with its own person, after each later edit
        if done >= 2 {
            assert_eq!(answer(&g, 10), original);
        }
        if done >= 3 {
            assert_eq!(answer(&g, 11), renamed);
        }
    }
    assert_eq!(answer(&g, 12), compensated);
    assert_eq!(original.0[1], compensated.0[1]);
    assert_ne!(original.0[0], compensated.0[0]);

    // the same edits from an empty graph give the same state, bit for bit
    let mut cold = fixture(64);
    for edit in edits {
        commit_binding(&mut cold, edit, 4).unwrap();
    }
    assert_eq!(g.first_difference(&cold, &|_| false), None);

    // later edits tell the two apart: Emma's identifier no longer reaches Yellow and John's does
    commit_binding(&mut g, fact(emma, k, 13), 4).unwrap();
    assert_eq!(answer(&g, 13), compensated);
    commit_binding(&mut g, fact(john, r, 14), 4).unwrap();
    assert_eq!(answer(&g, 14), (["John", "R"], [11, 14]));
    // the answer before the rename still depends on Emma alone
    assert_eq!(answer(&g, 10), original);
}

/// LARQL CONVERGE-024: the code of the selected person is absent. An earlier answer never stands in for it, a change
/// to someone else cannot supply it, and an absence nobody selected blocks nothing.
#[test]
fn an_absent_dependency_blocks_only_the_answers_that_select_it() {
    let [yellow, emma, john, k, r] = [0, 1, 2, 3, 4];
    let edits = [
        fact(yellow, emma, 1),
        fact(emma, k, 1),
        fact(yellow, john, 2),
        fact(emma, r, 3),
        fact(john, k, 4),
        fact(yellow, emma, 5),
    ];
    // the person, and the person's code with the revision it was bound at
    let expected = [
        (1, emma, Some((k, 1))), // John has no code either, and nothing asks for it
        (2, john, None),         // not Emma's K
        (3, john, None),         // Emma's new code is not John's
        (4, john, Some((k, 4))), // K again, through John
        (5, emma, Some((r, 3))),
    ];
    let mut g = fixture(64);
    for (i, &edit) in edits.iter().enumerate() {
        commit_binding(&mut g, edit, 4).unwrap();
        // every revision that is complete reads as it did, whatever was supplied later
        let open = edits.get(i + 1).map_or(u64::MAX, |next| next.revision);
        let view = SlotView::of(&g);
        for (at, person, code) in expected.into_iter().filter(|e| e.0 < open) {
            let who = view.binding_at(yellow, 0, at).unwrap().unwrap().target;
            let read = view.binding_at(who, 0, at).unwrap();
            assert_eq!((who, read.map(|b| (b.target, b.revision))), (person, code));
        }
    }
}

/// A slot says 2, then 3, then 2 again. What was computed from the first 2 is history, although the slot says the same
/// now, and a version that the cycle rejected does not count.
#[test]
fn an_equal_value_does_not_make_a_superseded_version_current() {
    use qlm_block::cycle::selection::{is_eligible, names::DERIVED_FROM};
    let mut g = fixture(slots::VERSION_EDGES);
    let slot = g.types.get("slot/0").unwrap();
    let mut said = vec![];
    for b in [fact(0, 2, 1), fact(0, 3, 2), fact(0, 2, 3)] {
        commit_binding(&mut g, b, 3).unwrap();
        said.push(g.edges(0, slot)[0].dst);
    }
    let from = g.types.id(DERIVED_FROM);
    let mut result = |version| {
        let by = g.provenance(0).unwrap().clone();
        let n = g.add_node(NodeKind::Result, by).unwrap();
        g.add_edge(n, from, version, 1.0).unwrap();
        n
    };
    let [first, second, last] = [result(said[0]), result(said[1]), result(said[2])];
    let current = |g: &Graph| [first, second, last].map(|n| is_eligible(g, n).unwrap());
    let holds = |v| slots::version_value(&g, v).unwrap();
    assert_eq!(holds(said[0]), holds(said[2]));
    assert_eq!(current(&g), [false, false, true]);
    let rejected = g.types.id(qlm_block::cycle::REJECTED);
    g.set_attr(said[2], rejected, qlm_alu::Value::Bool(true))
        .unwrap();
    assert_eq!(current(&g), [false, true, false]);
}
