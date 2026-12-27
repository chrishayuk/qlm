use super::*;

fn step(name: &str) -> PlacedStep {
    struct Same;
    impl Operator for Same {
        fn content(&self) -> qlm_program::capability::Id {
            qlm_program::template::ContentHasher::new("test/same").finish()
        }
        fn apply(
            &self,
            _: &Graph,
            _: NodeId,
            _: NodeId,
            row: &[f64],
        ) -> Result<crate::cycle::Output, String> {
            Ok(crate::cycle::Output {
                row: row.to_vec(),
                work: 0,
                counted: Default::default(),
            })
        }
        fn work(&self) -> u64 {
            0
        }
        fn physical(&self, _: &Graph) -> crate::cycle::Physical {
            Default::default()
        }
    }
    PlacedStep {
        rows: true,
        reads: Vec::new(),
        name: name.into(),
        from: format!("{name}/below"),
        to: name.into(),
        op: StepOperator::Other(Arc::new(Same)),
    }
}

fn shape(order: &[Entry]) -> String {
    (order.iter())
        .map(|e| match e {
            Entry::Stage(i) => i.to_string(),
            Entry::Step(s) => s.name.clone(),
            Entry::OpenVocabulary => "|".into(),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// An order lists every stage once, in the configuration's order, and the open vocabulary's place at most
/// once, after them; steps stand anywhere. `order_of` builds it from places, keeping the order given among
/// steps at one place.
#[test]
fn an_order_is_one_list_and_is_checked() {
    let o = order_of(
        2,
        [
            (None, step("e")),
            (Some(1), step("b")),
            (Some(0), step("a")),
            (Some(1), step("c")),
            (Some(2), step("d")),
        ],
    )
    .unwrap();
    assert_eq!(shape(&o), "a 0 b c 1 d | e");
    check_order(&o, 2).unwrap();
    assert_eq!(steps_of(&o).count(), 5);
    assert_eq!(shape(&stages_only(3)), "0 1 2");
    check_order(&stages_only(3), 3).unwrap();
    assert!(order_of(2, [(Some(3), step("x"))]).is_err());
    // no step at the end: no place for the open vocabulary is listed
    assert_eq!(shape(&order_of(1, [(Some(1), step("a"))]).unwrap()), "0 a");
    for (bad, why) in [
        (
            vec![Entry::Stage(1), Entry::Stage(0)],
            "stage 1 where stage 0",
        ),
        (vec![Entry::Stage(0)], "1 of the composition's 2"),
        (
            vec![Entry::Stage(0), Entry::OpenVocabulary, Entry::Stage(1)],
            "after the open vocabulary",
        ),
        (
            vec![
                Entry::Stage(0),
                Entry::Stage(1),
                Entry::OpenVocabulary,
                Entry::OpenVocabulary,
            ],
            "twice",
        ),
    ] {
        let e = check_order(&bad, 2).unwrap_err();
        assert!(e.contains(why), "{e}");
    }
}

#[test]
fn retained_aliases_are_visible_only_in_the_requesting_chain() {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, qlm_wgraph::Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 8,
        max_edges: 8,
        max_dense_values: 16,
    });
    let types = CycleTypes::intern(&mut g, 0);
    let names = ["first", "second"];
    let order = names.map(|name| PlacedStep {
        reads: vec![(BASE.into(), name.into())],
        ..step(&format!("{name}/result"))
    });
    check(&order, &[1]).unwrap();
    let mut kept = Kept::new();
    keep(&order, &mut kept, BASE, &[0.]);
    assert_eq!(kept.len(), 2);
    let limits = StepLimits {
        max_nodes_read: 64,
        max_held: 64,
    };
    let seen = std::cell::Cell::new(0);
    for i in 0..2 {
        run_recorded(
            &mut g,
            &types,
            &order,
            i..i + 1,
            &[],
            &mut kept,
            vec![0.],
            Account {
                limits,
                costs: &mut StepCosts::default(),
                cancel: &|| false,
                prepared: &mut Prepared::default(),
            },
            None,
            Some(&|g, pos, index, _, _, _, _| {
                assert_eq!(i, index);
                let row = |name| g.types.get(name).and_then(|ty| g.dense(pos, ty));
                assert_eq!(row(names[i]), Some(&[0.][..]));
                assert_eq!(row(names[1 - i]), None);
                seen.set(seen.get() + 1);
                Ok(())
            }),
        )
        .unwrap();
    }
    assert_eq!(seen.get(), 2);
}

#[test]
fn retained_input_and_immediate_input_must_have_one_producer() {
    let stage = PlacedStep {
        rows: false,
        ..step("stage")
    };
    let first = PlacedStep {
        from: "retained".into(),
        ..step("first")
    };
    let later = PlacedStep {
        reads: vec![("stage".into(), "retained".into())],
        ..step("later")
    };
    let mut order = [stage, first, later];
    check(&order, &[2]).unwrap();
    order[2].reads[0].0 = BASE.into();
    assert!(check(&order, &[2]).is_err());
    order[2].reads[0].0 = "stage".into();
    order[2].from = "first".into();
    assert!(check(&order, &[])
        .unwrap_err()
        .contains("shadows chain row"));
    assert!(check(&order, &[1, 2]).is_err());
    order[1].to = "retained".into();
    assert!(check(&order, &[2]).is_err());
}

#[test]
fn authority_aliases_share_payload_only_with_the_same_source() {
    let mut consumer = step("end");
    consumer.reads = vec![
        (BASE.into(), "left".into()),
        (BASE.into(), "right".into()),
        ("s".into(), "other".into()),
    ];
    let producer = PlacedStep {
        rows: false,
        ..step("s")
    };
    let order = [producer, consumer];
    check(&order, &[1]).unwrap();
    let mut kept = Kept::new();
    keep(&order, &mut kept, BASE, &[1.0]);
    keep(&order, &mut kept, "s", &[1.0]);
    assert_eq!(kept.len(), 3);
    assert!(Arc::ptr_eq(&kept[0].1, &kept[1].1));
    assert!(!Arc::ptr_eq(&kept[0].1, &kept[2].1));
    let mut conflict = order.clone();
    conflict[1].reads[2].1 = "left".into();
    assert!(check(&conflict, &[1]).is_err());
    let mut ignored = order.clone();
    ignored[1].rows = false;
    assert!(check(&ignored, &[1]).is_err());
    assert!(check(
        &[order[0].clone(), order[0].clone(), order[1].clone()],
        &[2]
    )
    .is_err());
}

/// A step reads by name only a distribution made before it; consecutive row-reading steps are one chain.
#[test]
fn a_step_reads_only_what_is_made_before_it() {
    let reading = |name: &str, made: &str| PlacedStep {
        reads: vec![(made.into(), "kept".into())],
        ..step(name)
    };
    let graph_only = |name: &str| PlacedStep {
        rows: false,
        ..step(name)
    };
    check(&[graph_only("s"), reading("a", BASE)], &[1]).unwrap();
    check(&[graph_only("s"), reading("a", "s")], &[1]).unwrap();
    let e = check(&[reading("a", "s"), graph_only("s")], &[2]).unwrap_err();
    assert!(e.contains("no step before it makes it"), "{e}");
    // two row-reading steps in a row must chain (the second reads what the first writes)
    assert!(check(&[step("a"), step("b")], &[2]).is_err());
    let chained = PlacedStep {
        from: "a".into(),
        ..step("b")
    };
    check(&[step("a"), chained.clone()], &[2]).unwrap();
    // not across the open vocabulary's place: each side is its own sequence
    check(&[step("a"), step("b")], &[1]).unwrap();
}
