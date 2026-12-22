use super::*;
use qlm_format::Checkpoint;
fn limits() -> Limits {
    Limits {
        documents: 4,
        tokens: 12,
        paths: 256,
        trials: 10000,
        rules: 31,
        positions: 32,
        symbols: 6,
    }
}

#[test]
fn incomplete_search_does_not_return_a_checkpoint() {
    let raw = "A x A x";
    let attempt = |l| acquire(raw, l, &|| false, &mut |_| true).err();
    assert_eq!(
        attempt(Limits {
            rules: 1,
            ..limits()
        }),
        Some(Refusal::Limit("rules"))
    );
    assert!(matches!(
        attempt(Limits {
            paths: 1,
            ..limits()
        }),
        Some(Refusal::Limit("paths"))
    ));
    assert_eq!(
        acquire(raw, limits(), &|| true, &mut |_| true).err(),
        Some(Refusal::Cancelled)
    );
    assert_eq!(
        acquire(raw, limits(), &|| false, &mut |_| false).err(),
        Some(Refusal::Sink)
    );
    assert_eq!(
        acquire("", limits(), &|| false, &mut |_| true).err(),
        Some(Refusal::Empty)
    );
}

#[test]
fn supplied_veto_and_surviving_competitor_round_trip() {
    // Two distinct destinations for a repeated query. This is a codec test,
    // independent of whether this training population would favour either rule.
    let mut acquired = acquire("A x y A", limits(), &|| false, &mut |_| true).unwrap();
    let rule = |address| Rule {
        address,
        weight: 1,
        when: None,
    };
    acquired.read.policy = Policy {
        rules: vec![rule(0), rule(SIDE)],
        veto: Some((0, Condition { symbol: 0, back: 0 })),
    };
    let tmp = std::env::temp_dir().join(format!("qlm-policy-{}", std::process::id()));
    let id = acquired
        .save(
            &tmp,
            crate::sections::EntryPoint::AcquireCommand,
            "ab".repeat(32),
            "2026-12-20T00:00:00Z",
        )
        .unwrap();
    let ck = Checkpoint::open(&tmp).unwrap();
    std::fs::remove_dir_all(tmp).unwrap();
    assert_eq!(id, ck.id);
    let sections = Sections::from_checkpoint(&ck).unwrap();
    assert_eq!(
        sections.occurrences.as_ref(),
        Some(&acquired.read.clone().into())
    );
    let model = Arc::new(Model::from_checkpoint_base_only(&ck).unwrap());
    let run = |sections| {
        let mut s = Composition::from_sections(sections, &ck.vocab)
            .unwrap()
            .session(model.clone(), crate::Policy::Threshold, 12)
            .unwrap();
        for y in [0, 1, 2, 0] {
            s.push_unscored_from(y, qlm_wgraph::Mode::Observed).unwrap();
        }
        let (row, e) = s.next_with_evidence().unwrap();
        assert!(s.replay_difference().unwrap().is_none());
        (row, e.to_json()["decisions"][0]["terms"]["paths"].clone())
    };
    let (row, paths) = run(sections.clone());
    assert_eq!(paths[0]["mass"], 0.);
    assert_eq!(paths[0]["before_veto"], 1.);
    let mut weaker = sections.clone();
    weaker
        .occurrences
        .as_mut()
        .unwrap()
        .rules_mut()
        .unwrap()
        .weights[1] = 0.25;
    let (changed, observed) = run(weaker);
    assert_ne!(changed, row);
    assert_eq!(observed[1]["mass"], 1.0 / 3.0);
    assert_eq!(paths[0]["veto"], paths[0]["query"]);
    assert_eq!(paths[1]["mass"], 1.);
    assert_ne!(paths[0]["destination"], paths[1]["destination"]);
    assert!(row[2] > row[1]);
    let mut no_veto = sections;
    no_veto
        .occurrences
        .as_mut()
        .unwrap()
        .rules_mut()
        .unwrap()
        .policy
        .veto = None;
    let (control, _) = run(no_veto);
    assert_eq!(control[1], control[2]);
    assert_ne!(control, row);
}

#[test]
fn description_charge_counts_utf8_escapes_and_decimal_digits() {
    let counts = BTreeMap::from([(String::new(), 12), ("π".to_owned(), 1)]);
    assert_eq!(
        count_bits(&counts),
        HEADER_BITS + 8 * r#"{"":12,"π":1}"#.len()
    );
    let escaped = BTreeMap::from([(String::from("\"\\\n\u{1}"), 10)]);
    assert_eq!(
        count_bits(&escaped),
        HEADER_BITS + 8 * (2 + 3 + 2 + 2 + 2 + 2 + 6)
    );
}
#[test]
fn mask_limit_is_a_typed_refusal() {
    let read = acquire("A x A x", limits(), &|| false, &mut |_| true)
        .unwrap()
        .read;
    let mut doc = crate::compose::Document::new(qlm_wgraph::StateBudgets {
        max_nodes: 0,
        max_edges: 1,
        max_dense_values: 0,
    });
    for _ in 0..=TOKEN_LIMIT {
        doc.push(1).unwrap();
    }
    assert_eq!(
        Observation::gather(&doc.graph(), 0..1, 256).unwrap_err(),
        ReadError::TokenLimit
    );
    assert_eq!(
        read.predict(&doc.graph(), &vec![0.; read.width], |_| {})
            .unwrap_err(),
        ReadError::TokenLimit
    );
}
