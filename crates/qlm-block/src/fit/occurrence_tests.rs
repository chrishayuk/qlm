use super::*;
use crate::saved::{self, EntryPoint, Maker};
use std::sync::Arc;
/// The read that a search kept.
fn rules(acquired: &mut Acquired) -> &mut Read {
    let read = acquired.made.sections.occurrences.as_mut().unwrap();
    read.rules_mut().unwrap()
}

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
fn ordered_trials_retain_the_first_tie_and_stop_on_refusal() {
    let plain = ADDRESSES * WEIGHTS.len();
    let conditions = 2 * CONTEXT;
    let drop = 1 + plain + conditions + 1;
    let total = drop + plain * conditions;
    // No observations. The cost is the description length alone.
    // Dropping the plain rule ties the incumbent, but is diagnostic only.
    let run = |limit, stop| {
        let mut rows = vec![];
        let result = Search {
            obs: vec![],
            bits: HEADER_BITS,
            symbols: 2,
            trials: 0,
            limits: Limits {
                trials: limit,
                ..limits()
            },
            record: &mut |t| {
                rows.push((t.ordinal, t.stage));
                t.ordinal != stop
            },
            cancel: &|| false,
        }
        .run();
        (result, rows)
    };
    let (result, rows) = run(total, 0);
    let (winner, reason) = result.unwrap();
    assert_eq!((winner.ordinal, reason), (1, "local_exhaustion"));
    assert_eq!(rows.len(), total);
    for ordinal in 1..=total {
        let stage = if ordinal == 1 {
            "empty"
        } else if ordinal <= 1 + plain {
            "plain"
        } else if ordinal < drop {
            "veto"
        } else if ordinal == drop {
            "drop"
        } else {
            "add"
        };
        assert_eq!(rows[ordinal - 1], (ordinal, stage));
    }
    for stop in [1, 1 + plain, drop - 1, drop, total] {
        let (sink, seen) = run(total, stop);
        assert_eq!(sink.unwrap_err(), Refusal::Sink);
        assert_eq!(seen, rows[..stop]);
        let (short, seen) = run(stop - 1, 0);
        assert_eq!(short.unwrap_err(), Refusal::Limit("trials"));
        assert_eq!(seen, rows[..stop - 1]);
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
    rules(&mut acquired).policy = Policy {
        rules: vec![rule(0), rule(SIDE)],
        veto: Some((0, Condition { symbol: 0, back: 0 })),
    };
    let tmp = std::env::temp_dir().join(format!("qlm-policy-{}", std::process::id()));
    let read = rules(&mut acquired).clone();
    let by = Maker {
        by: EntryPoint::AcquireCommand,
        engine: [0xab; 32],
        created: "2026-12-20T00:00:00Z",
    };
    let id = acquired.save(&tmp, by).unwrap();
    let ck = saved::open(&tmp, id).unwrap();
    std::fs::remove_file(tmp).unwrap();
    assert_eq!(name_of(&id), ck.model.id);
    let sections = ck.sections;
    assert_eq!(sections.occurrences.as_ref(), Some(&read.clone().into()));
    let model = Arc::new(ck.model);
    let run = |sections| {
        let mut s = Composition::from_sections(sections, &ck.words)
            .unwrap()
            .session(model.clone(), crate::Policy::Threshold, 12)
            .unwrap();
        for y in [0, 1, 2, 0] {
            s.push_unscored_from(y, crate::state::Mode::Observed)
                .unwrap();
        }
        let (row, e) = s.next_with_evidence().unwrap();
        assert!(s.replay_difference().unwrap().is_none());
        (row, e.to_json()["decisions"][0]["terms"]["paths"].clone())
    };
    use crate::dependency_panel::probe;
    let eval = |r: &Read| {
        r.check(r.width).map_err(|e| format!("{e:?}"))?;
        let mut x = sections.clone();
        x.occurrences = Some(r.clone().into());
        let (row, paths) = run(x);
        Ok((
            paths.to_string().bytes().map(u64::from).collect(),
            crate::dependency_panel::bits(&row),
        ))
    };
    let ids = "B3.3,B5.10";
    probe(
        ids,
        "rule.weight",
        &read,
        [0., 0.74, 0.25],
        |r, v| r.weights[1] = v,
        eval,
    );
    probe(
        ids,
        "rule.address",
        &read,
        [1, 2 * SIDE, SIDE + 1],
        |r, v| r.policy.rules[1].address = v,
        eval,
    );
    probe(
        ids,
        "rule.veto",
        &read,
        [
            None,
            Some((0, Condition { symbol: 1, back: 0 })),
            Some((1, Condition { symbol: 0, back: 0 })),
        ],
        |r, v| r.policy.veto = v,
        eval,
    );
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
    let mut acquired = acquire("A x A x", limits(), &|| false, &mut |_| true).unwrap();
    let read = rules(&mut acquired).clone();
    let mut doc = crate::compose::Document::new(crate::state::StateBudgets {
        max_nodes: 0,
        max_edges: 1,
        max_dense_values: 0,
    });
    for _ in 0..=TOKEN_LIMIT {
        doc.push(1).unwrap();
    }
    assert_eq!(
        Observation::gather(&doc.graph(), 0..1, 256, TOKEN_LIMIT).unwrap_err(),
        ReadError::TokenLimit
    );
    assert_eq!(
        read.predict(&doc.graph(), &vec![0.; read.width], |_| {})
            .unwrap_err(),
        ReadError::TokenLimit
    );
}

/// Internal projection only. The version 1 loader and fitter retain
/// their original token ceiling and work declarations.
#[test]
fn edited_destinations_beyond_one_machine_word_keep_all_paths() {
    const N: usize = 4096;
    let mut doc = crate::compose::Document::new(crate::state::StateBudgets {
        max_nodes: 0,
        max_edges: 3,
        max_dense_values: 0,
    });
    for i in 0..N {
        doc.push(if i < 3 || i == N - 1 { 0 } else { 1 }).unwrap();
    }
    let mut g = doc.graph_mut();
    let ids = g.token_nodes().to_vec();
    let rel = g.types.id(crate::occurrence::LINKS[0]);
    // Two distinct starts converge on one endpoint. The third edge
    // reaches a different occurrence of the same word.
    for (i, j) in [(0, 64), (1, 64), (2, N - 2)] {
        g.add_edge(ids[i], rel, ids[j], 1.).unwrap();
    }
    let rev = g.mutation_revision();
    assert_eq!(
        Observation::gather(&g, 0..1, 3, N - 1).unwrap_err(),
        ReadError::TokenLimit
    );
    assert_eq!(
        Observation::gather(&g, 0..1, 2, N).unwrap_err(),
        ReadError::Graph(crate::state::StateError::Budget("walk paths"))
    );
    let obs = Observation::gather(&g, 0..1, 3, N).unwrap();
    let rule = Rule {
        address: 0,
        weight: 1,
        when: None,
    };
    let mut policy = Policy {
        rules: vec![rule],
        veto: None,
    };
    let base = vec![0.25f64.ln(); 4];
    let mut witnesses = vec![];
    let row = obs
        .predict(&policy, &WEIGHTS, &base, |w| witnesses.push(w))
        .unwrap();
    assert_eq!(witnesses.len(), 3);
    for (w, (i, j)) in witnesses.iter().zip([(0, 64), (1, 64), (2, N - 2)]) {
        assert_eq!(
            (w.query, w.source, w.destination),
            (ids[N - 1], ids[i], ids[j])
        );
        assert_eq!(w.mass.to_bits(), 0.5f64.to_bits());
    }
    assert!((row[1].exp() - 0.625).abs() < 1e-15);
    policy.rules.push(policy.rules[0]);
    assert_eq!(row, obs.predict(&policy, &WEIGHTS, &base, |_| {}).unwrap());
    assert_eq!(rev, g.mutation_revision());
}

#[test]
fn dependency_discrete_search() {
    use crate::dependency_panel::{probe, Rows};
    let run = |l: &Limits| -> std::result::Result<Rows, String> {
        let mut mid = vec![];
        let a = acquire("A x A x", *l, &|| false, &mut |t| {
            mid.extend([t.loss.to_bits(), t.bits as u64]);
            true
        })
        .map_err(|e| format!("{e:?}"))?;
        Ok((
            mid,
            vec![
                a.winner.ordinal as u64,
                a.winner.loss.to_bits(),
                a.winner.bits as u64,
            ],
        ))
    };
    macro_rules! field {($($k:ident),*)=>{$(
        probe("B4.6",stringify!($k),&limits(),[0,limits().$k-1,1],|x,v|x.$k=v,run);
    )*}}
    field!(documents, tokens, paths, trials, rules, positions, symbols);
}

/// MIGRATE-026. Freeze the diagnostic boundary of the single version-one
/// read. No search, acquired checkpoint or external corpus is required.
#[test]
fn occurrence_v1_cannot_address_the_first_subject_from_the_final_question() {
    let counts = ". A B C D F G H direct final holds"
        .split_whitespace()
        .chain([""])
        .map(|word| (word.to_owned(), 1))
        .collect();
    let (model, vocab) = base(&counts).unwrap();
    let m = Arc::new(model);
    let word = |w: &str| vocab.iter().position(|v| v == w).unwrap();
    assert_eq!((ADDRESSES, SIDE, CONTEXT), (64, 8, 3));

    let run = |first: &str, question: &str, address| {
        let read = Read {
            version: 1,
            text: crate::TextLayer::DOCUMENT_1.into(),
            weights: WEIGHTS,
            policy: Policy {
                rules: vec![Rule {
                    address,
                    weight: 3,
                    when: None,
                }],
                veto: None,
            },
            max_tokens: TOKEN_LIMIT,
            max_paths: PATH_LIMIT,
            width: vocab.len() + 1,
        };
        let parts = Sections {
            occurrences: Some(read.into()),
            composition: vec![CompositionStage::Occurrences],
            ..Default::default()
        };
        let layer = crate::TextLayer::for_sections(vocab.clone(), &parts).unwrap();
        let composition = Composition::from_sections(parts, &vocab).unwrap();
        let mut s = composition
            .session(m.clone(), crate::Policy::Threshold, TOKEN_LIMIT)
            .unwrap();
        let text =
            format!("{first} holds D . A holds B . F holds C . G holds H . {question} holds");
        let mut tokens = layer.encode_document(&text).unwrap();
        assert_eq!(tokens.pop(), Some(vocab.len() as u32));
        for t in tokens {
            s.push_unscored_from(t, crate::state::Mode::Observed)
                .unwrap();
        }
        let (row, evidence) = s.next_with_evidence().unwrap();
        assert!(s.replay_difference().unwrap().is_none());
        let g = s.document().graph();
        let words: Vec<_> = g
            .token_sequence()
            .unwrap()
            .iter()
            .map(|&n| g.token(n).unwrap())
            .collect();
        assert_eq!(words.len(), 19);
        assert_eq!(words[0], word(first) as i64);
        let evidence = evidence.to_json();
        let paths = evidence["decisions"][0]["terms"]["paths"]
            .as_array()
            .unwrap()
            .len();
        (
            words,
            row.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
            paths,
            evidence,
        )
    };

    // A leads to B in both. Only the first document has a B subject
    // leading to D. The input difference survives on the graph.
    let mut active = 0;
    let mut witnesses = 0;
    for address in 0..ADDRESSES {
        let (left, lrow, lp, le) = run("B", "final A", address);
        let (right, rrow, rp, re) = run("C", "final A", address);
        assert_ne!(left[0], right[0]);
        assert_eq!(left[1..], right[1..]);
        assert_ne!(le, re, "lost evidence at address {address}");
        assert_eq!(lp, rp);
        witnesses += lp;
        assert_eq!(lrow, rrow, "unexpected distinction at address {address}");
        if lp > 0 {
            active += 1;
        }
    }
    // Counted from matching pairs strictly before each of the last eight queries.
    assert_eq!((active, witnesses), (39, 82));
    // Expose the pivot by hand. Two steps forward from the B subject
    // reaches D. From the B payload it reaches F in both documents.
    let (_, left, lp, _) = run("B", "direct B", 9);
    let (_, right, rp, _) = run("C", "direct B", 9);
    assert_eq!((lp, rp), (2, 1));
    assert!(f64::from_bits(left[word("D")]) > f64::from_bits(right[word("D")]));
    assert!(f64::from_bits(left[word("F")]) < f64::from_bits(right[word("F")]));
    assert_eq!(run("B", "direct B", 9).1, left);
}
