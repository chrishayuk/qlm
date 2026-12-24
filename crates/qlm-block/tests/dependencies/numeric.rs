use super::*;
use panel::{bits, probe, Rows};
#[path = "panel.rs"]
mod panel;

#[test]
fn dependency_numeric() {
    let m = model();
    let (word, graph) = compositions(&m);
    for source in [&graph, &word] {
        let data = source.data().clone();
        let native = data.numeric.as_ref().unwrap().address.is_some();
        let run = |(data, cfg): &(ComposeData, ComposeConfig)| -> Result<Rows, String> {
            let c = Composition::new(cfg.clone(), data.clone(), m.v1())?;
            let mut s = c.session_with(m.clone(), Policy::Threshold, 64, Some(Box::new(Flat)))?;
            let mut rows = Vec::new();
            let mut weights = Vec::new();
            for t in document(&m) {
                let row = s.next_log_probs()?;
                rows.extend(bits(&row));
                {
                    let g = s.document().graph();
                    if let Some(&n) = g.token_nodes().last() {
                        if let Some(w) = g.types.get(NUMERIC_READ).and_then(|k| g.dense(n, k)) {
                            weights.extend(bits(w));
                        }
                    }
                }
                rows.push(s.push(t)?.to_bits());
            }
            weights.extend(s.traces().iter().map(|t| t.lam.to_bits()));
            Ok((weights, rows))
        };
        for post in [0., 2.] {
            let mut cfg = config(&m);
            let TopStageConfig::Numeric(ref mut num) = cfg.top[0];
            num.post_n = post;
            let b = (data.clone(), cfg);
            let mode = if native { "graph" } else { "word" };
            let name = |field: &str| format!("{mode}.post{post}.{field}");
            let ids = "B1.1,B1.10,B5.1";
            type Entry<'a> = ([Option<&'a str>; 2], u64, u64);
            let run_gate = |(p, counts): &(GateParams, Vec<Entry<'_>>)| {
                let mut x = b.clone();
                // A version 1 edit changes both priors. Keep the original
                // panel and test independent edits in dependencies/context.
                x.0.numeric.as_mut().unwrap().end_prior = EndPrior::new(p.a, p.b)?;
                x.0.numeric.as_mut().unwrap().value_gate = Arc::new(CountedGate::from_counts(
                    &words(&m),
                    counts.iter().map(|(k, n, h)| (k.to_vec(), *n, *h)),
                    *p,
                )?);
                run(&x)
            };
            let gate = (params(2), counted());
            let mut changed = counted();
            changed[4].2 -= 1;
            let effects = probe(
                ids,
                &name("counts"),
                &gate,
                [vec![], changed, vec![([Some("answer"), Some(":")], 30, 1)]],
                |x, v| x.1 = v,
                run_gate,
            );
            if native {
                assert!(effects.iter().all(|x| x == "same"));
            }
            for (field, values) in [
                ("a", [0., 1.25, 4.]),
                ("b", [0., 3.25, 15.]),
                ("s", [0., 2.25, 6.]),
                ("min_lam", [0., 0.125, 0.8]),
            ] {
                let effects = probe(
                    ids,
                    &name(field),
                    &gate,
                    values,
                    |x, v| match field {
                        "a" => x.0.a = v,
                        "b" => x.0.b = v,
                        "s" => x.0.s = v,
                        _ => x.0.min_lam = v,
                    },
                    run_gate,
                );
                if native {
                    let active = post > 0. && matches!(field, "a" | "b");
                    assert_eq!(effects[2], if active { "downstream" } else { "same" });
                    if active {
                        let mut other = gate.clone();
                        if field == "a" {
                            other.0.a = 4.;
                        } else {
                            other.0.b = 15.;
                        }
                        let orig = run_gate(&gate).unwrap().1;
                        let alt = run_gate(&other).unwrap().1;
                        let last = orig.len() / 11 * 10;
                        assert_eq!(&orig[..last], &alt[..last]);
                        let end = last + m.end();
                        assert_eq!(
                            f64::from_bits(alt[end]) > f64::from_bits(orig[end]),
                            field == "a"
                        );
                    }
                }
            }
            probe(
                ids,
                &name("coarse_len"),
                &gate,
                [0, 2, 3],
                |x, v| x.0.coarse_len = v,
                run_gate,
            );
            probe(
                ids,
                &name("width"),
                &gate,
                [0, 1, 3],
                |x, v| x.0.width = v,
                run_gate,
            );
            if native {
                let table = &data
                    .numeric
                    .as_ref()
                    .unwrap()
                    .address
                    .as_ref()
                    .unwrap()
                    .value;
                let (keys, n, hits) = table.fine_counts();
                let graph_run = |p: &GateParams| {
                    let gate = CountedGate::from_packed(
                        table.pool(),
                        keys.to_vec(),
                        n.to_vec(),
                        hits.to_vec(),
                        *p,
                    )?;
                    let mut x = b.clone();
                    x.0.numeric
                        .as_mut()
                        .unwrap()
                        .address
                        .as_mut()
                        .unwrap()
                        .value = Arc::new(gate);
                    run(&x)
                };
                let p = table.params();
                for field in ["a", "b", "s", "min_lam"] {
                    let effects = probe(
                        ids,
                        &name(&format!("active.{field}")),
                        &p,
                        [0., 0.25, 0.85],
                        |x, v| match field {
                            "a" => x.a = v,
                            "b" => x.b = v,
                            "s" => x.s = v,
                            _ => x.min_lam = v,
                        },
                        graph_run,
                    );
                    assert_eq!(effects[2], if field == "min_lam" { "same" } else { "both" });
                }
                probe(
                    ids,
                    &name("active.coarse_len"),
                    &p,
                    [0, 2, 3],
                    |x, v| x.coarse_len = v,
                    graph_run,
                );
                let effects = probe(
                    ids,
                    &name("answer_class"),
                    &b,
                    [0, id("question") + 1, id("how") + 1],
                    |x, v| {
                        let a = x.0.numeric.as_mut().unwrap().address.as_mut().unwrap();
                        Arc::make_mut(&mut a.classes)[id("answer") as usize] = v;
                    },
                    run,
                );
                assert_eq!(effects[1], "both");
                probe(
                    ids,
                    &name("address"),
                    &b,
                    [0, 1, 2],
                    |x, v| {
                        let a = &mut x.0.numeric.as_mut().unwrap().address;
                        match v {
                            0 => *a = None,
                            1 => a.as_mut().unwrap().families.reverse(),
                            _ => a.as_mut().unwrap().value = gate_table(&m),
                        }
                    },
                    run,
                );
            }
            if post > 0. {
                let cfg_run = |num: &NumericReadConfig| {
                    let mut x = b.clone();
                    x.1.top[0] = TopStageConfig::Numeric(num.clone());
                    run(&x)
                };
                let TopStageConfig::Numeric(ref num) = b.1.top[0];
                probe(
                    ids,
                    &name("post_n"),
                    num,
                    [0., 2.01, 20.],
                    |x, v| x.post_n = v,
                    cfg_run,
                );
                probe(
                    ids,
                    &name("read_min_lam"),
                    num,
                    [0., 0.11, 0.99],
                    |x, v| x.min_lam = v,
                    cfg_run,
                );
                probe(
                    ids,
                    &name("key.question_words"),
                    num,
                    [0, 1, 2],
                    |x, v| x.value_key.question_words = v,
                    cfg_run,
                );
                probe(
                    ids,
                    &name("offer_limit"),
                    num,
                    [Some(0), Some(128), Some(1)],
                    |x, v| x.max_offered = v,
                    cfg_run,
                );
                probe(
                    ids,
                    &name("depth"),
                    num,
                    [0, 2, 3],
                    |x, v| x.derive.depth = v,
                    cfg_run,
                );
                probe(
                    ids,
                    &name("beam"),
                    num,
                    [0, 19, 1],
                    |x, v| x.derive.beam = v,
                    cfg_run,
                );
                probe(
                    ids,
                    &name("operations"),
                    num,
                    [vec![], vec![AluOp::Add, AluOp::Mul], vec![AluOp::Sub]],
                    |x, v| x.derive.ops = v,
                    cfg_run,
                );
                probe(
                    ids,
                    &name("sign"),
                    num,
                    ["", "how", "?"],
                    |x, v| x.sign = v.into(),
                    cfg_run,
                );
                probe(
                    ids,
                    &name("result_bits"),
                    num,
                    [0, 4095, 2],
                    |x, v| x.result_bits = v,
                    cfg_run,
                );
                probe(
                    ids,
                    &name("work_bits"),
                    num,
                    [0, 65535, 3],
                    |x, v| x.work_bits = v,
                    cfg_run,
                );
            }
            probe(
                "B5.3",
                &name("frame_window"),
                &b,
                [0, 199, 1],
                |x, v| Arc::make_mut(&mut x.0.numeric.as_mut().unwrap().lexicon).frame_window = v,
                run,
            );
            probe(
                "B5.3",
                &name("lexical_limit"),
                &b,
                [0, 39, 1],
                |x, v| Arc::make_mut(&mut x.0.numeric.as_mut().unwrap().lexicon).max_chars = v,
                run,
            );
        }
    }
}
fn gate_table(m: &Model) -> Arc<CountedGate> {
    Arc::new(CountedGate::from_counts(&words(m), std::iter::empty(), params(2)).unwrap())
}

/// Leave the 630 registered arms intact. Activate the missing conditions
/// for the beam and window probes one at a time, with the same class map.
#[test]
fn beam_needs_a_second_level_and_window_needs_an_unlabelled_frame() {
    let m = model();
    let (word, graph) = compositions(&m);
    for source in [&word, &graph] {
        let row = |depth, beam, labelled: bool, window, post_n| {
            let mut data = source.data().clone();
            Arc::make_mut(&mut data.numeric.as_mut().unwrap().lexicon).frame_window = window;
            let mut cfg = config(&m);
            let TopStageConfig::Numeric(ref mut num) = cfg.top[0];
            num.derive.depth = depth;
            num.derive.beam = beam;
            num.post_n = post_n;
            let c = Composition::new(cfg, data, m.v1()).unwrap();
            let mut session = c
                .session_with(m.clone(), Policy::Threshold, 64, Some(Box::new(Flat)))
                .unwrap();
            let mut tokens = document(&m);
            tokens.truncate(tokens.len() - 2);
            // A third operand makes a second level possible at either beam width.
            tokens.splice(5..5, [id("and"), id("3")]);
            for &token in &tokens[if labelled { 0 } else { 2 }..] {
                session.push(token).unwrap();
            }
            panel::bits(&session.next_log_probs().unwrap())
        };
        for post in [0., 2.] {
            let anchor = row(1, 20, true, 200, post);
            assert_eq!(anchor, row(1, 20, true, 0, post));
            let unlabelled = row(1, 20, false, 200, post);
            assert_ne!(unlabelled, row(1, 20, false, 0, post));
            assert_eq!(unlabelled, row(1, 20, false, 200, post));
        }
        assert_eq!(row(1, 20, true, 200, 2.), row(1, 0, true, 200, 2.));
        let deep = row(2, 20, true, 200, 2.);
        assert_ne!(deep, row(2, 0, true, 200, 2.));
        assert_eq!(deep, row(2, 20, true, 200, 2.));
    }
}
