use super::*;

/// The model scorer of the fixture model (the read_policy fixture templates, deterministic parameters).
fn fixture_scorer(m: &Model) -> Arc<qlm_block::quantity::scorer::ScorerData> {
    use qlm_block::quantity::scorer::{ScorerData, ScorerParams, Templates};
    let templates: Templates =
        serde_json::from_str(include_str!("../fixtures/read_scorer/templates.json")).unwrap();
    let some = |n: usize| {
        (0..n)
            .map(|i| ((i * 37 + 11) % 101) as f64 / 101.0 - 0.5)
            .collect()
    };
    let vocab = words(m)[..m.v1() - 1].to_vec();
    let params = ScorerParams {
        theta: some(templates.buckets as usize),
        dense: some(templates.dense.len() * 2),
        dim: 2,
        word_classes: vec![1; vocab.len()],
        word_vectors: some(vocab.len() * 2),
    };
    Arc::new(
        ScorerData::new(
            qlm_block::PolicyIdentity::Caller,
            templates,
            params,
            &vocab,
            [],
        )
        .unwrap(),
    )
}

/// Rows with evidence (S2.2e-2, req 40): every candidate of the value read carries the read's own policy's terms,
/// rebuilt from the Result tree on the graph; they make the read's probabilities on the graph bit for bit (the
/// engine checks it, or refuses), the records first; asking for them changes no row; the caller's caps refuse, typed.
#[test]
fn rows_carry_each_candidates_scorer_terms() {
    use qlm_block::compose::EvidenceCaps;
    use qlm_block::quantity::scorer::Term;
    let m = model();
    let d = ComposeData {
        scorer: Some(fixture_scorer(&m)),
        ..data(&m, true)
    };
    let mut cfg = numeric_cfg(0.0);
    cfg.derive.depth = 2;
    let own = Composition::new(config(&m, vec![TopStageConfig::Numeric(cfg)]), d, m.v1()).unwrap();
    let ids: Vec<u32> = (["question", ":", "3", "and", "4", "and", "7", "?"]
        .map(id)
        .into_iter())
    .chain([m.end() as u32])
    .chain(["answer", ":", "7"].map(id))
    .collect();
    let caps = EvidenceCaps {
        max_rows: 16,
        max_candidates: 1000,
    };
    let rows_of = |evidence: Option<EvidenceCaps>| {
        let cfg = InvokeRowsConfig {
            top_k: 3,
            every: true,
            positions: RowPositions::All,
            classes: None,
            evidence,
        };
        let mut s = own.session(m.clone(), Policy::Threshold, 64).unwrap();
        s.invoke_rows(&ids, &cfg)
    };
    let plain = rows_of(None).unwrap();
    let rows = rows_of(Some(caps)).unwrap();
    // asking for evidence changes no row but adds the terms
    assert_eq!(plain.len(), rows.len());
    let mut dense_count = 0;
    let mut extended = false;
    let mut with_terms = 0;
    for (p, r) in plain.iter().zip(&rows) {
        let mut r2 = r.clone();
        r2.value.terms = None;
        if let Some(b) = &mut r2.boolean {
            b.terms = None;
        }
        assert_eq!(*p, r2, "the row without its terms is the plain row");
        assert!(p.value.terms.is_none());
        let Some(Ok(ev)) = &r.value.terms else {
            continue;
        };
        let ts = &ev.candidates;
        with_terms += 1;
        assert_eq!(ts.len(), r.value.count, "every candidate, not only the top");
        for (i, c) in ts.iter().enumerate() {
            assert_eq!(c.item, i);
            assert_eq!(
                c.evidence.check(c.score),
                Ok(()),
                "the terms make the score"
            );
            for term in &c.evidence.terms {
                if let Term::Dense {
                    block,
                    sentence,
                    value,
                } = term
                {
                    let v = &ev.vectors[sentence];
                    assert_eq!(v.len(), 2);
                    let dot: f64 = v
                        .iter()
                        .enumerate()
                        .map(|(j, x)| {
                            let i = block * 2 + j;
                            x * (((i * 37 + 11) % 101) as f64 / 101.0 - 0.5)
                        })
                        .sum();
                    assert_eq!(dot.to_bits(), value.to_bits());
                    dense_count += 1;
                }
            }
            match c.level {
                0 => assert!(c.ops.is_empty(), "a record has no operation"),
                l => assert_eq!(c.ops.len(), l, "one operation per step of the tree"),
            }
            if let Some(Term::Earlier { item, score }) = c.evidence.terms.first() {
                extended = true;
                assert_eq!(c.earlier_node, Some(ts[*item].node));
                assert!(*item < i && score.to_bits() == ts[*item].score.to_bits());
            }
        }
        let j = r.to_json();
        assert_eq!(j["value"]["terms"].as_array().unwrap().len(), ts.len());
    }
    assert!(with_terms > 0, "some row has a read with derivations");
    assert!(dense_count > 0 && extended);
    // the report of a position carries the same terms for the read that is open there, and looking commits nothing
    let mut s = own.session(m.clone(), Policy::Threshold, 64).unwrap();
    for &t in &ids[..ids.len() - 1] {
        s.push_unscored(t).unwrap();
    }
    let lp = s.next_log_probs().unwrap();
    let report = s.evidence(s.pushed()).unwrap();
    assert!(report.covered.contains(&Family::Numeric));
    let (goal, open) = report.numeric.expect("a read is open at the answer");
    assert!(!open.candidates.is_empty());
    for c in &open.candidates {
        assert_eq!(c.evidence.check(c.score), Ok(()));
    }
    let read = s.reads().last().unwrap().clone();
    assert_eq!(read.goal, goal);
    assert!(read.committed.is_empty());
    assert_eq!(s.next_log_probs().unwrap(), lp);
    assert_eq!(
        rows_of(Some(EvidenceCaps {
            max_rows: rows.len(),
            ..caps
        }))
        .unwrap(),
        rows
    );
    for (what, c) in [
        (
            RowCap::Rows,
            EvidenceCaps {
                max_rows: 1,
                ..caps
            },
        ),
        (
            RowCap::Candidates,
            EvidenceCaps {
                max_candidates: 1,
                ..caps
            },
        ),
    ] {
        assert!(matches!(rows_of(Some(c)),Err(RowsRefusal::OutOfCaps{what:w,cap:1,..}) if w==what));
    }
}

/// A read scored by a caller's policy has no model terms: rows with evidence are refused, typed; without, unchanged.
#[test]
fn rows_with_evidence_under_a_callers_policy_are_refused() {
    let (mut a, _, m) = pair(0.0);
    let ids: Vec<u32> = (["question", ":", "3", "and", "4", "and", "7", "?"]
        .map(id)
        .into_iter())
    .chain([m.end() as u32])
    .collect();
    let cfg = InvokeRowsConfig {
        top_k: 1,
        every: true,
        positions: RowPositions::All,
        classes: None,
        evidence: Some(qlm_block::compose::EvidenceCaps {
            max_rows: 16,
            max_candidates: 1000,
        }),
    };
    let e = a.invoke_rows(&ids, &cfg).unwrap_err();
    assert_eq!(e, RowsRefusal::NoEvidence);
}

#[derive(Clone, Copy)]
enum Fault {
    Score,
    Missing,
    Short,
}
impl DerivationPolicy for Fault {
    fn identity(&self) -> PolicyIdentity {
        PolicyIdentity::Caller
    }
    fn score(
        &mut self,
        _: &QuantityState,
        _: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, PolicyError> {
        Ok(vec![0.; new.len()])
    }
}
impl ReadPolicy for Fault {
    fn initial(&self) -> Box<dyn ReadPolicy> {
        Box::new(*self)
    }
    fn begin(&mut self, _: &str) -> Result<(), String> {
        Ok(())
    }
    fn evidence(
        &mut self,
        _: &QuantityState,
        d: &[Derivation],
    ) -> Option<Result<ReadTerms, PolicyError>> {
        use qlm_block::quantity::scorer::{Evidence, Term};
        let mut items = vec![Evidence::default(); d.len()];
        if d.len() > 1 {
            match self {
                Fault::Score => items[0].terms.push(Term::Bucket {
                    bucket: 0,
                    weight: 1.,
                }),
                Fault::Missing => {
                    return Some(Err(PolicyError::MissingSymbol {
                        op: "unknown".into(),
                    }))
                }
                Fault::Short => {
                    items.pop();
                }
            }
        }
        Some(Ok(ReadTerms {
            items,
            ..Default::default()
        }))
    }
}

#[test]
fn rejects_faulty_policy_evidence() {
    let m = model();
    let top = Composition::new(
        config(&m, vec![TopStageConfig::Numeric(numeric_cfg(0.))]),
        data(&m, true),
        m.v1(),
    )
    .unwrap();
    let ids = ["question", ":", "3", "and", "4", "?", "answer"].map(id);
    let run = |fault: Fault| {
        top.session_with(m.clone(), Policy::Threshold, 64, Some(Box::new(fault)))
            .unwrap()
            .invoke_rows(
                &ids,
                &InvokeRowsConfig {
                    top_k: 1,
                    every: true,
                    positions: RowPositions::All,
                    classes: None,
                    evidence: Some(EvidenceCaps {
                        max_rows: 16,
                        max_candidates: 1000,
                    }),
                },
            )
            .unwrap_err()
    };
    assert_eq!(
        run(Fault::Score),
        RowsRefusal::NotTheReadsScores { item: 0 }
    );
    assert_eq!(
        run(Fault::Missing),
        RowsRefusal::Policy(PolicyError::MissingSymbol {
            op: "unknown".into()
        })
    );
    assert!(matches!(run(Fault::Short),RowsRefusal::Count{expected,actual} if expected==actual+1));
}
