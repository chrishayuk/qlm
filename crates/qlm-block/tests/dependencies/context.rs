//! Interact checkpoint fields with their actual consumers. Preserve the
//! single-field reference register and also compare the operator identity.
use super::*;

fn with_params(gate: &CountedGate, edit: impl FnOnce(&mut GateParams)) -> Arc<CountedGate> {
    let (keys, n, hits) = gate.fine_counts();
    let mut p = gate.params();
    edit(&mut p);
    Arc::new(
        CountedGate::from_packed(gate.pool(), keys.to_vec(), n.to_vec(), hits.to_vec(), p).unwrap(),
    )
}

#[derive(Debug, PartialEq)]
struct Observation {
    id: String,
    answer: Vec<u64>,
    after: Vec<u64>,
}

fn observe(m: &Arc<Model>, data: &ComposeData, cfg: &ComposeConfig) -> Result<Observation, String> {
    let c = Composition::new(cfg.clone(), data.clone(), m.v1())?;
    let mut s = c.session_with(m.clone(), Policy::Threshold, 64, Some(Box::new(Flat)))?;
    let input = document(m);
    for &t in &input[..input.len() - 2] {
        s.push(t)?;
    }
    let (a, report) = s.next_with_evidence().map_err(|e| format!("{e:?}"))?;
    assert_eq!(report, s.evidence(s.pushed()).unwrap());
    let policy_id = report
        .uncovered_steps
        .iter()
        .chain(&report.decisions)
        .find(|d| d.family.name() == "value")
        .map(|d| d.policy_id.clone())
        .unwrap_or_default();
    s.push(id("7"))?;
    let bits = |r: &[f64]| r.iter().map(|x| x.to_bits()).collect();
    Ok(Observation {
        id: policy_id,
        answer: bits(&a),
        after: bits(&s.next_log_probs()?),
    })
}

#[test]
fn minimum_changes_identity_but_admission_reads_the_step_threshold() {
    let m = model();
    let (word, graph) = compositions(&m);
    for source in [&word, &graph] {
        let data = source.data();
        for post in [0., 2.] {
            let mut cfg = config(&m);
            let TopStageConfig::Numeric(n) = &mut cfg.top[0];
            n.post_n = post;
            let base = observe(&m, data, &cfg).unwrap();
            assert!(!base.id.is_empty());
            let mut closed = cfg.clone();
            let TopStageConfig::Numeric(step) = &mut closed.top[0];
            step.min_lam = 0.999;
            let excluded = observe(&m, data, &closed).unwrap();
            assert_ne!(base.answer, excluded.answer);
            for active in [false, true] {
                let mut modified = data.clone();
                let d = modified.numeric.as_mut().unwrap();
                let gate = if active {
                    let Some(a) = d.address.as_mut() else {
                        continue;
                    };
                    &mut a.value
                } else {
                    &mut d.value_gate
                };
                *gate = with_params(gate, |p| p.min_lam = 0.999);
                let alt = observe(&m, &modified, &cfg).unwrap();
                assert_ne!(base.id, alt.id);
                assert_eq!(base.answer, alt.answer);
                assert_eq!(base.after, alt.after);
                assert_eq!(
                    excluded.answer,
                    observe(&m, &modified, &closed).unwrap().answer
                );
                assert_eq!(base, observe(&m, data, &cfg).unwrap());
            }
        }
    }
}

#[test]
fn graph_address_masks_word_counts_and_question_width_until_explicit_switch() {
    let m = model();
    let (word, graph) = compositions(&m);
    let mut edited = graph.data().clone();
    let empty =
        Arc::new(CountedGate::from_counts(&words(&m), std::iter::empty(), params(2)).unwrap());
    edited.numeric.as_mut().unwrap().value_gate = empty;
    let mut switched = edited.clone();
    switched.numeric.as_mut().unwrap().address = None;
    for post in [0., 2.] {
        let mut cfg = config(&m);
        let TopStageConfig::Numeric(num) = &mut cfg.top[0];
        num.post_n = post;
        let base = observe(&m, graph.data(), &cfg).unwrap();
        assert_eq!(base, observe(&m, &edited, &cfg).unwrap());
        let original = observe(&m, word.data(), &cfg).unwrap();
        let no_counts = observe(&m, &switched, &cfg).unwrap();
        assert_ne!(original.answer, no_counts.answer);
        assert_eq!(base.answer, original.answer);
        assert_eq!(base.after, original.after);
        let mut wide = cfg.clone();
        let TopStageConfig::Numeric(num) = &mut wide.top[0];
        num.value_key.question_words = 1;
        let wider = observe(&m, &edited, &wide).unwrap();
        assert_eq!(base.answer, wider.answer);
        assert_eq!(base.after, wider.after);
        assert_ne!(base.id, wider.id);
        assert!(observe(&m, &switched, &wide)
            .unwrap_err()
            .contains("a key of 3 components for width 2"));
        assert_eq!(base, observe(&m, graph.data(), &cfg).unwrap());
    }
}

#[test]
fn termination_prior_needs_post_evidence_even_after_removing_the_counts() {
    let m = model();
    let (_, graph) = compositions(&m);
    for post in [0., 2.] {
        let mut cfg = config(&m);
        let TopStageConfig::Numeric(n) = &mut cfg.top[0];
        n.post_n = post;
        let base = observe(&m, graph.data(), &cfg).unwrap();
        for (a, b) in [(4., 3.), (1., 15.)] {
            let mut data = graph.data().clone();
            let mut p = params(2);
            p.a = a;
            p.b = b;
            data.numeric.as_mut().unwrap().value_gate =
                Arc::new(CountedGate::from_counts(&words(&m), std::iter::empty(), p).unwrap());
            // Changing the old gate alone only changes the historical ID.
            let isolated = observe(&m, &data, &cfg).unwrap();
            assert_ne!(base.id, isolated.id);
            assert_eq!(base.answer, isolated.answer);
            assert_eq!(base.after, isolated.after);
            // Reproduce the v1 edit which changed both fields together.
            data.numeric.as_mut().unwrap().end_prior = EndPrior::new(a, b).unwrap();
            let changed = observe(&m, &data, &cfg).unwrap();
            assert_ne!(base.id, changed.id);
            assert_eq!(base.answer, changed.answer);
            if post == 0. {
                assert_eq!(base.after, changed.after);
            } else {
                let end = |x: &Observation| f64::from_bits(x.after[m.end()]);
                assert_ne!(end(&changed), end(&base));
                assert_eq!(end(&changed) > end(&base), a > 1.);
            }
            assert_eq!(base, observe(&m, graph.data(), &cfg).unwrap());
        }
    }
}

#[test]
fn only_the_explicit_end_prior_can_change_the_post_answer_rate() {
    let m = model();
    let (word, graph) = compositions(&m);
    for c in [word, graph] {
        for post in [0., 2.] {
            let mut cfg = config(&m);
            let TopStageConfig::Numeric(n) = &mut cfg.top[0];
            n.post_n = post;
            let base = observe(&m, c.data(), &cfg).unwrap();
            for (a, b) in [(0., 8.), (2., 0.), (4., 3.)] {
                let mut d = c.data().clone();
                d.numeric.as_mut().unwrap().end_prior = EndPrior::new(a, b).unwrap();
                let edited = observe(&m, &d, &cfg).unwrap();
                assert_eq!(base.answer, edited.answer);
                assert_ne!(base.id, edited.id);
                assert_eq!(base.after == edited.after, post == 0.);
                assert_eq!(edited, observe(&m, &d, &cfg).unwrap());
                assert_eq!(base, observe(&m, c.data(), &cfg).unwrap());
            }
        }
    }
}

#[test]
fn end_prior_and_post_count_are_admitted_together() {
    let m = model();
    let (word, graph) = compositions(&m);
    for c in [word, graph] {
        let probe = |post, a, b| {
            let mut cfg = config(&m);
            let TopStageConfig::Numeric(n) = &mut cfg.top[0];
            n.post_n = post;
            let mut d = c.data().clone();
            d.numeric.as_mut().unwrap().end_prior = EndPrior::new(a, b).unwrap();
            observe(&m, &d, &cfg)
        };
        let normal = probe(1., 0., 1.).unwrap();
        let half_max = f64::MAX / 2.;
        let boundary = probe(half_max, 0., half_max).unwrap();
        assert_eq!(normal.answer, boundary.answer);
        assert_eq!(normal.after, boundary.after);
        assert_ne!(normal.after, probe(0., 0., f64::MAX).unwrap().after);
        for (a, b) in [(0., f64::MAX), (f64::MAX, 0.), (half_max, half_max)] {
            let err = probe(f64::MAX, a, b).unwrap_err();
            assert!(err.contains("finite post_n + a + b"), "{err}");
        }
    }
}
