use super::*;
use crate::state::Mode;
use crate::{bench_data, ExactConfig, Policy};
use knotrail::ordered2::{Body, Edit, Value};

const LIMITS: Limits = Limits {
    positions: 20,
    values: 2000,
    iterations: 100,
    trials: 20,
    memory: 5,
    gtol: 1e-7,
    ftol: 1e-10,
    at_limit: AtLimit::Fail,
};

fn fixture() -> (Model, Arc<ExactMemory>, ExactMixConfig) {
    let m = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    let end = m.end() as u32;
    let mem = ExactMemory::build_documents(
        &[&[end, 1, end, 2, 3, end], &[end, 2, end, 3, 1, end]],
        m.v1(),
        ExactConfig {
            order: 3,
            discount: 0.75,
            floor: 0.01,
        },
    )
    .unwrap();
    (
        m,
        Arc::new(mem),
        ExactMixConfig {
            k_base: 0.7,
            w: 0.3,
            floor: 1e-30,
            prefix: vec![end],
        },
    )
}

#[test]
fn every_observation_matches_execution_including_end_reset_edit_and_replay() {
    let (m, mem, p) = fixture();
    let docs = [vec![vec![1], vec![2, 3]], vec![vec![2]]];
    let end = m.end() as u32;
    let acquired = rows(&m, mem.clone(), &p, &docs, LIMITS, &|| false, &|_| ()).unwrap();
    assert_eq!(acquired.len(), 7);
    let c = Composition::new(
        ComposeConfig {
            end,
            unk: None,
            stages: vec![StageConfig::Exact(p.clone())],
            spell: None,
            numeric: None,
        },
        ComposeData {
            exact: Some(mem.clone()),
            ..Default::default()
        },
        m.v1(),
    )
    .unwrap();
    let mut i = 0;
    for seq in [vec![1, end, 2, 3, end], vec![2, end]] {
        let mut s = c.session(&m, Policy::Threshold, seq.len() + 2).unwrap();
        for t in seq {
            let r = &acquired[i];
            assert_eq!(r.target, t as usize);
            assert_eq!(r.base, s.base().next_log_probs());
            assert_eq!(
                crate::mix::log_linear(&r.base, &r.memory, p.k_base, p.w, p.floor).unwrap(),
                s.next_log_probs().unwrap()
            );
            s.push_unscored_from(t, crate::state::Mode::Observed)
                .unwrap();
            i += 1;
        }
        assert_eq!(s.replay_difference().unwrap(), None);
    }
    assert_eq!(acquired[0].memory, mem.dist(&[end]).unwrap());
    assert_eq!(acquired[0].memory, acquired[5].memory);
    let limits = text::Limits {
        max_tokens: 8,
        max_bytes: 1 << 20,
    };
    let mut s = Session::new(&m, &c, &[], limits).unwrap();
    for t in [1, m.end()] {
        s.push(t, Mode::Observed).unwrap();
    }
    let (before, step) = (s.text.at(), ExactMixStep::new(mem.clone(), p).unwrap());
    let first = seen_tokens(&s)[0];
    let word = [(text::WORD, Value::Uint(2))];
    let edit = Edit::PutNode(first, Body::new("Token", first, &word).unwrap());
    s.text.revise(&[edit]).unwrap();
    let after = s.exact_memory(&step).unwrap();
    assert_ne!(after, acquired[2].memory);
    assert_eq!(after, mem.dist(&[2, end]).unwrap());
    s.text.go_to(before).unwrap();
    assert_eq!(s.exact_memory(&step).unwrap(), acquired[2].memory);
}

fn seen_tokens(s: &Session<&Model>) -> Vec<knotrail::Id> {
    let g = s.text.graph().unwrap();
    let sentences = g.row(text::TEXT).unwrap();
    let held = sentences.uses().iter().map(|u| g.row(u.target).unwrap());
    held.flat_map(|row| row.uses().iter().map(|u| u.target).collect::<Vec<_>>())
        .collect()
}

#[test]
fn mixture_gradients_are_local_and_match_central_differences() {
    let (m, mem, p) = fixture();
    let train = rows(
        &m,
        mem,
        &p,
        &[vec![vec![2, 1, 3]]],
        LIMITS,
        &|| false,
        &|_| (),
    )
    .unwrap();
    let f = |x: &[f64]| objective(&train, p.floor, x, &|| false).unwrap();
    let x = [0.8, 0.3];
    for i in 0..2 {
        let mut lo = x;
        let mut hi = x;
        lo[i] -= 1e-6;
        hi[i] += 1e-6;
        assert!((f(&x).1[i] - (f(&hi).0 - f(&lo).0) / 2e-6).abs() < 1e-7);
    }
    let expected = train.iter().map(|r| -r.base[r.target]).sum::<f64>() / train.len() as f64;
    assert!((f(&[1., 0.]).0 - expected).abs() < 1e-12);
}

#[test]
fn bounded_local_estimates_and_explicit_refusals() {
    let (m, mem, p) = fixture();
    let docs = [vec![vec![2, 1, 3], vec![1, 2]]];
    let fit = |limits| readout(&m, &docs, [0.1, 0.1], limits, &|| false, &|_| ());
    let a = fit(LIMITS).unwrap();
    assert_eq!((a.positions, a.ends), (7, 2));
    let stopped = fit(Limits {
        iterations: 1,
        at_limit: AtLimit::Keep,
        ..LIMITS
    })
    .unwrap();
    assert_eq!(
        (stopped.criterion, stopped.iterations),
        (Convergence::Iterations, 1)
    );
    assert!(stopped.loss > a.loss);
    // two sentences: no end, and one lost end, are both refused
    for (seen, targets) in [(vec![1, 2], 0), (vec![1, m.end()], 1)] {
        let want = Refusal::Ends {
            sentences: 2,
            targets,
        };
        assert_eq!(ends(seen.into_iter(), &docs, &m), Err(want));
    }
    assert_eq!(a.parameters, fit(LIMITS).unwrap().parameters);
    assert_eq!(
        fit(Limits {
            iterations: 1,
            ..LIMITS
        })
        .unwrap_err(),
        Refusal::Iterations
    );
    assert_eq!(
        fit(Limits {
            values: 1,
            ..LIMITS
        })
        .unwrap_err(),
        Refusal::Limit
    );
    assert_eq!(
        fit(Limits {
            positions: 6,
            ..LIMITS
        })
        .unwrap_err(),
        Refusal::Limit
    );
    assert_eq!(
        readout(&m, &docs, [0., 0.], LIMITS, &|| true, &|_| ()).unwrap_err(),
        Refusal::Cancelled
    );
    assert!(matches!(
        readout(
            &m,
            &[vec![vec![m.end() as u32]]],
            [0., 0.],
            LIMITS,
            &|| false,
            &|_| ()
        ),
        Err(Refusal::Token { .. })
    ));
    let (fit, base, check, control, positions) = mixture(
        &m,
        mem,
        p,
        &docs,
        &[vec![vec![3, 2]]],
        LIMITS,
        &|| false,
        &|_| (),
    )
    .unwrap();
    assert_eq!(positions, 3);
    assert!(fit.loss < base && check.is_finite() && control.is_finite());
}

#[test]
fn readout_features_match_every_frozen_reference_row_before_push() {
    // The array reference applies only to the N0a base without story memory.
    let (model, _, _) = fixture();
    let docs = [vec![vec![2, 2, 1], vec![3]], vec![vec![1, 2]]];
    let mut expected = Vec::new();
    for doc in &docs {
        for sentence in doc {
            let mut ids: Vec<usize> = sentence.iter().map(|&t| t as usize).collect();
            ids.push(model.end());
            let x = model
                .execute(&ids, &Policy::Threshold, crate::Mode::Inspect)
                .provenance
                .unwrap()
                .x;
            expected.extend(
                ids.into_iter()
                    .zip(x.chunks_exact(model.width()).map(<[f64]>::to_vec)),
            );
        }
    }
    let mut seen = Vec::new();
    walk(
        &model,
        vec![],
        ComposeData::default(),
        &docs,
        (LIMITS, model.width()),
        &|| false,
        |s, t| {
            let tokens = seen_tokens(s);
            if tokens.len() >= 2 {
                assert_ne!(tokens[0], tokens[1]);
            }
            seen.push((t, s.readout_input()?));
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(seen, expected);
}

#[test]
fn convergence_records_the_final_gradient_and_stopping_test() {
    let run = |x, ftol| {
        minimize(
            vec![x],
            Limits { ftol, ..LIMITS },
            1,
            &|| false,
            &|_| (),
            |x| Ok((x[0] * x[0], vec![2. * x[0]])),
        )
        .unwrap()
    };
    let a = run(0., 0.);
    assert_eq!(
        (a.criterion, a.gradient_inf, a.iterations),
        (Convergence::Gtol, 0., 0)
    );
    let b = run(3., 1.);
    assert_eq!(
        (b.criterion, b.gradient_inf, b.iterations),
        (Convergence::Ftol, 4., 1)
    );
}

#[test]
fn a_malformed_gradient_refuses_at_the_first_bad_evaluation() {
    for bad in [1, 2] {
        let calls = std::cell::Cell::new(0);
        let result = minimize(vec![1.], LIMITS, 1, &|| false, &|_| (), |x| {
            calls.set(calls.get() + 1);
            let gradient = if calls.get() == bad {
                vec![]
            } else {
                vec![2. * x[0]]
            };
            Ok((x[0] * x[0], gradient))
        });
        assert!(matches!(result, Err(Refusal::Dimension)));
        assert_eq!(calls.get(), bad);
    }
}

#[test]
fn a_run_out_of_iterations_is_kept_only_on_request_and_other_failures_never_are() {
    let run = |limits, f: fn(f64) -> (f64, f64)| {
        minimize(vec![3.], limits, 1, &|| false, &|_| (), |x| {
            let (loss, g) = f(x[0]);
            Ok((loss, vec![g]))
        })
    };
    let keep = Limits {
        iterations: 1,
        at_limit: AtLimit::Keep,
        ..LIMITS
    };
    let slow = |x: f64| (x.powi(4), 4. * x.powi(3));
    let kept = run(keep, slow).unwrap();
    assert!(!kept.criterion.converged() && kept.iterations == 1);
    assert!(kept.loss < slow(3.).0);
    let fail = Limits {
        at_limit: AtLimit::Fail,
        ..keep
    };
    assert_eq!(run(fail, slow).unwrap_err(), Refusal::Iterations);
    // the gradient points the wrong way, so no step can decrease the loss
    assert_eq!(run(keep, |x| (-x, 1.)).unwrap_err(), Refusal::LineSearch);
    assert_eq!(
        run(keep, |_| (f64::NAN, 1.)).unwrap_err(),
        Refusal::NonFinite
    );
}

#[test]
fn progress_names_every_iterate_and_leaves_the_estimate_unchanged() {
    let (m, _, _) = fixture();
    let docs = [vec![vec![2, 1, 3], vec![1, 2]]];
    let seen = std::cell::RefCell::new(vec![]);
    let fit = |report: &dyn Fn(Progress)| {
        readout(&m, &docs, [0.1, 0.1], LIMITS, &|| false, report).unwrap()
    };
    let watched = fit(&|p| seen.borrow_mut().push(p));
    assert_eq!(watched.parameters, fit(&|_| ()).parameters);
    let seen = seen.into_inner();
    assert_eq!(seen.len(), watched.iterations + 1);
    assert_eq!(
        *seen.last().unwrap(),
        Progress::Iteration {
            iteration: watched.iterations,
            objective: watched.loss,
            gradient_inf: watched.gradient_inf,
            positions: 7,
        }
    );
}

#[test]
fn dependency_brackets() {
    use crate::dependency_panel::{probe, Rows};
    for (id, slope) in [("B4.1", false), ("B4.2", true)] {
        let run = |&(limit, n, target, cut): &(f64, usize, f64, usize)| -> Result<Rows, String> {
            let seen = std::cell::RefCell::new(Vec::new());
            let eval = |x: f64| {
                seen.borrow_mut().push(x.to_bits());
                if slope {
                    x - target
                } else {
                    -(x - target).powi(2)
                }
            };
            let cancel = || seen.borrow().len() >= cut;
            let x = if slope {
                scalar::convex(limit, n, eval, &cancel)
            } else {
                scalar::maximize(limit, n, eval, &cancel)
            };
            Ok((seen.into_inner(), vec![x.ok_or("cancelled")?.to_bits()]))
        };
        let b = (4., 12, 1.25, usize::MAX);
        probe(id, "upper", &b, [0., 4.1, 1.], |x, v| x.0 = v, run);
        probe(id, "iterations", &b, [0, 11, 32], |x, v| x.1 = v, run);
        probe(id, "target", &b, [0., 1.26, 6.], |x, v| x.2 = v, run);
        probe(id, "cancel", &b, [0, 2, 5], |x, v| x.3 = v, run);
    }
}
