use super::*;

#[test]
fn nonneg_fit_keeps_weights_non_negative_and_improves() {
    let reg = Registry::default();
    let mut positions = Vec::new();
    for i in 0..60u32 {
        let y = i % 3;
        let good: Vec<f64> = (0..3).map(|t| if t == y { -0.2 } else { -2.0 }).collect();
        let bad: Vec<f64> = (0..3).map(|t| if t == y { -2.0 } else { -0.2 }).collect();
        positions.push(Position {
            feats: vec![
                Feature {
                    dense: Some(good),
                    ..Default::default()
                },
                Feature {
                    dense: Some(bad),
                    ..Default::default()
                },
            ],
            y,
            bucket: 0,
        });
    }
    let d = Dataset {
        v1: 3,
        reg,
        positions,
    };
    let cancel = AtomicBool::new(false);
    let (wu, _) = d.fit_bucket(0, &[0.5, 0.5], &FitOptions::default(), &cancel, |_| {});
    let (wn, _) = d.fit_bucket(
        0,
        &[0.5, 0.5],
        &FitOptions {
            nonneg: true,
            ..FitOptions::default()
        },
        &cancel,
        |_| {},
    );
    assert!(
        wu[1] < 0.0,
        "the unconstrained fit uses a negative weight: {wu:?}"
    );
    assert!(wn.iter().all(|&x| x >= 0.0), "{wn:?}");
    assert!(d.stats(&wn, Some(0), 64).ll >= d.stats(&[0.5, 0.5], Some(0), 64).ll);
    assert!(d.stats(&wu, Some(0), 64).ll >= d.stats(&wn, Some(0), 64).ll - 1e-9);
    let (_, logn) = d.fit_bucket(
        0,
        &[0.5, 0.5],
        &FitOptions {
            nonneg: true,
            max_iters: 200,
            ..FitOptions::default()
        },
        &cancel,
        |_| {},
    );
    assert!(
        logn.last().unwrap().kkt < 1e-6,
        "the constrained fit converges on KKT: {:?}",
        logn.last()
    );
}

/// Binary rows with the second logit fixed to zero. The recorded values
/// come from Dataset::fit_bucket at 345a495e, before sharing the search.
fn trace(
    rows: &[[f64; 2]],
    init: [f64; 2],
    nonneg: bool,
    n: usize,
    cut: usize,
) -> (Vec<u64>, Vec<[u64; 4]>) {
    let d = Dataset {
        v1: 2,
        reg: Registry::default(),
        positions: rows
            .iter()
            .map(|row| Position {
                feats: row
                    .iter()
                    .map(|&v| Feature {
                        dense: Some(vec![v, 0.]),
                        ..Default::default()
                    })
                    .collect(),
                y: 0,
                bucket: 0,
            })
            .collect(),
    };
    let flag = AtomicBool::new(cut == 0);
    let mut events = Vec::new();
    let bits = |p: &Iteration| [p.ll_per_position, p.grad_norm, p.kkt, p.step].map(f64::to_bits);
    let (w, log) = d.fit_bucket(
        0,
        &init,
        &FitOptions {
            max_iters: n,
            nonneg,
            ..Default::default()
        },
        &flag,
        |p| {
            assert_eq!((p.bucket, p.iteration), (0, events.len() + 1));
            events.push(bits(p));
            if p.iteration == cut {
                flag.store(true, Ordering::Relaxed);
            }
        },
    );
    assert_eq!(events, log.iter().map(bits).collect::<Vec<_>>());
    (w.into_iter().map(f64::to_bits).collect(), events)
}

#[test]
fn decoder_backtracking_exhaustion_and_cancellation_match_main() {
    let run = |n, cut| trace(&[[1., 0.], [1., 0.], [-1., 0.]], [8., 0.], false, n, cut);
    let first = [
        13827487909085962495,
        4592239797136258915,
        4592239797136258915,
        4575657221408423936,
    ];
    let second = [
        13827280819260583465,
        4571471140813457323,
        4571471140813457323,
        4607182418800017408,
    ];
    assert_eq!(run(5, 0), (vec![8f64.to_bits(), 0], vec![]));
    assert_eq!(run(5, 1), (vec![4598081654458024320, 0], vec![first]));
    assert_eq!(
        run(2, usize::MAX),
        (vec![4604249566812836426, 0], vec![first, second])
    );
}

#[test]
fn decoder_projected_fallback_and_stall_match_main() {
    assert_eq!(
        trace(&[[-5., -5.], [4., 5.]], [1., 1.], true, 1, usize::MAX),
        (
            vec![0, 4537906205121478656],
            vec![[
                13827790571185365728,
                4598177720644664452,
                4549823414624272384,
                13819746855146200266
            ]]
        )
    );
    assert_eq!(
        trace(&[[-1., 0.]], [0., 0.], true, 3, usize::MAX),
        (
            vec![0, 0],
            vec![[13827790571168217583, 4602678819172646912, 0, 0]]
        )
    );
}

/// With a saturated majority logit the fifteenth trial still worsens
/// likelihood. Pin the unconstrained reference's acceptance, including
/// callbacks and cancellation immediately after that step (345a495e).
#[test]
fn decoder_last_damped_trial_matches_main_even_when_likelihood_falls() {
    let run = |iters, cut| {
        trace(
            &[[1., 0.], [1., 0.], [-1., 0.]],
            [25., 0.],
            false,
            iters,
            cut,
        )
    };
    let step = [
        13850826773879684503,
        4604180019048437075,
        4604180019048437075,
        4544132024016830464,
    ];
    let actual = run(1, usize::MAX);
    assert_eq!(actual, (vec![13853639993671360049, 0], vec![step]));
    assert_eq!(f64::from_bits(actual.1[0][3]), 1. / 16384.);
    assert!(f64::from_bits(actual.1[0][0]) < -25. / 3. - 1e-6);
    assert_eq!(run(3, 1), actual);
}
