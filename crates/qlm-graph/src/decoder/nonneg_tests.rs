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
