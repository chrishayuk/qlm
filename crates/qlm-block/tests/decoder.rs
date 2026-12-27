//! Hidden-dependency probes of the signed decoder's fit (`qlm_wgraph::decoder`, register entry B4.5) and its
//! chunked reduction. They live here because the probe panel is this crate's.
#[path = "dependencies/panel.rs"]
mod dependency_panel;

#[test]
fn dependency_decoder() {
    use dependency_panel::{bits, probe, Rows};
    use qlm_wgraph::decoder::{Dataset, Feature, FitOptions, Position, Registry};
    use std::sync::atomic::{AtomicBool, Ordering};
    let run = |(o, init, cut): &(FitOptions, f64, usize)| -> Result<Rows, String> {
        let d = Dataset {
            v1: 2,
            reg: Registry::default(),
            positions: [1., 1., -1.]
                .into_iter()
                .map(|v| Position {
                    feats: vec![Feature {
                        dense: Some(vec![v, 0.]),
                        ..Default::default()
                    }],
                    y: 0,
                    bucket: 0,
                })
                .collect(),
        };
        let cancel = AtomicBool::new(*cut == 0);
        let (w, log) = d.fit_bucket(0, &[*init], o, &cancel, |p| {
            if p.iteration == *cut {
                cancel.store(true, Ordering::Relaxed)
            }
        });
        Ok((
            log.iter()
                .flat_map(|p| [p.ll_per_position, p.grad_norm, p.kkt, p.step].map(f64::to_bits))
                .collect(),
            bits(&w),
        ))
    };
    let b = (
        FitOptions {
            max_iters: 5,
            l2: 0.1,
            ..Default::default()
        },
        8.,
        usize::MAX,
    );
    probe("B4.5", "init", &b, [0., 8.1, -1.], |x, v| x.1 = v, run);
    probe("B4.5", "cancel", &b, [0, 1, 2], |x, v| x.2 = v, run);
    probe(
        "B4.5",
        "max_iters",
        &b,
        [0, 4, 1],
        |x, v| x.0.max_iters = v,
        run,
    );
    probe("B4.5", "l2", &b, [0., 0.11, 2.], |x, v| x.0.l2 = v, run);
    probe("B4.5", "tol", &b, [0., 1e-6, 1.], |x, v| x.0.tol = v, run);
    probe(
        "B4.5",
        "grad_tol",
        &b,
        [0., 1e-6, 1.],
        |x, v| x.0.grad_tol = v,
        run,
    );
    probe("B4.5", "chunk", &b, [1, 2, 3], |x, v| x.0.chunk = v, run);
    let mut constrained = b;
    constrained.0.nonneg = true;
    probe(
        "B4.5",
        "kkt_tol",
        &constrained,
        [0., 1e-6, 1.],
        |x, v| x.0.kkt_tol = v,
        run,
    );
}

#[test]
fn decoder_chunk_boundaries_are_part_of_exact_replay() {
    use qlm_wgraph::decoder::{Dataset, Feature, FitOptions, Position, Registry};
    use std::sync::atomic::AtomicBool;
    // At weight zero the four gradients are 2^54, 1, -2^54, 1.
    // The second unit survives a left fold and disappears in paired sums.
    let large = 2f64.powi(55);
    let d = Dataset {
        v1: 2,
        reg: Registry::default(),
        positions: [large, 2., -large, 2.]
            .into_iter()
            .map(|x| Position {
                feats: vec![Feature {
                    dense: Some(vec![x, 0.]),
                    ..Default::default()
                }],
                y: 0,
                bucket: 0,
            })
            .collect(),
    };
    let run = |chunk| {
        let st = d.stats(&[0.], Some(0), chunk);
        let o = FitOptions {
            chunk,
            max_iters: 1,
            ..Default::default()
        };
        let (w, _) = d.fit_bucket(0, &[0.], &o, &AtomicBool::new(false), |_| {});
        (st.grad[0], w[0].to_bits())
    };
    let left = run(1);
    let paired = run(2);
    assert_eq!((left.0, paired.0), (1., 0.));
    assert_ne!(left.1, paired.1);
    assert_eq!(left, run(4));
    assert_eq!(left, run(1));
}
