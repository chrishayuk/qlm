use super::*;

fn toy() -> Dataset {
    // 2 features over 5 tokens: a structured one (cst + base + overrides) and a dense one
    let reg = Registry {
        bases: vec![vec![-1.0, -2.0, -1.5, -3.0, -0.5]],
        maps: vec![vec![0, 1, 0, 1, 2]],
    };
    let mut positions = Vec::new();
    for i in 0..40u32 {
        let f1 = Feature {
            cst: -0.2,
            base: Some(0),
            map: Some(0),
            table: vec![0.1, -0.3, 0.2],
            dense: None,
            overrides: vec![(i % 5, -0.05)],
        };
        let f2 = Feature {
            dense: Some(
                (0..5)
                    .map(|y| -((y as f64 - (i % 3) as f64).abs()) - 0.5)
                    .collect(),
            ),
            ..Default::default()
        };
        positions.push(Position {
            feats: vec![f1, f2],
            y: (i * 7) % 5,
            bucket: (i % 2) as usize,
        });
    }
    Dataset {
        v1: 5,
        reg,
        positions,
    }
}

#[test]
fn structured_fill_matches_value() {
    let d = toy();
    let mut row = vec![0.0; 5];
    for p in &d.positions {
        for f in &p.feats {
            f.fill(&d.reg, &mut row);
            for y in 0..5u32 {
                assert_eq!(row[y as usize], f.value(&d.reg, y));
            }
        }
    }
}

#[test]
fn gradient_matches_finite_differences_and_fit_improves() {
    let d = toy();
    let w = vec![0.7, 0.4];
    let st = d.stats(&w, None, 7);
    for k in 0..2 {
        let mut wp = w.clone();
        wp[k] += 1e-6;
        let fd = (d.stats(&wp, None, 7).ll - st.ll) / 1e-6;
        assert!(
            (fd - st.grad[k]).abs() < 1e-4,
            "gradient {k}: {fd} vs {}",
            st.grad[k]
        );
    }
    // deterministic regardless of thread scheduling; chunking only regroups sums
    let st2 = d.stats(&w, None, 7);
    assert_eq!(st.ll, st2.ll);
    let (w1, log) = d.fit_bucket(
        0,
        &[0.5, 0.5],
        &FitOptions::default(),
        &AtomicBool::new(false),
        |_| {},
    );
    assert!(!log.is_empty());
    let before = d.stats(&[0.5, 0.5], Some(0), 64).ll;
    let after = d.stats(&w1, Some(0), 64).ll;
    assert!(after >= before);
    let p = Dataset::distribution(&d.reg, 5, &d.positions[0].feats, &w1);
    assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
}

#[test]
fn positions_without_one_feature_per_weight_are_refused() {
    let mut d = toy();
    d.positions[3].feats.pop();
    assert_eq!(d.positions[3].bucket, 1);
    assert!(d.check_width(2, None).unwrap_err().contains("1 features"));
    assert!(d.check_width(2, Some(1)).is_err() && d.check_width(2, Some(0)).is_ok());
    assert!(d.check_width(1, Some(0)).is_err());
    // it used to score the position with the previous one's second feature
    let r = std::panic::catch_unwind(|| d.stats(&[0.5, 0.5], None, 64).ll);
    assert!(r.is_err());
}
