#[test]
fn delivery_loss() {
    for (kind, hit, target) in [
        (Kind::Earlier, Some(0), 0.1_f64),
        (Kind::SameSentence, Some(1), 0.2),
        (Kind::First, None, 0.4),
        (Kind::Unknown, None, 0.2),
        (Kind::End, None, 0.1),
    ] {
        for odds in [-40., -1., 0., 1., 40.] {
            for slope in [-1., 0., 1.] {
                let w = Weights {
                    gate: vec![odds],
                    words: vec![slope],
                };
                let p = Position {
                    document: 0,
                    kind,
                    target: target.ln(),
                    hit,
                    candidates: vec![
                        Choice {
                            base: 0.1,
                            values: vec![1.],
                        },
                        Choice {
                            base: 0.2,
                            values: vec![-0.75],
                        },
                    ],
                    distinct_words: 2,
                    gate: Some(vec![1.]),
                    branches: Branches::delivery_fixture(),
                };
                let mut trace = vec![p.reuse(&w).to_bits(), p.log_prob(&w).to_bits()];
                for (step, x) in [(Step::Gate, &w.gate), (Step::Words, &w.words)] {
                    let mut grad = [0.];
                    let loss = p.credit(step, x, &mut grad);
                    trace.extend([loss.to_bits(), grad[0].to_bits()]);
                }
                if matches!(kind, Kind::End | Kind::Unknown) {
                    assert_eq!(trace[1], target.ln().to_bits());
                    assert_eq!(&trace[2..], &[0; 4]);
                }
                // Independent closed form for this fixture. Gate odds split
                // 0.7 available mass. The other 0.3 is protected.
                let check = |i: usize, want: f64| {
                    let got = f64::from_bits(trace[i]);
                    assert!((got - want).abs() < 1e-13, "{kind:?} {i}: {got} vs {want}");
                };
                let used = 1.0 / (1.0 + (-odds).exp());
                check(0, 0.7 * used);
                if !matches!(kind, Kind::End | Kind::Unknown) {
                    let gate_loss = if hit.is_some() {
                        (-odds).exp().ln_1p()
                    } else {
                        odds.exp().ln_1p()
                    };
                    check(2, gate_loss);
                    check(3, used - if hit.is_some() { 1.0 } else { 0.0 });
                    let (word_loss, gradient) = match hit {
                        Some(i) => {
                            let a = 0.1 * slope.exp();
                            let b = 0.2 * (-0.75 * slope).exp();
                            let loss = -([a, b][i] / (a + b)).ln();
                            let grad = 1.75 * (a / (a + b) - if i == 0 { 1.0 } else { 0.0 });
                            (loss, grad)
                        }
                        None => (0.0, 0.0),
                    };
                    check(4, word_loss);
                    check(5, gradient);
                    check(1, 0.7_f64.ln() - gate_loss - word_loss);
                }
                println!("B4 {kind:?} {odds} {slope} {trace:?}");
            }
        }
    }
}
