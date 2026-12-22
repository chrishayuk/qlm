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
                println!("B4 {kind:?} {odds} {slope} {trace:?}");
            }
        }
    }
}
