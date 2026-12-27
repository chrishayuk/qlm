#[test]
fn batch_capture_refusal() {
    let mut groups = models();
    groups.push(("context".into(), context_model()));
    let mut rejected = 0;
    for (_, m) in groups {
        for seq in sentences(m.v) {
            let mut arms = vec![
                m.routes(&seq, &Policy::Threshold),
                m.routes(&seq, &matched(&m)),
            ];
            for node in [START_NODE, 0, 2] {
                let mut row = arms[0].clone();
                row[3] = vec![Slot { node, weight: 0.75 }];
                arms.push(row);
            }
            for mut rows in arms {
                let baseline = m.try_run(&seq, &Policy::Explicit(rows.clone())).unwrap();
                for t in 0..seq.len() {
                    let original = std::mem::take(&mut rows[t]);
                    for node in [t, t + 1] {
                        rows[t] = vec![Slot { node, weight: 0.75 }];
                        let err = m
                            .try_run(&seq, &Policy::Explicit(rows.clone()))
                            .err()
                            .expect("noncausal slot admitted");
                        assert!(err.contains(&format!("position {t} reads node {node} outside")));
                        rejected += 1;
                    }
                    rows[t] = original;
                }
                let replay = m.try_run(&seq, &Policy::Explicit(rows)).unwrap();
                assert_eq!(bits(&baseline.z), bits(&replay.z));
            }
        }
    }
    assert_eq!(rejected, 6750);
    eprintln!("REFUSED {rejected}");
}
