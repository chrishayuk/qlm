#[test]
fn batch_capture() {
    use sha2::{Digest, Sha256};
    fn update(h: &mut Sha256, xs: &[f64]) {
        h.update(xs.len().to_le_bytes());
        for x in xs {
            h.update(x.to_bits().to_le_bytes());
        }
    }
    let mut groups = models();
    groups.push(("context".into(), context_model()));
    for name in ["bc", "fr"] {
        groups.push((
            name.into(),
            Model::load(&format!("{}/{}", std::env::var("QLM_HOME").unwrap(), name)).unwrap(),
        ));
    }
    for memory in [false, true] {
        for seed in 1..=4 {
            groups.push((
                format!("initial-{memory}-{seed}"),
                bench_data::model(Sizes::SMALL, memory, seed),
            ));
        }
    }
    for (name, m) in groups {
        let first = name.starts_with("initial-");
        let samples = if first {
            (0..12)
                .map(|k| bench_data::sentence(24, m.v, 40 + k))
                .collect()
        } else {
            sentences(m.v)
        };
        let mut h = Sha256::new();
        let mut rows = 0;
        for seq in samples {
            let mut arms = vec![m.routes(&seq, &Policy::Threshold)];
            if !first {
                arms.push(m.routes(&seq, &matched(&m)));
            }
            let t = if first { 7 } else { 3 };
            for j in [START_NODE, if first { 5 } else { 0 }, t - 1] {
                let mut routes = arms[0].clone();
                routes[t] = vec![Slot {
                    node: j,
                    weight: 0.75,
                }];
                arms.push(routes);
            }
            for route in arms {
                let p = Policy::Explicit(route);
                let a = m.run(&seq, &p);
                let fast = m.execute(&seq, &p, Mode::Fast);
                let inspect = m.execute(&seq, &p, Mode::Inspect);
                assert_eq!(bits(&fast.logp), bits(&a.logp));
                assert_eq!(bits(&inspect.logp), bits(&a.logp));
                for r in &a.routes {
                    h.update(r.len().to_le_bytes());
                    for x in r {
                        h.update(x.node.to_le_bytes());
                        h.update(x.weight.to_bits().to_le_bytes());
                    }
                }
                for row in a.r.iter().chain(&a.f) {
                    update(&mut h, row);
                }
                for row in [&a.x, &a.z, &a.logp, &a.lse] {
                    update(&mut h, row);
                }
                h.update(format!("{:?}", a.act));
                h.update(format!("{:?}", m.evaluate(std::slice::from_ref(&seq), &p)));
                rows += seq.len();
            }
        }
        eprintln!("CAPTURE {name} {rows} {:x}", h.finalize());
    }
}
