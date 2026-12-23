#[test]
fn delivery_link_dependence() {
    use crate::occurrence::{Change, Policy, Read, Rule, WEIGHTS};
    let rules = Read {
        text: crate::spell::SENTENCES_1.into(),
        weights: WEIGHTS,
        version: 1,
        policy: Policy {
            rules: vec![Rule {
                address: 0,
                weight: 1,
                when: None,
            }],
            veto: None,
        },
        max_tokens: 16,
        max_paths: 64,
        width: WIDTH,
    };
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..4 {
                if a == b || a == c || b == c {
                    continue;
                }
                let d = document(&[a, b, c, a]);
                let mut g = d.graph_mut();
                let t = g.token_sequence().unwrap();
                let rel = g.types.id("occurrence.forward.1");
                for pair in t.windows(2) {
                    g.add_edge(pair[0], rel, pair[1], 1.).unwrap();
                }
                let mut reuse = runs(2);
                reuse.paths[0].weight = 1.;
                let observe = |g: &Graph| {
                    let mut links = Vec::new();
                    let rr = rules
                        .predict(g, &base(), |w| links.push((w.source, w.destination)))
                        .unwrap();
                    let (rp, ev) = reuse.evidence(g, &base()).unwrap();
                    (bits(&rr), links, bits(&rp), ev)
                };
                let control = observe(&g);
                assert_eq!(control.1, [(t[0], t[1])]);
                for (src, from, to) in [(0, 1, 2), (1, 2, 3)] {
                    let edit = |i, j| Change {
                        source: t[src],
                        old: Some(t[i]),
                        new: Some(t[j]),
                    };
                    rules.edit(&mut g, 1, &[edit(from, to)]).unwrap();
                    let changed = observe(&g);
                    assert_eq!(changed.2, control.2);
                    assert_eq!(changed.3, control.3);
                    if src == 0 {
                        assert_eq!(changed.1, [(t[0], t[2])]);
                        assert!(
                            f64::from_bits(changed.0[b as usize])
                                < f64::from_bits(control.0[b as usize])
                        );
                        assert!(
                            f64::from_bits(changed.0[c as usize])
                                > f64::from_bits(control.0[c as usize])
                        );
                    } else {
                        assert_eq!(changed, control);
                    }
                    rules.edit(&mut g, 1, &[edit(to, from)]).unwrap();
                    assert_eq!(observe(&g), control);
                }
                println!("RULES {a} {b} {c} ok");
            }
        }
    }
}
