use super::*;
#[path = "panel.rs"]
mod panel;
use panel::{bits, probe, Rows};

#[test]
fn dependency_composed_distribution() {
    let m = model();
    let source = full(&m);
    let v = source.vocab().unwrap();
    let mut input = doc(&m, 9);
    for word in ["cab", "ab", "cab"] {
        input.extend(v.spell(word).unwrap());
    }
    input.push(m.end() as u32);
    let run = |(cfg, data): &(ComposeConfig, ComposeData)| -> Result<Rows, String> {
        let c = Composition::new(cfg.clone(), data.clone(), m.v1())?;
        let mut s = c.session(m.clone(), Policy::Threshold, 200)?;
        let mut rows = vec![];
        let mut observed = vec![];
        for &t in &input {
            rows.extend(bits(&s.next_log_probs()?));
            observed.push(s.push(t)?.to_bits());
        }
        Ok((observed, rows))
    };
    let b = (source.config().clone(), source.data().clone());
    let exact = "B1.3,B2.1";
    for (field, values) in [
        ("k_base", [0., 0.71, 1.5]),
        ("w", [0., 0.31, 0.8]),
        ("floor", [0., 1e-29, 0.02]),
    ] {
        probe(
            exact,
            field,
            &b,
            values,
            |x, v| {
                let StageConfig::Exact(e) = &mut x.0.stages[0] else {
                    unreachable!()
                };
                match field {
                    "k_base" => e.k_base = v,
                    "w" => e.w = v,
                    _ => e.floor = v,
                }
            },
            run,
        );
    }
    probe(
        exact,
        "prefix",
        &b,
        [vec![], vec![5], vec![3, 6]],
        |x, v| {
            let StageConfig::Exact(e) = &mut x.0.stages[0] else {
                unreachable!()
            };
            e.prefix = v;
        },
        run,
    );
    for field in ["g_new", "g_old", "after_segments"] {
        probe(
            "B2.2",
            field,
            &b,
            [0, 2, 5],
            |x, v| {
                let StageConfig::Evidence(e) = &mut x.0.stages[1] else {
                    unreachable!()
                };
                match field {
                    "g_new" => e.g_new = -(v as f64),
                    "g_old" => e.g_old = v as f64 / 6.,
                    _ => e.after_segments = v,
                }
            },
            run,
        );
    }
    probe(
        "B2.2",
        "mask",
        &b,
        [0, 1, 2],
        |x, v| {
            let a = Arc::make_mut(x.1.evidence_mask.as_mut().unwrap());
            match v {
                0 => a.fill(false),
                1 => a[5] = !a[5],
                _ => a.reverse(),
            }
        },
        run,
    );
    for (field, values) in [
        ("lam", [0., 0.89, 0.25]),
        ("half", [0., 1e8, 1.]),
        ("beta", [0., 5.1, 1.]),
        ("max_len", [0., 5., 2.]),
    ] {
        probe(
            "B2.3",
            field,
            &b,
            values,
            |x, v| {
                let p = &mut x.0.spell.as_mut().unwrap().params;
                match field {
                    "lam" => p.lam = v,
                    "half" => p.half = v,
                    "beta" => p.beta = v,
                    _ => p.max_len = v as usize,
                }
            },
            run,
        );
    }
    probe(
        "B5.7",
        "distribution_stages",
        &b,
        [0, 1, 2],
        |x, v| match v {
            0 => x.0.stages.clear(),
            1 => {
                x.0.stages.pop();
            }
            _ => x.0.stages.reverse(),
        },
        run,
    );
}
