use super::*;
#[derive(Default, Serialize)]
pub(super) struct Edit {
    t: usize,
    sham: bool,
    ran: [usize; 2],
    ns: [u128; 2],
    cold_ns: u128,
    flips: usize,
    exact: usize,
    preserved: usize,
    joint: usize,
    updated: usize,
    undo: usize,
}
pub(super) fn audit(xs: &[Trial], r: &Rule, cfg: &Config) -> Vec<Edit> {
    let h = cfg.length;
    let (obs, qa) = input(xs);
    let mut edits = vec![];
    for t in [0, h / 2, h - 1] {
        for sham in [false, true] {
            let mut meta = Edit {
                t,
                sham,
                ..Default::default()
            };
            let actions = &xs[0].order;
            let (a, b) = match (sham, cfg.family.as_str()) {
                (true, "cycle") => (actions[3], actions[1]),
                (true, _) => (actions[2], actions[3]),
                (false, _) => (actions[0], actions[3]),
            };
            let mut expected = vec![];
            for (x, &(q, y)) in xs.iter().zip(&qa) {
                let alt = simulate(
                    &x.input.rows,
                    &x.order,
                    &cfg.family,
                    cfg.seed % 2 == 1,
                    Some((t, a, b)),
                );
                let j = alt.input.gold + q;
                if sham {
                    assert_eq!(j, y)
                }
                meta.flips += usize::from(obs.data()[j][2] != obs.data()[y][2]);
                expected.push(j)
            }
            let changed = compile_with(h, std::slice::from_ref(r), true, false, Some((t, a, b)));
            let now = Instant::now();
            let cold = changed.p.run(obs.clone(), cfg.bound, |_, s| {
                s.value(0, changed.ends[0]).unwrap().clone()
            });
            meta.cold_ns = now.elapsed().as_nanos();
            for (k, balanced) in [false, true].into_iter().enumerate() {
                let f = compile(h, std::slice::from_ref(r), balanced, false);
                let end = f.ends[0];
                f.p.run(obs.clone(), cfg.bound, |g, sess| {
                    let saved = sess.value(0, end).unwrap().clone();
                    let why = sess.provenance(0, end);
                    let target = sess.value(0, f.fields[t][b + 1]).unwrap().clone();
                    let now = Instant::now();
                    let (ran, out) = sess.probe(|p| {
                        let trace = p.intervene(g, 0, f.fields[t][a + 1], Some(target)).unwrap();
                        (trace.ran(), p.value(0, end).unwrap().clone())
                    });
                    meta.ns[k] = now.elapsed().as_nanos();
                    meta.ran[k] = ran;
                    assert_eq!(out, cold);
                    assert_eq!(sess.value(0, end), Some(&saved));
                    assert_eq!(sess.provenance(0, end), why);
                    meta.undo += 1;
                    if k == 0 {
                        let data = obs.data();
                        for (&(q, y), &e) in qa.iter().zip(&expected) {
                            let old = saved.map()[q] as usize;
                            let new = out.map()[q] as usize;
                            let affected = data[y][2] != data[e][2];
                            meta.joint += usize::from(affected && old == y && new == e);
                            meta.updated += usize::from(old != new);
                            meta.exact += usize::from(new == e);
                            meta.preserved += usize::from(!affected && old == new);
                        }
                    }
                });
            }
            edits.push(meta)
        }
    }
    edits
}
