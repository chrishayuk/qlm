use crate::{graph::*, pair, search::*, world::*};
use serde::Serialize;
use std::time::Instant;
#[derive(Default, Serialize)]
pub struct Repair {
    pub matched_warm: u128,
    pub matched_ran: usize,
    pub cold_single: u128,
    pub single_ran: usize,
    pub name: String,
    pub initial: String,
    pub winner: String,
    pub changes: Vec<(usize, u8, usize, i64)>,
    pub probed: usize,
    pub nrun: usize,
    pub cold: usize,
    pub checks: usize,
    pub restored: usize,
    pub warm_us: u128,
    pub cold_us: u128,
    pub prep_us: u128,
    pub prep: usize,
    pub elapsed_us: u128,
    pub nodes: u64,
    pub edges: u64,
    pub replay_loss: usize,
    pub new_loss: usize,
    pub harmful: usize,
}
fn choice(c: u8) -> u8 {
    ALPHA.iter().position(|&v| v == c).unwrap() as u8
}
fn read(a: &V, qa: &[(usize, usize)]) -> Vec<usize> {
    qa.iter().map(|&(q, _)| a.map()[q] as usize).collect()
}
fn losses(data: &[[u32; 3]], qa: &[(usize, usize)], res: &[usize], cut: usize) -> [usize; 2] {
    let mut err = [0; 2];
    for (i, (&(_, y), &k)) in qa.iter().zip(res).enumerate() {
        err[usize::from(i >= cut)] += usize::from(k == 0 || data[k][2] != data[y][2]);
    }
    err
}
pub struct Policy<'a> {
    pub mode: &'a str,
    pub rounds: usize,
    pub budget: usize,
    pub repeat: usize,
    pub seed: u64,
    pub parity: usize,
    pub total: usize,
}
pub fn repair(train: &[Case], more: &[Case], s: &str, c: Policy<'_>) -> Repair {
    let start = Instant::now();
    let mut out = Repair {
        name: c.mode.into(),
        initial: s.into(),
        winner: s.into(),
        ..Default::default()
    };
    let mut rng = Rng(c.seed ^ 43979);
    let mut cases = train.to_vec();
    cases.extend_from_slice(more);
    let (input, qa) = pack(&cases);
    let mut f = Fit::default();
    let pairs = if c.mode == "guided" {
        pair::tables(&input, &qa, c.repeat, "pair", c.seed, &mut f)
    } else {
        vec![]
    };
    out.prep = f.prep;
    out.prep_us = start.elapsed().as_micros();
    let cost = |v: &[usize]| pairs.iter().map(|t| t.cost(v)).sum::<i64>();
    let total = |[a, b]: [usize; 2]| if c.mode == "forget" { b } else { a + b };
    let mut code = s.as_bytes().to_vec();
    for _ in 0..c.rounds {
        if out.probed >= c.total {
            break;
        }
        let mut p = Plan::default();
        let ops = atoms().iter().map(|a| p.path(a)).collect::<Vec<_>>();
        let mut choices = vec![];
        let mut trace = vec![];
        let mut prev = p.path("I");
        for &ch in &code {
            let n = p.add("number", choice(ch), &[]);
            let mut options = vec![n];
            options.extend(&ops);
            let step = p.add("choose", 0, &options);
            prev = p.add("compose", 0, &[prev, step]);
            trace.push(prev);
            choices.push(n);
        }
        let mut edits = vec![];
        for (i, &x) in code.iter().enumerate() {
            for &a in ALPHA {
                if a != x {
                    edits.push((i, a));
                }
            }
        }
        rng.shuffle(&mut edits);
        let mut picked = None;
        out.nodes += p.n;
        out.edges += p.edges;
        p.run(input.clone(), c.repeat, |g, sess| {
            let data = input.data();
            let base = trace
                .iter()
                .map(|&j| read(sess.value(0, j).unwrap(), &qa))
                .collect::<Vec<_>>();
            let loss = losses(data, &qa, base.last().unwrap(), train.len());
            let mut best = (total(loss), base.iter().map(|v| cost(v)).sum::<i64>());
            if best.0 == 0 {
                return;
            }
            if c.mode == "fault" {
                let first = (0..qa.len())
                    .map(|k| base.iter().position(|v| v[k] == 0).unwrap_or(trace.len()))
                    .collect::<Vec<_>>();
                edits.sort_by_key(|&(i, _)| first.iter().map(|&j| i.abs_diff(j)).sum::<usize>());
            }
            let original = sess.value(0, prev).unwrap().clone();
            let provenance = sess.provenance(0, prev);
            for &(i, a) in edits.iter().take(c.budget.min(c.total - out.probed)) {
                let val = V::Map(vec![choice(a) as u32]);
                let now = Instant::now();
                let (after, dist, ran, identity) = sess.probe(|probe| {
                    let t = probe
                        .intervene(g, 0, choices[i], Some(val.clone()))
                        .unwrap();
                    let end = probe.value(0, prev).unwrap().clone();
                    let dist = if pairs.is_empty() {
                        0
                    } else {
                        trace
                            .iter()
                            .map(|&k| cost(&read(probe.value(0, k).unwrap(), &qa)))
                            .sum()
                    };
                    (end, dist, t.ran(), probe.provenance(0, prev))
                });
                let elapsed = now.elapsed().as_nanos();
                out.warm_us += elapsed / 1000;
                out.nrun += ran;
                out.probed += 1;
                assert_eq!(sess.value(0, prev), Some(&original));
                assert_eq!(sess.provenance(0, prev), provenance);
                out.restored += 1;
                if out.checks < c.parity {
                    out.matched_warm += elapsed;
                    out.matched_ran += ran;
                    let now = Instant::now();
                    let mut reset = knotrail::compute::Session::new(
                        Kernel(c.repeat),
                        g,
                        knotrail::compute::Limits {
                            operations: p.n as usize + 1,
                            workers: 1,
                            remembered: 0,
                        },
                    )
                    .unwrap();
                    let trial = reset
                        .observe(g, [(INPUT, input.clone()), (choices[i], val.clone())])
                        .unwrap();
                    let fresh = reset.value(0, prev).unwrap().clone();
                    let fresh_dist = if pairs.is_empty() {
                        0
                    } else {
                        trace
                            .iter()
                            .map(|&k| cost(&read(reset.value(0, k).unwrap(), &qa)))
                            .sum()
                    };
                    out.cold_single += now.elapsed().as_nanos();
                    out.single_ran += trial.ran();
                    assert_eq!(fresh, after);
                    assert_eq!(fresh_dist, dist);
                    let now = Instant::now();
                    // Re-execute the identical intervened graph from a fresh session.
                    // A fresh observe alone lacks the override. Count both phases.
                    let mut cold = knotrail::compute::Session::new(
                        Kernel(c.repeat),
                        g,
                        knotrail::compute::Limits {
                            operations: p.n as usize + 1,
                            workers: 1,
                            remembered: 0,
                        },
                    )
                    .unwrap();
                    let init = cold.observe(g, [(INPUT, input.clone())]).unwrap();
                    let t = cold.intervene(g, 0, choices[i], Some(val)).unwrap();
                    assert_eq!(cold.value(0, prev), Some(&after));
                    assert_eq!(cold.provenance(0, prev), identity);
                    out.cold += init.ran() + t.ran();
                    out.cold_us += now.elapsed().as_micros();
                    out.checks += 1;
                }
                let updated = losses(data, &qa, &read(&after, &qa), train.len());
                out.harmful += usize::from(updated[0] > loss[0]);
                let key = (total(updated), dist);
                if key < best || (c.mode == "plateau" && picked.is_none() && key == best) {
                    best = key;
                    picked = Some((i, a, key.0, key.1));
                }
            }
        });
        if let Some(edit) = picked {
            code[edit.0] = edit.1;
            out.changes.push(edit)
        } else {
            break;
        }
    }
    out.winner = String::from_utf8(code).unwrap();
    out.elapsed_us = start.elapsed().as_micros();
    let old = score(train, &out.winner, c.repeat);
    let new = score(more, &out.winner, c.repeat);
    out.replay_loss = old.n - old.right;
    out.new_loss = new.n - new.right;
    out
}
