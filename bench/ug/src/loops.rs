use crate::{graph::*, search::*, world::*};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::time::Instant;

// Independent data producer. Record chronology is a shuffled interleaving of
// timelines. Each old key occurrence points into a separate valid tail.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub delta: i32,
    pub earlier: bool,
    pub variable: bool,
    pub collision: bool,
    pub distract: usize,
    pub versions: usize,
}
pub struct Fork {
    pub case: Case,
    pub other: usize,
    pub alternate: usize,
}
pub fn fork(rng: &mut Rng, h: usize, s: Shape) -> Fork {
    let mut v = Vec::new();
    let mut make = |rng: &mut Rng| loop {
        let x = 50000 + rng.pick(1_000_000_000) as u32;
        if !v.contains(&x) {
            v.push(x);
            return x;
        }
    };
    let paths = (0..s.versions)
        .map(|_| (0..=h).map(|_| make(rng)).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let key = paths[0][0];
    let mut records = vec![];
    let gap = s.delta.unsigned_abs() as usize;
    for (b, path) in paths.iter().enumerate() {
        for i in 0..h {
            let mut row = vec![];
            if s.variable {
                for _ in 0..rng.pick(3) {
                    row.push(make(rng))
                }
            }
            let x = row.len();
            row.push(if i == 0 { key } else { path[i] });
            for _ in 1..gap {
                row.push(make(rng))
            }
            let y = row.len();
            row.push(path[i + 1]);
            for _ in 0..1 + rng.pick(3) {
                row.push(make(rng))
            }
            records.push((row, x, y, b, i));
        }
    }
    for i in 0..s.distract {
        let mut row = (0..(2 * gap + 4)).map(|_| make(rng)).collect::<Vec<_>>();
        if s.collision && i == 0 {
            row[gap + 1] = paths[0][h];
        }
        records.push((row, 0, gap, usize::MAX, i));
    }
    rng.shuffle(&mut records);
    let forks = records
        .iter()
        .enumerate()
        .filter_map(|(i, r)| (r.3 != usize::MAX && r.4 == 0).then_some(i))
        .collect::<Vec<_>>();
    let i = records.iter().position(|x| x.3 == 0 && x.4 == 0).unwrap();
    let active = if s.earlier {
        forks[0]
    } else {
        *forks.last().unwrap()
    };
    records.swap(i, active);
    let mut rows = vec![vec![key]];
    let mut pos = 1;
    let mut other = 0;
    let mut alternate = 0;
    let mut via = vec![0; 2 * h];
    for (mut r, mut x, mut y, b, i) in records {
        if s.delta < 0 {
            r.reverse();
            x = r.len() - 1 - x;
            y = r.len() - 1 - y;
        }
        if b == 0 {
            via[2 * i] = pos + x;
            via[2 * i + 1] = pos + y;
        }
        if b == 1 && i == 0 {
            other = pos + x
        }
        if b == 1 && i == h - 1 {
            alternate = pos + y
        }
        pos += r.len();
        rows.push(r);
    }
    Fork {
        case: Case {
            rows,
            gold: via[2 * h - 1],
            via,
        },
        other,
        alternate,
    }
}
#[derive(Serialize, Deserialize, Debug, Default)]
pub struct Learnt {
    pub raw: String,
    pub fixed: String,
    pub guarded: String,
    pub examined: usize,
    pub nodes: u64,
    pub edges: u64,
    pub us: u128,
    pub ties: Vec<String>,
    pub errors: [usize; 3],
}
fn rank(
    inp: &V,
    qa: &[(usize, usize)],
    candidates: &[String],
    bound: usize,
    out: &mut Learnt,
) -> Vec<(usize, usize, String)> {
    let mut result = vec![];
    for chunk in candidates.chunks(256) {
        let mut p = Plan::default();
        let ids = chunk.iter().map(|s| p.path(s)).collect::<Vec<_>>();
        p.run(inp.clone(), bound, |_, sess| {
            let data = sess.value(0, INPUT).unwrap().data();
            for (s, id) in chunk.iter().zip(ids) {
                let a = sess.value(0, id).unwrap().map();
                let err = qa
                    .iter()
                    .filter(|&&(q, y)| a[q] == 0 || data[a[q] as usize][2] != data[y][2])
                    .count();
                result.push((err, s.len(), s.clone()));
            }
        });
        out.examined += chunk.len();
        out.nodes += p.n;
        out.edges += p.edges;
    }
    result.sort();
    result
}
pub fn acquire(train: &[Case], lim: Limits) -> Learnt {
    let start = Instant::now();
    let (inp, qa) = pack(train);
    let mut all = vec![];
    let mut layer = vec![String::new()];
    for _ in 0..lim.depth {
        let mut next = vec![];
        for s in &layer {
            for t in atoms() {
                let w = s.clone() + &t;
                all.extend([w.clone(), w.clone() + "*"]);
                next.push(w)
            }
        }
        layer = next;
    }
    let mut out = Learnt::default();
    let ranked = rank(&inp, &qa, &all, lim.repeat, &mut out);
    let fixed = ranked.iter().find(|x| !x.2.ends_with('*')).unwrap();
    out.fixed = fixed.2.clone();
    out.errors[0] = fixed.0;
    out.raw = ranked[0].2.clone();
    out.errors[1] = ranked[0].0;
    let mut more = BTreeSet::new();
    for (_, _, s) in ranked.iter().filter(|x| x.2.ends_with('*')).take(lim.width) {
        for i in 0..s.len() {
            for g in "abcdefghijklmnopqrst0123456789".chars() {
                let mut m = s.clone();
                m.insert(i, g);
                more.insert(m);
            }
        }
    }
    let mut extend = rank(
        &inp,
        &qa,
        &more.into_iter().collect::<Vec<_>>(),
        lim.repeat,
        &mut out,
    );
    extend.extend(ranked);
    extend.sort();
    out.guarded = extend[0].2.clone();
    out.errors[2] = extend[0].0;
    out.ties = extend
        .iter()
        .take_while(|(e, n, _)| (*e, *n) == (extend[0].0, extend[0].1))
        .map(|x| x.2.clone())
        .collect();
    out.us = start.elapsed().as_micros();
    out
}
#[derive(Default, Serialize, Debug)]
pub struct Audit {
    pub n: usize,
    pub intact: usize,
    pub redirected: usize,
    pub removed_to_query: usize,
    pub sham: usize,
    pub restored: usize,
    pub ran: usize,
    pub calls: usize,
    pub applicable: bool,
    pub digest: String,
}
pub fn audit(fs: &[Fork], s: &str, bound: usize) -> Audit {
    let mut out = Audit {
        n: fs.len(),
        ..Default::default()
    };
    let cases = fs.iter().map(|f| f.case.clone()).collect::<Vec<_>>();
    let (input, qa) = pack(&cases);
    let mut p = Plan::default();
    let end = p.path(s);
    let Some(&id) = p.names.get("E").or_else(|| p.names.get("A")) else {
        return out;
    };
    out.applicable = true;
    p.run(input, bound, |g, sess| {
        let a = sess.value(0, id).unwrap().map().to_vec();
        let intact = sess.value(0, end).unwrap().clone();
        let provenance = sess.provenance(0, end);
        out.digest = format!("{:x?}", provenance.unwrap());
        for (f, &(q, y)) in fs.iter().zip(&qa) {
            assert!(f.other != 0 && f.alternate != 0);
            out.intact += usize::from(intact.map()[q] as usize == y);
            let other = q + f.other;
            assert_eq!(
                sess.value(0, INPUT).unwrap().data()[q][2],
                sess.value(0, INPUT).unwrap().data()[other][2]
            );
            for (kind, (k, v)) in [(q, other), (q, 0), (other, 0)].into_iter().enumerate() {
                let mut map = a.clone();
                map[k] = v as u32;
                let (val, ran) = sess.probe(|probe| {
                    let t = probe.intervene(g, 0, id, Some(V::Map(map))).unwrap();
                    let after = probe.value(0, end).unwrap().map();
                    for &(j, _) in &qa {
                        if q != j {
                            assert_eq!(after[j], intact.map()[j])
                        }
                    }
                    (after[q] as usize, t.ran())
                });
                out.ran += ran;
                out.calls += 1;
                match kind {
                    0 => out.redirected += usize::from(val == q + f.alternate),
                    1 => out.removed_to_query += usize::from(val == q),
                    _ => out.sham += usize::from(val == intact.map()[q] as usize),
                }
                assert_eq!(sess.value(0, end), Some(&intact));
                assert_eq!(sess.provenance(0, end), provenance);
                out.restored += 1;
            }
        }
    });
    out
}
