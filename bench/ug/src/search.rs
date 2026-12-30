use crate::library::Bank;
use crate::{graph::*, world::*};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    time::Instant,
};
#[derive(Clone, Copy, Serialize, Deserialize, Debug)]
pub struct Limits {
    pub depth: usize,
    pub width: usize,
    pub repeat: usize,
}
#[derive(Serialize, Deserialize, Debug, Default)]
pub struct Fit {
    pub winner: String,
    pub hits: usize,
    pub train: usize,
    pub examined: usize,
    pub first_exact: Option<usize>,
    pub nodes: u64,
    pub edges: u64,
    pub prep: usize,
    pub cells: usize,
    pub us: u128,
    pub tied: Vec<String>,
    pub trace: Vec<(usize, usize, String, i64)>,
}
pub fn atoms() -> Vec<String> {
    ALPHA.iter().map(|&x| (x as char).to_string()).collect()
}
pub fn loss_table(
    inp: &V,
    qa: &[(usize, usize)],
    bound: usize,
    mode: &str,
    seed: u64,
    f: &mut Fit,
) -> Vec<i64> {
    let mut p = Plan::default();
    let ids: Vec<_> = atoms().iter().map(|s| p.path(s)).collect();
    let data = inp.data();
    let mut rng = Rng(seed ^ 67898);
    let mut d = vec![1000; data.len()];
    if !["independent", "repair", "sham", "single", "horizon"].contains(&mode) {
        return d;
    }
    let mut next = VecDeque::new();
    for i in 1..data.len() {
        if data[i][2] == data[qa[data[i][0] as usize].1][2] {
            next.push_back(i);
            d[i] = 0
        }
    }
    let mut prev = vec![vec![]; data.len()];
    p.run(inp.clone(), bound, |_, s| {
        for id in ids {
            for (i, &to) in s.value(0, id).unwrap().map().iter().enumerate().skip(1) {
                if to > 0 {
                    prev[to as usize].push(i)
                }
                f.prep += 1;
            }
        }
    });
    f.nodes += p.n;
    f.edges += p.edges;
    while let Some(k) = next.pop_front() {
        for &i in &prev[k] {
            f.prep += 1;
            if d[i] > d[k] + 1 {
                d[i] = d[k] + 1;
                next.push_back(i)
            }
        }
    }
    if mode == "sham" {
        for (i, &(q, _)) in qa.iter().enumerate() {
            let h = qa.get(i + 1).map_or(data.len(), |p| p.0);
            rng.shuffle(&mut d[q..h]);
        }
    }
    d
}
pub fn fit(cases: &[Case], lim: Limits, mode: &str, seed: u64, library: &Bank) -> Fit {
    assert!(!cases.is_empty() && lim.width > 0 && lim.depth > 0);
    let now = Instant::now();
    let mut rng = Rng(seed);
    let (inp, qa) = pack(cases);
    let n = cases.len();
    let mut f = Fit {
        train: n,
        ..Default::default()
    };
    let d = loss_table(&inp, &qa, lim.repeat, mode, seed, &mut f);
    let pairs = crate::pair::tables_with(&inp, &qa, lim.repeat, mode, seed, &mut f, library);
    let mut previous = BTreeSet::new();
    let mut front = vec![String::new()];
    let mut seen = BTreeSet::new();
    let mut vocab = atoms();
    if library.exclusive {
        vocab.clear();
    }
    vocab.extend(library.register(&mut Plan::default()));
    let mut counts = vec![0; inp.data().len()];
    if mode == "multiplicity" {
        let mut hist = BTreeMap::new();
        for &[w, _, v] in inp.data() {
            *hist.entry((w, v)).or_insert(0i64) += 1
        }
        for (i, &[w, _, v]) in inp.data().iter().enumerate() {
            counts[i] = hist[&(w, v)]
        }
    }
    if mode == "branch" {
        let mut p = Plan::default();
        let ops = atoms().iter().map(|a| p.path(a)).collect::<Vec<_>>();
        p.run(inp.clone(), lim.repeat, |_, s| {
            for id in ops {
                for (k, &x) in s.value(0, id).unwrap().map().iter().enumerate().skip(1) {
                    counts[k] += i64::from(x != 0 && x as usize != k);
                    f.prep += 1
                }
            }
        });
        f.nodes += p.n;
        f.edges += p.edges;
    }
    let mut best = (usize::MAX, usize::MAX);
    for depth in 1..=lim.depth {
        let mut todo = BTreeSet::new();
        for s in &front {
            for a in &vocab {
                let t = format!("{s}{a}");
                if seen.insert(t.clone()) {
                    todo.insert(t);
                }
            }
        }
        if mode == "random" {
            todo.clear();
            for _ in 0..front.len() * vocab.len() {
                let t = (0..depth)
                    .map(|_| vocab[rng.pick(vocab.len())].as_str())
                    .collect::<String>();
                todo.insert(t);
            }
        }
        if todo.is_empty() {
            break;
        }
        let mut p = Plan::default();
        library.register(&mut p);
        let queue = todo
            .into_iter()
            .map(|s| (p.path(&s), s))
            .collect::<Vec<_>>();
        let mut scores = vec![];
        p.run(inp.clone(), lim.repeat, |_, session| {
            let data = session.value(0, INPUT).unwrap().data();
            for (id, s) in queue {
                let a = session.value(0, id).unwrap().map();
                let mut err = 0;
                let mut penalty = 0;
                let state = qa.iter().map(|&(q, _)| a[q] as usize).collect::<Vec<_>>();
                for (&k, &(_, y)) in state.iter().zip(&qa) {
                    err += usize::from(k == 0 || data[k][2] != data[y][2]);
                    penalty += match mode {
                        "independent" | "repair" | "sham" | "single" => d[k].min(64),
                        "horizon" => i64::from(d[k] > (lim.depth - depth) as i64),
                        "live" | "forward" | "forward4" => i64::from(k == 0),
                        "branch" | "multiplicity" => {
                            if k == 0 {
                                64
                            } else {
                                -counts[k]
                            }
                        }
                        _ => 0,
                    };
                }
                penalty += pairs.iter().map(|t| t.cost(&state)).sum::<i64>();
                f.examined += 1;
                if err == 0 && f.first_exact.is_none() {
                    f.first_exact = Some(f.examined)
                }
                let key = (err, s.len());
                if key < best {
                    best = key;
                    f.winner = s.clone();
                    f.hits = n - err;
                    f.tied.clear()
                }
                if key == best {
                    f.tied.push(s.clone())
                }
                scores.push((err, penalty, rng.pick(usize::MAX), s, state))
            }
        });
        f.nodes += p.n;
        f.edges += p.edges;
        if mode == "branch"
            || mode == "multiplicity"
            || mode.starts_with("pair")
            || matches!(
                mode,
                "independent" | "repair" | "sham" | "single" | "horizon"
            )
        {
            scores.sort_by_key(|x| (x.1, x.0, x.2))
        } else {
            scores.sort()
        }
        f.trace
            .push((depth, scores[0].0, scores[0].3.clone(), scores[0].1));
        if f.hits == n {
            break;
        }
        front.clear();
        let mut states = BTreeSet::new();
        for (_, _, _, s, state) in scores {
            if matches!(
                mode,
                "forward"
                    | "forward4"
                    | "branch"
                    | "multiplicity"
                    | "pair_retain"
                    | "pair_maps"
                    | "pair_bad"
                    | "independent"
            ) && (state.contains(&0) || !previous.insert(state.clone()))
            {
                continue;
            }
            if mode == "blind" || mode == "random" || states.insert(state) {
                front.push(s)
            }
            if front.len() == lim.width {
                break;
            }
        }
    }
    f.us = now.elapsed().as_micros();
    f
}
#[derive(Default, Serialize, Debug, PartialEq, Eq)]
pub struct Score {
    pub n: usize,
    pub right: usize,
    pub refs: usize,
    pub exact_trace: usize,
    pub defined: usize,
    pub tokens: usize,
    pub nodes: u64,
    pub edges: u64,
    pub us: u128,
}
pub fn score(cases: &[Case], s: &str, bound: usize) -> Score {
    score_lib(cases, s, bound, &Bank::default())
}
pub fn score_lib(cases: &[Case], s: &str, bound: usize, lib: &Bank) -> Score {
    let now = Instant::now();
    let mut p = Plan::default();
    lib.register(&mut p);
    let id = p.path(s);
    let expanded = lib.expand(s);
    let audit = p.path(&expanded);
    let (inp, qa) = pack(cases);
    let mut out = Score {
        n: qa.len(),
        tokens: inp.data().len() - 1,
        nodes: p.n,
        edges: p.edges,
        ..Default::default()
    };
    p.run(inp, bound, |_, sess| {
        let data = sess.value(0, INPUT).unwrap().data();
        let a = sess.value(0, id).unwrap().map();
        assert_eq!(a, sess.value(0, audit).unwrap().map());
        let s = expanded.as_str();
        for (c, &(q, y)) in cases.iter().zip(&qa) {
            let k = a[q] as usize;
            out.defined += usize::from(k != 0);
            out.right += usize::from(k != 0 && data[k][2] == data[y][2]);
            out.refs += usize::from(k == y);
            // Diagnostic only. A witness is the cross-row entry, then the last
            // position before leaving that row (or the endpoint).
            let mut seen = vec![];
            let mut last = q;
            if !s.contains('*') {
                for i in 1..=s.len() {
                    let r = sess.value(0, p.names[&s[..i]]).unwrap().map()[q] as usize;
                    if data[last][1] != data[r][1] {
                        if !seen.is_empty() {
                            seen.push(last)
                        }
                        seen.push(r)
                    }
                    last = r;
                }
                seen.push(last);
                out.exact_trace +=
                    usize::from(seen.iter().copied().eq(c.via.iter().map(|j| j + q)));
            }
        }
    });
    out.us = now.elapsed().as_micros();
    out
}
pub fn retrieve(train: &[Case], test: &[Case]) -> BTreeMap<&'static str, usize> {
    let norm = |c: &Case| {
        let mut seen = BTreeMap::new();
        c.rows
            .iter()
            .flat_map(|row| row.iter().map(Some).chain([None]))
            .map(|v| {
                v.map_or(0, |x| {
                    let n = seen.len();
                    *seen.entry(*x).or_insert(n + 1)
                })
            })
            .collect::<Vec<usize>>()
    };
    let examples = train.iter().map(|c| (norm(c), c.gold)).collect::<Vec<_>>();
    let mut scores = BTreeMap::new();
    for c in test {
        let obs = c.rows.iter().flatten().copied().collect::<Vec<_>>();
        let mut hist = BTreeMap::new();
        for (i, &x) in obs.iter().enumerate().skip(1) {
            hist.entry(x).or_insert((0, i)).0 += 1;
        }
        let freq = hist.values().max().unwrap().1;
        let v = norm(c);
        let (w, j) = examples
            .iter()
            .min_by_key(|(t, _)| {
                t.len().abs_diff(v.len()) + t.iter().zip(&v).filter(|(a, b)| a != b).count()
            })
            .unwrap();
        for (m, k) in [
            ("recent", obs.len() - 1),
            ("freq", freq),
            ("nearest", *j),
            ("memo", if w == &v { *j } else { usize::MAX }),
        ] {
            *scores.entry(m).or_default() += usize::from(obs.get(k) == Some(&obs[c.gold]));
        }
    }
    scores
}
