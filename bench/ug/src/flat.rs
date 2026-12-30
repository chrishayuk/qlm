//! No cue channel. A flat stream of anonymous tokens and a starting reference.
mod data;
pub(crate) mod questions;
use crate::{command::infer::domains, graph::*, world::*};
use data::*;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{self, BufRead},
    time::Instant,
};

#[derive(Serialize, Deserialize, Clone)]
struct Spec {
    seed: u64,
    n: usize,
    h: usize,
    breaks: usize,
    test: usize,
    length: usize,
    limit: usize,
    bound: usize,
    modes: Vec<String>,
}
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
enum Action {
    Keep,
    Write(i8),
    Guard(i8, i8),
}
impl Action {
    fn size(self) -> u32 {
        match self {
            Self::Keep => 0,
            Self::Write(_) => 1,
            Self::Guard(_, _) => 2,
        }
    }
    fn lower(self, p: &mut Plan, fields: &[u64], i: u64, t: usize) -> u64 {
        let at = |d: i8| fields[t.checked_add_signed(d as isize).unwrap()];
        match self {
            Self::Keep => i,
            Self::Write(y) => at(y),
            Self::Guard(x, y) => p.add("if_equal", 0, &[INPUT, i, at(x), at(y), i]),
        }
    }
}
fn grammar(r: i8) -> Vec<Action> {
    let mut v = vec![Action::Keep];
    for x in -r..=r {
        v.push(Action::Write(x));
        for y in -r..=r {
            if x != y {
                v.push(Action::Guard(x, y))
            }
        }
    }
    v
}
#[derive(Serialize, Deserialize, Clone)]
struct Model {
    back: bool,
    vocab: Vec<u32>,
    actions: Vec<Action>,
}
fn frame(xs: &[Example], vocab: &[u32]) -> (Plan, V, Vec<(usize, usize)>, Vec<u64>, usize) {
    let rows = xs
        .iter()
        .map(|x| {
            let mut y = x.obs.clone();
            y.rows[0].extend(vocab);
            y
        })
        .collect::<Vec<_>>();
    let (obs, qa) = pack(&rows);
    let w = xs[0].obs.rows[0].len();
    assert!(w + vocab.len() <= 255);
    assert!(xs.iter().all(|x| x.obs.rows[0].len() == w));
    let mut p = Plan::default();
    p.path("I");
    let fields = (0..w + vocab.len())
        .map(|j| p.add("field", j as u8, &[INPUT]))
        .collect();
    (p, obs, qa, fields, w)
}
#[derive(Default, Serialize)]
struct Grade {
    n: usize,
    hit: usize,
    refs: usize,
    trace: usize,
    changed: usize,
    both: usize,
    stationary: usize,
    needed: usize,
    nodes: u64,
    edges: u64,
    us: u128,
}
fn interpret(
    c: &Spec,
    xs: &[Example],
    m: Option<&Model>,
    matched: Option<&[bool]>,
) -> (Grade, Vec<bool>) {
    inspect(c, xs, m, matched, &mut vec![])
}
fn inspect(
    c: &Spec,
    xs: &[Example],
    m: Option<&Model>,
    matched: Option<&[bool]>,
    output: &mut Vec<u32>,
) -> (Grade, Vec<bool>) {
    let now = Instant::now();
    let mut g = Grade {
        n: xs.len(),
        ..Default::default()
    };
    for x in xs {
        g.stationary += usize::from(x.obs.rows[0][x.obs.gold] == x.obs.rows[0][0]);
        g.needed += usize::from(x.obs.rows[0][x.obs.gold] != x.obs.rows[0][x.twin]);
    }
    let Some(m) = m else {
        return (g, vec![false; xs.len()]);
    };
    let (mut p, obs, qa, f, w) = frame(xs, &m.vocab);
    let i = p.path("I");
    let mut times = (3..w - 2).collect::<Vec<_>>();
    if m.back {
        times.reverse()
    }
    let mut state = i;
    let mut path = vec![];
    for t in times {
        let mut v = i;
        for (j, &a) in m.actions.iter().enumerate() {
            if a == Action::Keep {
                continue;
            }
            let write = a.lower(&mut p, &f, i, t);
            v = p.add("if_equal", 0, &[INPUT, f[t], f[w + j], write, v]);
        }
        state = p.add("compose", 0, &[state, v]);
        path.push(state)
    }
    g.nodes = p.n;
    g.edges = p.edges;
    let mut correct = vec![];
    p.run(obs, c.bound, |_, s| {
        let d = s.value(0, INPUT).unwrap().data();
        for (j, (&(q, y), x)) in qa.iter().zip(xs).enumerate() {
            let at = s.value(0, state).unwrap().map()[q] as usize;
            assert!((q..q + w).contains(&at));
            output.push(d[at][2]);
            let good = d[at][2] == d[y][2];
            correct.push(good);
            g.hit += usize::from(good);
            g.refs += usize::from(at == y);
            g.trace += usize::from(
                path.iter()
                    .zip(&x.obs.via)
                    .all(|(&id, &pos)| s.value(0, id).unwrap().map()[q] as usize == q + pos),
            );
            if let Some(original) = matched {
                g.both += usize::from(good && original[j]);
                g.changed += usize::from(good && original[j] && d[y][2] != d[q + x.twin][2]);
            }
        }
    });
    g.us = now.elapsed().as_micros();
    (g, correct)
}
#[derive(Serialize, Deserialize)]
struct Fit {
    mode: String,
    models: Vec<Model>,
    stats: serde_json::Value,
}
fn acquire(c: &Spec, xs: &[Example], mode: &str) -> Fit {
    let now = Instant::now();
    let mut vocab = vec![];
    let mut seen = BTreeMap::new();
    for x in xs {
        let mut once = BTreeSet::new();
        for &token in &x.obs.rows[0] {
            if once.insert(token) {
                let n = seen.entry(token).or_insert(0);
                *n += 1;
                if *n == 2 {
                    vocab.push(token)
                }
            }
        }
    }
    // The dictionary is learned. A token with no entry is an identity step.
    if mode == "reverse" {
        vocab.reverse()
    }
    let mut actions = grammar(if mode == "narrow" { 1 } else { 2 });
    if mode == "reverse" {
        actions[1..].reverse()
    }
    let (mut p, obs, qa, f, w) = frame(xs, &[]);
    let i = p.path("I");
    let mut ids = vec![];
    for t in 3..w - 2 {
        ids.push(
            actions
                .iter()
                .map(|a| a.lower(&mut p, &f, i, t))
                .collect::<Vec<_>>(),
        )
    }
    let mut records = vec![];
    let mut solutions = vec![];
    let mut cut = false;
    let nodes = p.n;
    p.run(obs, c.bound, |_, sess| {
        let d = sess.value(0, INPUT).unwrap().data();
        for back in [false, true] {
            let mut ix = (0..ids.len()).collect::<Vec<_>>();
            if back {
                ix.reverse()
            }
            let maps = ix
                .iter()
                .flat_map(|&j| &ids[j])
                .map(|&id| sess.value(0, id).unwrap().map())
                .collect::<Vec<_>>();
            let seq = qa
                .iter()
                .map(|&(q, _)| {
                    ix.iter()
                        .map(|&j| {
                            let loc = sess.value(0, f[j + 3]).unwrap().map()[q] as usize;
                            vocab
                                .iter()
                                .position(|&x| x == d[loc][2])
                                .unwrap_or(vocab.len())
                        })
                        .collect()
                })
                .collect::<Vec<_>>();
            let mut dom = vec![(0..actions.len()).collect(); vocab.len()];
            dom.push(vec![0]);
            let costs = if mode == "all" {
                vec![]
            } else {
                actions.iter().map(|a| a.size()).collect::<Vec<_>>()
            };
            let (answers, stop, work) = domains(maps, d, &qa, &seq, dom, c.limit, &costs);
            cut |= stop;
            records.push(work);
            for ids in answers {
                let model = Model {
                    back,
                    vocab: vocab.clone(),
                    actions: ids[..vocab.len()].iter().map(|&id| actions[id]).collect(),
                };
                solutions.push(model)
            }
        }
    });
    let score = |m: &Model| m.actions.iter().map(|a| a.size()).sum::<u32>();
    solutions.sort_by_key(score);
    let best = solutions.first().map(score);
    let ties = solutions
        .iter()
        .take_while(|m| Some(score(m)) == best)
        .count();
    let elapsed = now.elapsed().as_micros();
    let (train, _) = interpret(c, xs, solutions.first(), None);
    assert!(solutions.is_empty() || train.hit == xs.len());
    Fit {
        mode: mode.into(),
        stats: json!({"work":records,"ties":ties,"best":best,"cut":cut,"nodes":nodes,"vocab":vocab.len(),"actions":actions.len(),"train":train,"us":elapsed}),
        models: solutions,
    }
}
#[derive(Serialize, Deserialize)]
struct Archive {
    spec: Spec,
    fits: Vec<Fit>,
}
fn train(c: Spec) {
    let xs = Law::new(&c).generate(&c, c.n, c.h, "train", 0x98aca2);
    let fits = c.modes.iter().map(|m| acquire(&c, &xs, m)).collect();
    println!(
        "{}",
        serde_json::to_string(&Archive { spec: c, fits }).unwrap()
    );
}
fn test(a: Archive) {
    let c = &a.spec;
    let law = Law::new(c);
    for fit in &a.fits {
        let m = fit.models.first();
        let mut original = None;
        for part in ["paired", "broken", "unknown", "erase", "shift", "long"] {
            let long = part == "long";
            let xs = law.generate(
                c,
                c.test,
                if long { c.length } else { c.h },
                part,
                if long { 0x9187091 } else { 0x515791 },
            );
            let (z, correct) = interpret(c, &xs, m, if long { None } else { original.as_deref() });
            if part == "paired" {
                original = Some(correct)
            }
            let identity = m.map(|m| law.marks(m));
            let truth = fit.models.iter().any(|m| law.marks(m).3);
            println!(
                "{}",
                json!({"seed":c.seed,"mode":fit.mode,"part":part,"identity":identity,"truth":truth,"score":z})
            );
        }
    }
}
pub(crate) fn run(fit: bool) {
    for line in io::stdin().lock().lines() {
        let l = line.unwrap();
        if fit {
            train(serde_json::from_str(&l).unwrap())
        } else {
            test(serde_json::from_str(&l).unwrap())
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hidden_channels_and_endpoints() {
        let c = Spec {
            seed: 918372,
            n: 24,
            h: 4,
            breaks: 12,
            test: 16,
            length: 10,
            limit: 1024,
            bound: 64,
            modes: vec![],
        };
        let law = Law::new(&c);
        let samples = |part| law.generate(&c, c.test, c.h, part, 0x17844);
        let same = samples("paired");
        for part in ["broken", "unknown", "shift", "erase"] {
            for (a, b) in same.iter().zip(samples(part)) {
                assert_eq!(a.obs.gold, b.twin);
                assert_eq!(a.obs.rows[0][a.obs.gold], b.obs.rows[0][b.twin]);
                if part == "erase" {
                    assert_eq!(b.obs.gold, 0)
                } else {
                    assert_eq!(b.obs.gold, a.obs.gold)
                }
                if part != "shift" && part != "erase" {
                    assert_eq!(a.obs.via, b.obs.via)
                }
            }
        }
        let xs = law.generate(&c, c.n, c.h, "train", 0x78aaa);
        let result = acquire(&c, &xs, "plain");
        assert!(!result.models.is_empty());
        assert_eq!(result.stats["train"]["hit"], c.n);
    }
}
