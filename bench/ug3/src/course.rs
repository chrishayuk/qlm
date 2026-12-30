//! Private benchmark generator. A pool stores the actual expression acquired,
//! never an ID naming an expected answer.
use crate::{
    fault::{project, scene},
    graph::*,
    join::*,
    scale::alphabet,
    Rng,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
#[derive(Serialize, Deserialize, Clone)]
pub struct Spec {
    pub seed: u64,
    pub k: usize,
    pub width: usize,
    pub labels: Vec<usize>,
    pub tests: usize,
    pub n: usize,
    pub budget: Limit,
}
pub type Word = Vec<usize>;
pub fn sequence(s: &Spec) -> Vec<Vec<Word>> {
    assert!(s.width >= 2 && s.width <= s.k * s.k && s.k >= 2);
    let mut r = Rng(s.seed);
    let mut layers: Vec<Vec<Word>> = vec![];
    for index in 0..4 {
        let mut seen = BTreeSet::new();
        let mut layer = vec![];
        for _ in 0..1000 {
            let word = if index == 0 {
                (0..3).map(|_| r.pick(s.k)).collect()
            } else {
                let a = r.pick(s.width);
                let b = (a + 1 + r.pick(s.width - 1)) % s.width;
                let mut parts = [
                    layers[index - 1][a].clone(),
                    layers[index - 1][b].clone(),
                    vec![r.pick(s.k)],
                ];
                r.perm(&mut parts);
                parts.concat()
            };
            if seen.insert(word.clone()) {
                layer.push(word)
            }
            if layer.len() == s.width {
                break;
            }
        }
        assert_eq!(layer.len(), s.width);
        layers.push(layer)
    }
    layers
}
pub fn flat(e: &E) -> Word {
    match e {
        E::At(i) => vec![*i],
        E::Then(a, b) => {
            let mut v = flat(a);
            v.extend(flat(b));
            v
        }
        _ => unreachable!(),
    }
}
pub fn make(s: &Spec, word: &Word, key: u64, test: bool) -> Vec<Case> {
    let root = chain(&alphabet(s.k), word);
    let mut r = Rng(s.seed
        ^ 0x15a71524eeu64.wrapping_mul(key + 1)
        ^ if test { 2450421189 } else { 16349448 });
    (0..if test {
        s.tests
    } else {
        *s.labels.last().unwrap()
    })
        .map(|_| {
            let n = if test { s.n + 16 + r.pick(20) } else { s.n };
            let mut g = scene(&mut r, s.k, n, 0, 0);
            // Test includes arbitrary functions with merging preimages.
            if test && r.pick(2) == 1 {
                for col in &mut g.arcs {
                    for y in col {
                        *y = 1 + r.pick(n) as u32
                    }
                }
            }
            r.perm(&mut g.values);
            project(g, &root)
        })
        .collect()
}
pub fn fit(rows: &[Case], library: &[E], budget: Limit) -> Fit {
    let b = Batch::new(rows.iter().map(|c| &c.obs));
    learn(&b, library, budget)
}
#[derive(Serialize, Deserialize)]
pub struct Bank {
    pub past: Vec<Vec<Fit>>,
}
impl Bank {
    pub fn new() -> Self {
        Self { past: vec![] }
    }
    pub fn pool(&self, s: &Spec, stages: &[usize], salt: u64) -> Vec<E> {
        let mut ops = alphabet(s.k);
        for &stage in stages {
            ops.extend(self.past[stage].iter().filter_map(|x| x.solution.clone()))
        }
        Rng(s.seed ^ 0x54af67c3 ^ salt.wrapping_mul(478932523)).perm(&mut ops);
        ops
    }
    pub fn add(&mut self, s: &Spec, words: &[Word], shadow: bool) {
        let stage = self.past.len();
        let fits = words
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let key = (stage * s.width + i) as u64;
                let t = if shadow {
                    w.iter().map(|x| (x + 1) % s.k).collect()
                } else {
                    w.clone()
                };
                let rows = make(s, &t, key, false);
                fit(
                    &rows,
                    &self.pool(s, &(0..stage).collect::<Vec<_>>(), key),
                    s.budget,
                )
            })
            .collect();
        self.past.push(fits)
    }
}
