//! Rebinding an executable graph. Unknown literal tests start false.
//! On error at least one visited unbound comparison must change.
use crate::{cover::Test, egraph::*, graph::*, Rng};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};
type Sub = BTreeMap<u32, u32>;
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Binding {
    pub source: usize,
    pub axes: Vec<usize>,
    pub words: Sub,
}
pub fn literals(code: &Code) -> Vec<u32> {
    fn collect(c: &Code, v: &mut BTreeSet<u32>) {
        for o in c {
            let t = match o {
                Op::Cond(t, a, b) => {
                    collect(a, v);
                    collect(b, v);
                    t
                }
                Op::Iter(l) => &l.check,
                Op::Move(_) => continue,
            };
            if let Test::Is(_, k) = t {
                v.insert(*k);
            }
        }
    }
    let mut v = BTreeSet::new();
    collect(code, &mut v);
    v.into_iter().collect()
}
impl Binding {
    pub fn apply(&self, c: &Code) -> Code {
        let map = |g: &Test| {
            let mut test = g.clone();
            let w = match &mut test {
                Test::Always => return test,
                Test::Is(path, key) => {
                    *key = *self.words.get(key).unwrap_or(&0);
                    path
                }
                Test::Present(p) => p,
            };
            for x in w {
                *x = self.axes[*x]
            }
            test
        };
        c.iter()
            .map(|op| match op {
                Op::Move(i) => Op::Move(self.axes[*i]),
                Op::Iter(l) => {
                    let mut a = l.clone();
                    a.check = map(&l.check);
                    a.step = self.axes[l.step];
                    Op::Iter(a)
                }
                Op::Cond(t, u, v) => Op::Cond(map(t), self.apply(u), self.apply(v)),
            })
            .collect()
    }
}
struct Execution<'a> {
    b: &'a Batch,
    v: &'a Binding,
    bound: usize,
    log: Vec<(u32, u32)>,
    steps: usize,
}
impl Execution<'_> {
    fn step(&mut self, i: usize, j: usize) -> usize {
        self.steps += 1;
        self.b.maps[self.v.axes[j]][i] as usize
    }
    fn test(&mut self, g: &Test, at: usize) -> bool {
        let path = match g {
            Test::Always => return true,
            Test::Present(p) | Test::Is(p, _) => p,
        };
        let a = path.iter().fold(at, |u, &j| self.step(u, j));
        if a == 0 {
            return false;
        }
        if let Test::Is(_, id) = g {
            let val = self.b.values[a];
            if let Some(&k) = self.v.words.get(id) {
                val == k
            } else {
                if !self.v.words.values().any(|&k| k == val) && !self.log.contains(&(*id, val)) {
                    self.log.push((*id, val))
                }
                false
            }
        } else {
            true
        }
    }
    fn run(&mut self, c: &Code, mut at: usize) -> usize {
        for op in c {
            if at == 0 {
                break;
            }
            at = match op {
                Op::Move(j) => self.step(at, *j),
                Op::Cond(t, p, q) => {
                    let yes = self.test(t, at);
                    self.run(if yes { p } else { q }, at)
                }
                Op::Iter(l) => {
                    let mut count = 0;
                    while at != 0 && self.test(&l.check, at) != l.positive {
                        if count == self.bound {
                            return 0;
                        }
                        at = self.step(at, l.step);
                        count += 1
                    }
                    at
                }
            }
        }
        at
    }
}
pub fn scalar(b: &Batch, k: usize, v: &Binding, c: &Code) -> (u32, Vec<(u32, u32)>, usize) {
    let mut x = Execution {
        b,
        v,
        bound: b.limits[k].1 - b.limits[k].0,
        log: vec![],
        steps: 0,
    };
    let j = x.run(c, b.q[k]);
    (j as u32, x.log, x.steps)
}
#[derive(Default, Serialize, Deserialize)]
pub struct Fit {
    pub winner: Option<Binding>,
    pub calls: usize,
    pub rejected: usize,
    pub tested: usize,
    pub traces: usize,
    pub traversals: usize,
    pub skipped: usize,
    pub depth: usize,
    pub pending: usize,
    pub capped: bool,
    pub us: u128,
}
pub fn permutations(a: &mut [usize], pos: usize, out: &mut Vec<Vec<usize>>) {
    if pos == a.len() {
        out.push(a.to_vec());
        return;
    }
    for j in pos..a.len() {
        a.swap(pos, j);
        permutations(a, pos + 1, out);
        a.swap(pos, j)
    }
}
fn witness(b: &Batch, v: &Binding, c: &Code, z: &mut Fit) -> Option<Vec<(u32, u32)>> {
    z.calls += 1;
    z.depth = z.depth.max(v.words.len());
    for i in 0..b.q.len() {
        z.tested += 1;
        let (a, log, n) = scalar(b, i, v, c);
        z.traversals += n;
        if b.values[a as usize] != b.y[i] {
            z.traces += log.len();
            z.rejected += 1;
            return Some(log);
        }
    }
    z.pending = literals(c).len() - v.words.len();
    z.winner = Some(v.clone());
    None
}
pub fn solve(b: &Batch, bank: &[Code], mode: &str, order: u64, cap: usize) -> Fit {
    assert!(!bank.is_empty() && b.maps.len() <= 6 && cap > 0);
    let t = Instant::now();
    let mut z = Fit::default();
    let mut perms = vec![];
    permutations(&mut (0..b.maps.len()).collect::<Vec<_>>(), 0, &mut perms);
    let mut seeds = vec![];
    for (i, c) in bank.iter().enumerate() {
        if c.is_empty() {
            continue;
        }
        for axes in &perms {
            seeds.push(Binding {
                source: i,
                axes: axes.clone(),
                words: Sub::new(),
            })
        }
    }
    let mut r = Rng(order);
    r.perm(&mut seeds);
    let mut counts = BTreeMap::new();
    for &a in &b.values[1..] {
        *counts.entry(a).or_insert(0usize) += 1
    }
    let mut words = counts.keys().copied().collect::<Vec<_>>();
    words.sort_by_key(|a| std::cmp::Reverse(counts[a]));
    if mode == "random" || mode == "frequency" {
        if !seeds.is_empty() {
            for k in 0..cap {
                if mode == "frequency" && k >= seeds.len() {
                    break;
                }
                let mut v = seeds[k % seeds.len()].clone();
                if mode == "random" {
                    r.perm(&mut words)
                }
                let c = &bank[v.source];
                v.words = literals(c).into_iter().zip(words.iter().copied()).collect();
                if witness(b, &v, c, &mut z).is_none() {
                    break;
                }
            }
        }
    } else {
        'all: for start in seeds {
            if mode == "literal" && !start.axes.iter().copied().eq(0..start.axes.len()) {
                continue;
            }
            let mut seen = BTreeSet::new();
            let mut stack = vec![start];
            while let Some(mut v) = stack.pop() {
                if z.calls >= cap {
                    break 'all;
                }
                let c = &bank[v.source];
                if mode == "rigid" {
                    v.words = literals(c).into_iter().map(|w| (w, w)).collect()
                }
                if !seen.insert(v.words.clone()) {
                    z.skipped += 1;
                    continue;
                }
                let Some(log) = witness(b, &v, c, &mut z) else {
                    break 'all;
                };
                if mode == "rigid" {
                    continue;
                }
                for (old, new) in log.into_iter().rev() {
                    let mut option = v.clone();
                    option.words.insert(old, new);
                    stack.push(option)
                }
            }
        }
    }
    z.capped = z.calls >= cap && z.winner.is_none();
    z.us = t.elapsed().as_micros();
    z
}
