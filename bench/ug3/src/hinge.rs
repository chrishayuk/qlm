//! Join incomplete explanations at a latent reference.
//! All masks refer to training rows, never positions in a held-out graph.
use crate::{
    cover::{Path, Test},
    graph::*,
    revise::effects,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    time::Instant,
};
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct Limits {
    pub depth: usize,
    pub probe: usize,
    pub slots: usize,
    pub cell: u32,
    pub pairs: usize,
    pub work: usize,
    pub alternatives: usize,
}
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct Branch {
    pub cond: Test,
    pub yes: Path,
    pub no: Path,
}
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct Block {
    pub a: Branch,
    pub b: Branch,
    pub cost: usize,
}
#[derive(Serialize, Deserialize, Default)]
pub struct Fit {
    pub first: Option<Block>,
    pub last: Option<Block>,
    pub cap: bool,
    pub tests: usize,
    pub before: usize,
    pub after: usize,
    pub raw: usize,
    pub pairs: usize,
    pub choices: usize,
    pub checked: usize,
    pub joined: usize,
    pub consistent: usize,
    pub addresses: usize,
    pub minimal: usize,
    pub best_addresses: usize,
    pub prepare_us: u128,
    pub cross_us: u128,
    pub us: u128,
}
struct Pool {
    words: Vec<Path>,
    full: Vec<Map>,
    short: Vec<usize>,
    roots: Vec<Map>,
    probes: usize,
}
fn pool(b: &Batch, s: Limits, z: &mut Fit) -> Pool {
    let terms = (0..b.maps.len()).map(E::At).collect::<Vec<_>>();
    let (maps, _, _) = effects(b, &terms);
    let identity = (0..b.values.len() as u32).collect::<Map>();
    let mut out = Pool {
        words: vec![vec![]],
        full: vec![identity.clone()],
        short: vec![],
        roots: vec![],
        probes: 0,
    };
    let mut seen = HashSet::from([identity]);
    let mut roots = HashSet::new();
    let mut i = 0;
    while i < out.words.len() {
        let v = b.q.iter().map(|&j| out.full[i][j]).collect::<Map>();
        if roots.insert(v.clone()) {
            out.short.push(i);
            out.roots.push(v)
        }
        if out.words[i].len() <= s.probe {
            out.probes += 1
        }
        if out.words[i].len() < s.depth {
            for (j, m) in maps.iter().enumerate() {
                z.raw += 1;
                let q = out.full[i].iter().map(|&x| m[x as usize]).collect::<Map>();
                if q.iter().all(|&a| a == 0) || !seen.insert(q.clone()) {
                    continue;
                }
                if out.words.len() == s.slots {
                    z.cap = true;
                    break;
                }
                let mut p = out.words[i].clone();
                p.push(j);
                out.words.push(p);
                out.full.push(q)
            }
        }
        i += 1
    }
    out
}
struct Question {
    mask: u128,
    kind: Test,
    cost: usize,
}
fn questions(b: &Batch, p: &Pool, x: &[u32], min: u32) -> Vec<Question> {
    let mut out = vec![];
    let mut seen = HashSet::new();
    let mut add = |mask: u128, kind: Test, cost| {
        let n = mask.count_ones();
        if n >= min && n + min <= x.len() as u32 && seen.insert(mask) {
            out.push(Question { mask, kind, cost })
        }
    };
    for i in 0..p.probes {
        let mut known = 0;
        let mut words = BTreeMap::new();
        for (h, &at) in x.iter().enumerate() {
            let a = p.full[i][at as usize];
            if a > 0 {
                known |= 1u128 << h;
                *words.entry(b.values[a as usize]).or_insert(0u128) |= 1u128 << h
            }
        }
        let w = &p.words[i];
        add(known, Test::Present(w.clone()), 1 + w.len());
        for (k, v) in words {
            add(v, Test::Is(w.clone(), k), 2 + w.len())
        }
    }
    out
}
struct Candidate {
    a: usize,
    b: usize,
    mask: u128,
}
struct Search<'a> {
    b: &'a Batch,
    p: &'a Pool,
    s: Limits,
    all: u128,
    roots: Vec<Question>,
    solved: Vec<Vec<Candidate>>,
}
impl Search<'_> {
    fn collect(&mut self, z: &mut Fit) -> bool {
        for v in &self.p.roots {
            let mut right = vec![];
            for (j, m) in self.p.full.iter().enumerate() {
                if z.pairs >= self.s.pairs {
                    return false;
                }
                z.pairs += 1;
                let mut mask = 0u128;
                for (h, (&x, &y)) in v.iter().zip(&self.b.y).enumerate() {
                    mask |= u128::from(self.b.values[m[x as usize] as usize] == y) << h
                }
                if mask.count_ones() >= self.s.cell {
                    right.push((j, mask))
                }
            }
            let mut possible = vec![];
            for (i, &(a, x)) in right.iter().enumerate() {
                for &(b, y) in &right[i + 1..] {
                    if z.checked >= self.s.work {
                        return false;
                    }
                    z.checked += 1;
                    if (x & !y).count_ones() >= self.s.cell && (y & !x).count_ones() >= self.s.cell
                    {
                        possible.push(Candidate { a, b, mask: x | y })
                    }
                }
            }
            z.choices += possible.len();
            self.solved.push(possible)
        }
        true
    }
    fn run(&self, z: &mut Fit) -> bool {
        let mut distinct = HashSet::new();
        let mut smallest = HashSet::new();
        let mut cost = usize::MAX;
        let pool = self.p;
        for query in &self.roots {
            let y = query.mask;
            let n = self.all ^ y;
            let mut pairs = BTreeMap::<(usize, usize), [Vec<usize>; 2]>::new();
            for (u, r) in self.solved.iter().enumerate() {
                for cand in r {
                    if z.checked >= self.s.work {
                        return false;
                    }
                    z.checked += 1;
                    for (id, q) in [y, n].into_iter().enumerate() {
                        if q & !cand.mask == 0 {
                            pairs.entry((cand.a, cand.b)).or_default()[id].push(u)
                        }
                    }
                }
            }
            for ((j, k), [positive, negative]) in pairs {
                for &v in &positive {
                    for &w in &negative {
                        if v == w {
                            continue;
                        }
                        if z.joined >= self.s.alternatives {
                            return false;
                        }
                        z.joined += 1;
                        let mut x = vec![];
                        let mut a = 0u128;
                        let mut b = 0u128;
                        let mut live = true;
                        for (h, &target) in self.b.y.iter().enumerate() {
                            let i = if y & (1 << h) > 0 { v } else { w };
                            let addr = pool.roots[i][h] as usize;
                            if addr == 0 {
                                live = false;
                                break;
                            }
                            x.push(addr as u32);
                            if self.b.values[pool.full[j][addr] as usize] == target {
                                a |= 1 << h
                            }
                            if self.b.values[pool.full[k][addr] as usize] == target {
                                b |= 1 << h
                            }
                        }
                        if !live {
                            continue;
                        }
                        assert_eq!(a | b, self.all);
                        let only_a = a & !b;
                        let only_b = b & !a;
                        if [y, n].iter().any(|&q| {
                            (only_a & q).count_ones() < self.s.cell
                                || (only_b & q).count_ones() < self.s.cell
                        }) {
                            continue;
                        }
                        for q in questions(self.b, pool, &x, self.s.cell * 2) {
                            let (yes, no) = if only_a & !q.mask == 0 && only_b & q.mask == 0 {
                                (j, k)
                            } else if only_b & !q.mask == 0 && only_a & q.mask == 0 {
                                (k, j)
                            } else {
                                continue;
                            };
                            let left = pool.short[v];
                            let right = pool.short[w];
                            let size = query.cost
                                + q.cost
                                + [left, right, j, k]
                                    .iter()
                                    .map(|&l| pool.words[l].len())
                                    .sum::<usize>();
                            z.consistent += 1;
                            distinct.insert(x.clone());
                            if size > cost {
                                continue;
                            }
                            let program = Block {
                                a: Branch {
                                    cond: query.kind.clone(),
                                    yes: pool.words[left].clone(),
                                    no: pool.words[right].clone(),
                                },
                                b: Branch {
                                    cond: q.kind,
                                    yes: pool.words[yes].clone(),
                                    no: pool.words[no].clone(),
                                },
                                cost: size,
                            };
                            if size < cost {
                                smallest.clear();
                                z.minimal = 0;
                                z.first = Some(program.clone());
                                cost = size
                            }
                            smallest.insert(x.clone());
                            z.minimal += 1;
                            z.last = Some(program)
                        }
                    }
                }
            }
        }
        z.addresses = distinct.len();
        z.best_addresses = smallest.len();
        true
    }
}
pub fn discover(b: &Batch, s: Limits) -> Fit {
    assert!(
        (1..=128).contains(&b.q.len()) && s.slots > 0 && s.cell > 0 && b.y.iter().all(|&x| x > 0)
    );
    let t = Instant::now();
    let mut z = Fit::default();
    let p = pool(b, s, &mut z);
    let roots = questions(b, &p, &p.roots[0], 2 * s.cell);
    z.tests = roots.len();
    z.before = p.short.len();
    z.after = p.full.len();
    z.prepare_us = t.elapsed().as_micros();
    let mut join = Search {
        b,
        p: &p,
        s,
        all: u128::MAX >> (128 - b.y.len()),
        roots,
        solved: vec![],
    };
    let mark = Instant::now();
    let ok = join.collect(&mut z);
    z.cross_us = mark.elapsed().as_micros();
    if !ok || !join.run(&mut z) {
        z.cap = true
    }
    if z.cap {
        z.first = None;
        z.last = None
    }
    z.us = t.elapsed().as_micros();
    z
}
