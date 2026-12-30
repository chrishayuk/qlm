//! Split selection from equality columns and hit sets of graph addresses.
use crate::{graph::*, program::words};
use serde::{Deserialize, Serialize};
use std::time::Instant;
#[derive(Serialize, Deserialize, Clone, Debug)]
pub enum Tree {
    Leaf(String),
    Split(String, String, Box<Tree>, Box<Tree>),
}
impl Tree {
    pub fn lower(&self, p: &mut Plan) -> u64 {
        let prior = p.path("#");
        match self {
            Self::Leaf(w) if w == "#" => prior,
            Self::Leaf(w) => {
                let v = p.path(w);
                p.add("if_equal", 0, &[INPUT, v, v, v, prior])
            }
            Self::Split(a, b, y, n) => {
                let i = p.path(a);
                let j = p.path(b);
                let l = y.lower(p);
                let r = n.lower(p);
                p.add("if_equal", 0, &[INPUT, i, j, l, r])
            }
        }
    }
}
#[derive(Serialize, Deserialize, Clone)]
pub struct Limits {
    pub path: usize,
    pub compare: usize,
    pub depth: usize,
    pub gain: usize,
    pub branch: usize,
}
#[derive(Serialize, Deserialize, Default)]
pub struct Stats {
    pub hits: usize,
    pub comparisons: usize,
    pub choices: usize,
    pub us: u128,
    pub leaves: usize,
    pub distinct: usize,
    pub candidates: usize,
}
pub struct Columns {
    pub paths: Vec<String>,
    pub values: Vec<Vec<u32>>,
    pub prior: u32,
    pub us: u128,
}
impl Columns {
    pub fn paths(path: usize) -> Vec<String> {
        let mut w = vec!["#".to_string()];
        w.extend(words(path, "LRPN"));
        w
    }
}
type Bits = Vec<u64>;
fn bits(xs: impl Iterator<Item = bool>, n: usize) -> Bits {
    let mut b = vec![0; n.div_ceil(64)];
    for (i, v) in xs.enumerate() {
        b[i / 64] |= (v as u64) << (i % 64)
    }
    b
}
fn count(x: &[u64], mask: &[u64]) -> usize {
    x.iter()
        .zip(mask)
        .map(|(a, b)| (a & b).count_ones() as usize)
        .sum()
}
struct Tests<'a> {
    leaves: Vec<(usize, Bits)>,
    predicates: Vec<(usize, usize, Bits)>,
    paths: &'a [String],
    limits: &'a Limits,
}
impl Tests<'_> {
    fn split(&self, mask: Bits, size: usize, depth: usize, z: &mut Stats) -> Tree {
        let mut best = (0, 0);
        let mut base = vec![];
        for (i, m) in &self.leaves {
            let n = count(&mask, m);
            base.push(n);
            if best.1 < n {
                best = (*i, n)
            }
        }
        let mut threshold = best.1 + self.limits.gain;
        let mut chosen = None;
        if depth > 0 && size >= self.limits.branch * 2 {
            for (k, (_, _, test)) in self.predicates.iter().enumerate() {
                let a = count(&mask, test);
                z.comparisons += 1;
                if a < self.limits.branch || size - a < self.limits.branch {
                    continue;
                }
                let mut left = 0;
                let mut right = 0;
                for ((_, hits), &full) in self.leaves.iter().zip(&base) {
                    if full <= left.min(right) {
                        continue;
                    }
                    let l = hits
                        .iter()
                        .zip(&mask)
                        .zip(test)
                        .map(|((x, y), t)| (x & y & t).count_ones() as usize)
                        .sum::<usize>();
                    left = left.max(l);
                    right = right.max(full - l);
                    z.choices += 1
                }
                if left + right >= threshold {
                    threshold = left + right + 1;
                    chosen = Some((k, a))
                }
            }
        }
        if let Some((i, a)) = chosen {
            let (l, r, cond) = &self.predicates[i];
            let yes = mask.iter().zip(cond).map(|(x, c)| x & c).collect();
            let no = mask.iter().zip(cond).map(|(x, c)| x & !c).collect();
            let y = self.split(yes, a, depth - 1, z);
            let n = self.split(no, size - a, depth - 1, z);
            Tree::Split(
                self.paths[*l].clone(),
                self.paths[*r].clone(),
                Box::new(y),
                Box::new(n),
            )
        } else {
            z.hits += best.1;
            z.leaves += 1;
            Tree::Leaf(self.paths[best.0].clone())
        }
    }
}
pub fn fit(b: &Columns, target: &[u32], l: &Limits, fixed: bool) -> (Tree, Stats) {
    use std::collections::BTreeSet;
    let now = Instant::now();
    let n = target.len();
    let mut z = Stats::default();
    let mut seen = BTreeSet::new();
    let mut leaves = vec![];
    let mut predicates = vec![];
    let mut valid = vec![];
    for (i, v) in b.values.iter().enumerate() {
        let k = &b.paths[i];
        if fixed && k.contains(['P', 'N']) {
            continue;
        }
        let m = bits(
            v.iter()
                .zip(target)
                .map(|(&w, &y)| if w == 0 { b.prior == y } else { w == y }),
            n,
        );
        if seen.insert(m.clone()) {
            leaves.push((i, m))
        }
        if k.len() <= l.compare && v.iter().any(|&x| x != 0) {
            valid.push(i)
        }
    }
    seen.clear();
    if l.depth > 0 {
        for &i in &valid {
            for &j in valid.iter().take_while(|&&j| j <= i) {
                let v = bits(
                    b.values[i]
                        .iter()
                        .zip(&b.values[j])
                        .map(|(&a, &b)| a != 0 && a == b),
                    n,
                );
                z.candidates += 1;
                if seen.insert(v.clone()) {
                    predicates.push((i, j, v))
                }
            }
        }
    }
    let t = Tests {
        leaves,
        predicates,
        limits: l,
        paths: &b.paths,
    };
    z.distinct = t.predicates.len();
    let out = t.split(bits((0..n).map(|_| true), n), n, l.depth, &mut z);
    z.us = now.elapsed().as_micros();
    (out, z)
}
