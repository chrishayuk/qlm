//! Positive-length programs. Forward states retain addresses. Backward states
//! retain all positions compatible with the observed value (including null).
//! A history is a path through layered parent links on BOTH sides of a join.
use crate::{graph::*, revise::effects};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, hash::Hash, time::Instant};
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Limit {
    pub depth: usize,
    pub fast: bool,
    pub states: usize,
    pub links: usize,
    pub pages: usize,
    pub checks: usize,
}
#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct Log {
    pub length: usize,
    pub keyed: bool,
    pub forward: usize,
    pub backward: usize,
    pub matches: u64,
    pub pairs: usize,
    pub pages: usize,
    pub checks: usize,
    pub visits: usize,
    pub expand_us: u128,
    pub index_us: u128,
    pub join_us: u128,
}
#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct Fit {
    pub solution: Option<E>,
    pub first: Vec<usize>,
    pub last: Vec<usize>,
    pub halt: String,
    pub prep_us: u128,
    pub us: u128,
    pub plan: u64,
    pub dependencies: u64,
    pub log: Vec<Log>,
    pub states: usize,
    pub links: usize,
    pub signature_bytes: usize,
    pub trials: usize,
    pub checks: usize,
}
#[derive(Debug)]
struct State<T> {
    sig: T,
    parents: Vec<(usize, usize)>,
    count: u64,
}
struct Side<T>(Vec<Vec<State<T>>>);
impl<T: Hash + Eq + Clone> Side<T> {
    fn new(sig: T) -> Self {
        Self(vec![vec![State {
            sig,
            parents: vec![],
            count: 1,
        }]])
    }
    fn top(&self) -> &[State<T>] {
        self.0.last().unwrap()
    }
    fn extend(
        &mut self,
        n: usize,
        lim: Limit,
        s: &mut Fit,
        f: impl Fn(&T, usize) -> Option<T>,
    ) -> Result<(), &'static str> {
        let mut index = HashMap::<T, usize>::new();
        let mut next = Vec::<State<T>>::new();
        for (i, g) in self.top().iter().enumerate() {
            for a in 0..n {
                if s.trials == lim.links {
                    return Err("links");
                }
                s.trials += 1;
                let Some(sig) = f(&g.sig, a) else {
                    continue;
                };
                let j = if let Some(&j) = index.get(&sig) {
                    j
                } else {
                    if s.states == lim.states {
                        return Err("states");
                    }
                    let j = next.len();
                    index.insert(sig.clone(), j);
                    s.states += 1;
                    next.push(State {
                        sig,
                        parents: vec![],
                        count: 0,
                    });
                    j
                };
                next[j].parents.push((i, a));
                next[j].count = next[j].count.checked_add(g.count).ok_or("counts")?;
                s.links += 1;
            }
        }
        self.0.push(next);
        Ok(())
    }
    fn trace(&self, mut j: usize, mut rank: u64) -> Vec<usize> {
        let mut word = vec![];
        for d in (1..self.0.len()).rev() {
            assert!(rank < self.0[d][j].count);
            for &(i, a) in &self.0[d][j].parents {
                let n = self.0[d - 1][i].count;
                if rank < n {
                    word.push(a);
                    j = i;
                    break;
                }
                rank -= n;
            }
        }
        word
    }
}
type Left = Side<Vec<u32>>;
type Right = Side<Vec<u128>>;
fn accept(b: &Batch) -> Vec<u128> {
    b.limits
        .iter()
        .enumerate()
        .map(|(r, &(lo, hi))| {
            assert!(hi - lo <= 127);
            let mut m = u128::from(b.y[r] == 0);
            for j in lo..hi {
                if b.values[j] == b.y[r] {
                    m |= 1 << (j - lo + 1)
                }
            }
            m
        })
        .collect()
}
fn reverse(b: &Batch, v: &[u128], map: &[u32]) -> Vec<u128> {
    b.limits
        .iter()
        .enumerate()
        .map(|(r, &(lo, hi))| {
            let m = v[r];
            if m == 0 {
                return 0;
            }
            let mut w = m & 1;
            for (j, &target) in map[lo..hi].iter().enumerate() {
                let k = if target == 0 {
                    0
                } else {
                    target as usize + 1 - lo
                };
                w |= ((m >> k) & 1) << (j + 1)
            }
            w
        })
        .collect()
}
fn combine(l: &Left, r: &Right, i: usize, j: usize, end: bool) -> Vec<usize> {
    let mut a = l.trace(i, if end { l.top()[i].count - 1 } else { 0 });
    a.reverse();
    a.extend(r.trace(j, if end { r.top()[j].count - 1 } else { 0 }));
    a
}
pub fn chain(ops: &[E], word: &[usize]) -> E {
    word.iter()
        .map(|&i| ops[i].clone())
        .reduce(|a, b| a.link(&b, false))
        .unwrap()
}
struct Join<'a> {
    b: &'a Batch,
    left: &'a Left,
    right: &'a Right,
    lim: Limit,
}
impl Join<'_> {
    fn find(&self, row: &mut Log, s: &mut Fit) -> Result<(), &'static str> {
        let (b, l, r) = (self.b, self.left, self.right);
        let t = Instant::now();
        if self.lim.fast
            && r.top()
                .iter()
                .all(|n| n.sig.iter().all(|m| m.is_power_of_two()))
        {
            row.keyed = true;
            row.pages = r.top().len() * b.q.len().div_ceil(2);
            if row.pages > self.lim.pages {
                return Err("index");
            }
            let mut index = HashMap::<Vec<u32>, usize>::new();
            for (j, node) in r.top().iter().enumerate() {
                let key = node
                    .sig
                    .iter()
                    .enumerate()
                    .map(|(h, m)| {
                        let a = m.trailing_zeros();
                        if a == 0 {
                            0
                        } else {
                            b.limits[h].0 as u32 - 1 + a
                        }
                    })
                    .collect();
                assert!(index.insert(key, j).is_none())
            }
            row.index_us = t.elapsed().as_micros();
            let clock = Instant::now();
            let mut last = None;
            for (i, p) in l.top().iter().enumerate() {
                if s.checks == self.lim.checks {
                    return Err("checks");
                }
                row.checks += 1;
                s.checks += 1;
                row.visits += 1;
                if let Some(&j) = index.get(&p.sig) {
                    row.pairs += 1;
                    if last.is_none() {
                        s.first = combine(l, r, i, j, false)
                    }
                    last = Some((i, j));
                    let cnt = p.count.checked_mul(r.top()[j].count).ok_or("counts")?;
                    row.matches = row.matches.checked_add(cnt).ok_or("counts")?;
                }
            }
            if let Some((i, j)) = last {
                s.last = combine(l, r, i, j, true)
            }
            row.join_us = clock.elapsed().as_micros();
            return Ok(());
        }
        let w = r.top().len().div_ceil(64);
        let n = b.values.len() + b.y.len() - 1;
        row.pages = n.checked_mul(w).ok_or("index")?;
        if row.pages > self.lim.pages {
            return Err("index");
        }
        let mut pages = vec![0_u64; row.pages];
        for (j, node) in r.top().iter().enumerate() {
            for (h, &mask) in node.sig.iter().enumerate() {
                let base = b.limits[h].0 - 1 + h;
                let mut rest = mask;
                while rest != 0 {
                    let k = rest.trailing_zeros() as usize;
                    pages[(base + k) * w + j / 64] |= 1 << (j % 64);
                    rest &= rest - 1;
                }
            }
        }
        row.index_us = t.elapsed().as_micros();
        let clock = Instant::now();
        let mut last = None;
        let mut offsets = vec![0; b.q.len()];
        for (i, p) in l.top().iter().enumerate() {
            for (h, &a) in p.sig.iter().enumerate() {
                offsets[h] = (if a == 0 {
                    b.limits[h].0 - 1
                } else {
                    a as usize
                } + h)
                    * w;
            }
            for block in 0..w {
                let mut active = !0u64;
                for &offset in &offsets {
                    if s.checks == self.lim.checks {
                        return Err("checks");
                    }
                    row.checks += 1;
                    s.checks += 1;
                    active &= pages[offset + block];
                    if active == 0 {
                        break;
                    }
                }
                row.visits += 1;
                while active != 0 {
                    let j = block * 64 + active.trailing_zeros() as usize;
                    active &= active - 1;
                    row.pairs += 1;
                    if last.is_none() {
                        s.first = combine(l, r, i, j, false)
                    }
                    last = Some((i, j));
                    let cnt = p.count.checked_mul(r.top()[j].count).ok_or("counts")?;
                    row.matches = row.matches.checked_add(cnt).ok_or("counts")?;
                }
            }
        }
        if let Some((i, j)) = last {
            s.last = combine(l, r, i, j, true)
        }
        row.join_us = clock.elapsed().as_micros();
        Ok(())
    }
}
pub fn learn(b: &Batch, ops: &[E], lim: Limit) -> Fit {
    let start = Instant::now();
    assert!(!ops.is_empty() && (1..=48).contains(&lim.depth) && lim.states >= 2);
    let (maps, plan, dependencies) = effects(b, ops);
    let mut l = Left::new(b.q.iter().map(|&j| j as u32).collect());
    let mut r = Right::new(accept(b));
    let mut s = Fit {
        plan,
        dependencies,
        states: 2,
        signature_bytes: b.y.len() * 20,
        prep_us: start.elapsed().as_micros(),
        halt: "depth".into(),
        ..Fit::default()
    };
    for length in 1..=lim.depth {
        let t = Instant::now();
        let old = s.states;
        let forward = length % 2 == 1;
        let res = if forward {
            l.extend(maps.len(), lim, &mut s, |v, a| {
                let v: Vec<_> = v.iter().map(|&x| maps[a][x as usize]).collect();
                if lim.fast && v.iter().zip(&b.y).any(|(&x, &y)| x == 0 && y != 0) {
                    None
                } else {
                    Some(v)
                }
            })
        } else {
            r.extend(maps.len(), lim, &mut s, |v, a| {
                let u = reverse(b, v, &maps[a]);
                if lim.fast && u.contains(&0) {
                    None
                } else {
                    Some(u)
                }
            })
        };
        s.signature_bytes += (s.states - old) * b.y.len() * if forward { 4 } else { 16 };
        if let Err(reason) = res {
            s.halt = reason.into();
            break;
        }
        let mut row = Log {
            length,
            forward: l.top().len(),
            backward: r.top().len(),
            expand_us: t.elapsed().as_micros(),
            ..Log::default()
        };
        if let Err(reason) = (Join {
            b,
            left: &l,
            right: &r,
            lim,
        })
        .find(&mut row, &mut s)
        {
            s.halt = reason.into();
            s.first.clear();
            break;
        }
        let got = row.matches > 0;
        s.log.push(row);
        if l.top().is_empty() || r.top().is_empty() {
            s.halt = "impossible".into();
            break;
        }
        if got {
            s.solution = Some(chain(ops, &s.first));
            s.halt = "fit".into();
            break;
        }
    }
    s.us = start.elapsed().as_micros();
    s
}
