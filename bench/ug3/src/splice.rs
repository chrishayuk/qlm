//! Factorized one-interval revision of an unknown sequence of acquired names.
//! Generalises the singleton inverse-image case. Inference uses the resolved E.
use crate::{
    course::{flat, Word},
    graph::*,
    revise::effects,
};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, time::Instant};
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Rewrite {
    pub left: Word,
    pub name: usize,
    pub start: usize,
    pub stop: usize,
    pub fill: usize,
    pub right: Word,
}
impl Rewrite {
    pub fn code(&self, ops: &[E], patched: bool) -> Word {
        let mut w = vec![];
        for &i in &self.left {
            w.extend(flat(&ops[i]))
        }
        let a = flat(&ops[self.name]);
        if patched {
            w.extend(&a[..self.start]);
            if self.fill < ops.len() {
                w.extend(flat(&ops[self.fill]))
            }
            w.extend(&a[self.stop..])
        } else {
            w.extend(&a)
        }
        for &i in &self.right {
            w.extend(flat(&ops[i]))
        }
        w
    }
}
#[derive(Default, Serialize, Deserialize, Debug)]
pub struct Outcome {
    pub program: Option<Rewrite>,
    pub checked: u64,
    pub full: u64,
    pub query: usize,
    pub inserts: usize,
    pub shifts: usize,
    pub peak: usize,
    pub hits: u64,
    pub halt: String,
    pub depth: usize,
    pub setup_us: u128,
    pub us: u128,
    pub nodes: u64,
}
fn apply(m: &[u32], v: &mut [u32]) {
    for a in v {
        *a = m[*a as usize]
    }
}
fn invert(m: &[u32]) -> Option<Map> {
    let mut u = vec![0; m.len()];
    for (i, &j) in m.iter().enumerate().skip(1) {
        if j == 0 || u[j as usize] != 0 {
            return None;
        }
        u[j as usize] = i as u32
    }
    Some(u)
}
struct Axis {
    letters: Vec<Map>,
    actions: Vec<Map>,
    zero: Map,
}
impl Axis {
    fn inverted(&self, b: &Batch) -> Option<Self> {
        let mut zero = vec![];
        for (r, &(lo, hi)) in b.limits.iter().enumerate() {
            let mut ok = (lo..hi).filter(|&i| b.values[i] == b.y[r]);
            zero.push(ok.next()? as u32);
            if ok.next().is_some() {
                return None;
            }
        }
        Some(Self {
            letters: self
                .letters
                .iter()
                .map(|m| invert(m))
                .collect::<Option<_>>()?,
            actions: self
                .actions
                .iter()
                .map(|m| invert(m))
                .collect::<Option<_>>()?,
            zero,
        })
    }
    fn layer(&self, depth: usize) -> Vec<Map> {
        let mut v = vec![self.zero.clone()];
        for _ in 0..depth {
            v = v
                .iter()
                .flat_map(|x| {
                    self.actions.iter().map(move |m| {
                        let mut y = x.clone();
                        apply(m, &mut y);
                        y
                    })
                })
                .collect()
        }
        v
    }
}
fn decode(mut j: usize, l: usize, k: usize, backward: bool) -> Word {
    let mut w: Word = (0..l)
        .map(|_| {
            let a = j % k;
            j /= k;
            a
        })
        .collect();
    if !backward {
        w.reverse()
    }
    w
}
struct Sweep<'a> {
    f: &'a Axis,
    b: &'a Axis,
    left: Vec<Map>,
    right: Vec<Map>,
    l: usize,
    r: usize,
    mirror: bool,
}
impl Sweep<'_> {
    fn solve(
        &self,
        name: usize,
        a: &Word,
        s: &mut Outcome,
        cap: usize,
    ) -> Result<(), &'static str> {
        let k = self.f.actions.len();
        let n = a.len();
        let need = (n + 1) * (self.right.len() + self.left.len() * (k + 1));
        if need > cap - s.query - s.inserts {
            return Err("postings");
        }
        let mut seq = a.clone();
        if self.mirror {
            seq.reverse()
        }
        let mut rows = vec![self.left.clone()];
        for &p in &seq {
            let mut next = rows.last().unwrap().clone();
            for v in &mut next {
                apply(&self.f.letters[p], v);
                s.shifts += 1
            }
            rows.push(next)
        }
        let mut v = self.right.clone();
        let mut index = HashMap::<Map, (u64, usize, usize)>::new();
        let mut probe = vec![];
        for i in (0..=n).rev() {
            for (t, y) in v.iter_mut().enumerate() {
                if i < n {
                    apply(&self.b.letters[seq[i]], y);
                    s.shifts += 1
                }
                let entry = index.entry(y.clone()).or_insert((0, t, i));
                entry.0 += 1;
                s.inserts += 1
            }
            for (p, x) in rows[i].iter().enumerate() {
                for fill in 0..=k {
                    probe.clone_from(x);
                    if fill < k {
                        apply(&self.f.actions[fill], &mut probe);
                        s.shifts += 1
                    }
                    s.query += 1;
                    if let Some(&(cnt, t, j)) = index.get(&probe) {
                        if s.program.is_none() {
                            let (left, right, start, stop) = if self.mirror {
                                (
                                    decode(t, self.r, k, false),
                                    decode(p, self.l, k, true),
                                    n - j,
                                    n - i,
                                )
                            } else {
                                (
                                    decode(p, self.l, k, false),
                                    decode(t, self.r, k, true),
                                    i,
                                    j,
                                )
                            };
                            s.program = Some(Rewrite {
                                left,
                                right,
                                start,
                                stop,
                                name,
                                fill,
                            })
                        }
                        s.hits += cnt
                    }
                }
            }
        }
        s.peak = s.peak.max(index.len());
        s.checked += self.left.len() as u64
            * self.right.len() as u64
            * (k + 1) as u64
            * ((n + 1) * (n + 2) / 2) as u64;
        Ok(())
    }
}
fn attempt(
    b: &Batch,
    ops: &[E],
    z: &mut Outcome,
    depth: usize,
    cap: usize,
    max_width: usize,
) -> Result<(), &'static str> {
    let clock = Instant::now();
    let (actions, nodes, _) = effects(b, ops);
    z.nodes = nodes;
    let f = Axis {
        letters: b.maps.clone(),
        actions,
        zero: b.q.iter().map(|&i| i as u32).collect(),
    };
    let g = f.inverted(b).ok_or("nonunique")?;
    let words = ops.iter().map(flat).collect::<Vec<_>>();
    let k = words.len();
    z.setup_us = clock.elapsed().as_micros();
    let cuts = words
        .iter()
        .map(|w| (w.len() + 1) * (w.len() + 2) / 2)
        .sum::<usize>();
    for d in 1..=depth {
        if k.checked_pow((d - 1) as u32).is_none_or(|v| v > max_width) {
            return Err("width");
        }
        z.depth = d;
        z.full += k.pow((d - 1) as u32) as u64 * d as u64 * cuts as u64 * (k + 1) as u64;
        for l in 0..d {
            let r = d - 1 - l;
            let (a, b, x, y) = if l <= r {
                (&f, &g, l, r)
            } else {
                (&g, &f, r, l)
            };
            let sweep = Sweep {
                f: a,
                b,
                left: a.layer(x),
                right: b.layer(y),
                l: x,
                r: y,
                mirror: l > r,
            };
            for (i, w) in words.iter().enumerate() {
                sweep.solve(i, w, z, cap)?
            }
        }
        assert_eq!(z.checked, z.full);
        if z.hits != 0 {
            return Ok(());
        }
    }
    Err("depth")
}
pub fn search(b: &Batch, ops: &[E], depth: usize, cap: usize, width: usize) -> Outcome {
    let t = Instant::now();
    let mut z = Outcome::default();
    if let Err(reason) = attempt(b, ops, &mut z, depth, cap, width) {
        z.halt = reason.into();
        z.program = None
    } else {
        z.halt = "fit".into()
    }
    z.us = t.elapsed().as_micros();
    z
}
