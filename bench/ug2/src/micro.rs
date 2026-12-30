//! Learn compositions of maps. Search never sees world depth, generator, or trace.
use crate::{chain_data::Example, data::Trial, graph::*, program::*};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BinaryHeap};
use std::time::Instant;

pub fn language() -> Vec<Code> {
    let mut ops = vec![Code::straight("L"), Code::straight("R")];
    for stride in [-2, -1, 1, 2] {
        for a in -1..=1 {
            for b in -1..=1 {
                for polarity in [false, true] {
                    let (yes, no) = if polarity {
                        (Decision::Stop, Decision::More)
                    } else {
                        (Decision::More, Decision::Stop)
                    };
                    ops.push(Code {
                        before: offset(stride),
                        jump: offset(stride),
                        after: String::new(),
                        guard: Decision::If(Atom { a, b }, Box::new(yes), Box::new(no)),
                    });
                }
            }
        }
    }
    ops.sort_by_key(|c| c.cost());
    ops
}
pub fn raw(xs: &[Example]) -> (V, Vec<usize>, Vec<u32>) {
    let (v, mut q, y) = Trial::assemble(&xs.iter().map(|x| x.seq.clone()).collect::<Vec<_>>());
    for (i, x) in q.iter_mut().zip(xs) {
        *i = *i + 1 - x.seq.text.len() + x.start
    }
    (v, q, y)
}
pub struct Index {
    pub q: Vec<usize>,
    pub labels: Vec<u32>,
    pub data: V,
    pub maps: BTreeMap<usize, Vec<u32>>,
    pub nodes: u64,
    pub edges: u64,
    pub us: u128,
}
impl Index {
    pub fn compile(xs: &[Example], ops: &[Code], allow: &[usize], bound: usize) -> Self {
        let timer = Instant::now();
        let (data, q, labels) = raw(xs);
        let mut maps = BTreeMap::new();
        let (mut nodes, mut edges) = (0, 0);
        for group in allow.chunks(12) {
            let mut p = Plan::default();
            let outputs = group
                .iter()
                .map(|&i| lower(&mut p, &ops[i], bound).output)
                .collect::<Vec<_>>();
            nodes += p.n;
            edges += p.edges;
            p.run(data.clone(), bound, |_, s| {
                for (&i, &id) in group.iter().zip(&outputs) {
                    maps.insert(i, s.value(0, id).unwrap().map().to_vec());
                }
            });
        }
        Self {
            q,
            labels,
            data,
            maps,
            nodes,
            edges,
            us: timer.elapsed().as_micros(),
        }
    }
    pub fn solve(
        &self,
        n: usize,
        allow: &[usize],
        budget: usize,
        depth: usize,
        weights: &[usize],
    ) -> Fit {
        self.layers(n, (allow, allow), budget, depth, weights)
    }
    pub fn layers(
        &self,
        n: usize,
        alphabets: (&[usize], &[usize]),
        budget: usize,
        depth: usize,
        weights: &[usize],
    ) -> Fit {
        let timer = Instant::now();
        let mut fit = Fit::default();
        use std::cmp::Reverse;
        let mut queue = BinaryHeap::new();
        let mut seen = BTreeMap::new();
        let input = self.q[..n].to_vec();
        queue.push(Reverse((0, 0, input.clone(), Vec::new())));
        seen.insert(input, 0);
        let mut next = Vec::with_capacity(n);
        let mut best = usize::MAX;
        'main: while let Some(Reverse((cost, _, state, word))) = queue.pop() {
            if cost + 1 >= best {
                break;
            }
            if cost > seen[&state] || word.len() >= depth {
                continue;
            }
            let allow = if word.is_empty() {
                alphabets.0
            } else {
                alphabets.1
            };
            for &i in allow {
                let score = cost + weights[i];
                if score >= best {
                    continue;
                }
                if fit.proposed >= budget {
                    fit.cut = true;
                    break 'main;
                }
                fit.proposed += 1;
                next.clear();
                for &j in &state {
                    let v = self.maps[&i][j] as usize;
                    fit.reads += 1;
                    if v == 0 {
                        break;
                    }
                    next.push(v)
                }
                if next.len() != n {
                    continue;
                }
                if seen.get(&next).is_some_and(|&w| w <= score) {
                    fit.merged += 1;
                    continue;
                }
                seen.insert(next.clone(), score);
                let mut new = word.clone();
                new.push(i);
                if next
                    .iter()
                    .zip(&self.labels)
                    .all(|(&j, &y)| self.data.data()[j][2] == y)
                {
                    fit.program = Some(new);
                    best = score;
                } else if new.len() < depth {
                    queue.push(Reverse((score, fit.proposed, next.clone(), new)))
                }
            }
        }
        fit.states = seen.len();
        fit.us = timer.elapsed().as_micros();
        fit
    }
}
#[derive(Default, Serialize, Deserialize, Clone)]
pub struct Fit {
    pub proposed: usize,
    pub reads: usize,
    pub states: usize,
    pub merged: usize,
    pub cut: bool,
    pub program: Option<Vec<usize>>,
    pub us: u128,
}
#[derive(Default, Serialize, Deserialize, Clone)]
pub struct Score {
    pub n: usize,
    pub correct: usize,
    pub refs: usize,
    pub trace: usize,
    pub null: usize,
    pub nodes: u64,
    pub edges: u64,
    pub us: u128,
    pub audited: usize,
    pub removed: usize,
    pub unaffected: usize,
    pub ran: usize,
    pub edit_count: usize,
    pub selected: Vec<usize>,
}
pub fn execute(
    xs: &[Example],
    ops: &[Code],
    program: Option<&[usize]>,
    bound: usize,
    audit: bool,
) -> Score {
    let timer = Instant::now();
    let mut z = Score {
        n: xs.len(),
        ..Default::default()
    };
    let Some(word) = program else {
        z.null = xs.len();
        return z;
    };
    let (data, q, _) = raw(xs);
    let mut p = Plan::default();
    let mut cache = BTreeMap::new();
    let mut path = vec![];
    let mut id = p.path("");
    for &i in word {
        let v = *cache
            .entry(i)
            .or_insert_with(|| lower(&mut p, &ops[i], bound).output);
        id = p.add("compose", 0, &[id, v]);
        if !ops[i].jump.is_empty() {
            path.push(id)
        }
    }
    z.nodes = p.n;
    z.edges = p.edges;
    p.run(data, bound, |g, s| {
        let read = |i| s.value(0, i).unwrap().map();
        let out = read(id).to_vec();
        for (&a, x) in q.iter().zip(xs) {
            let first = a - x.start;
            let t = out[a] as usize;
            let y = &x.seq;
            assert!(t == 0 || (first..first + y.text.len()).contains(&t));
            let ok = t == first + y.referent;
            z.selected.push(if t == 0 { 0 } else { t + 1 - first });
            z.null += usize::from(t == 0);
            z.refs += usize::from(ok);
            z.correct += usize::from(t != 0 && y.text[t - first] == y.goal);
            z.trace += usize::from(
                ok && path
                    .iter()
                    .map(|&i| read(i)[a] as usize)
                    .eq(y.trail.iter().map(|v| v + first)),
            )
        }
        if audit {
            let provenance = s.provenance(0, id);
            for &site in &path {
                if site == id {
                    continue;
                }
                let mut changed = s.value(0, site).unwrap().map().to_vec();
                for &a in q.iter().step_by(2) {
                    changed[a] = 0
                }
                s.probe(|pr| {
                    let run = pr.intervene(g, 0, site, Some(V::Map(changed))).unwrap();
                    z.ran += run.ran();
                    z.edit_count += 1;
                    let after = pr.value(0, id).unwrap().map();
                    for (u, &a) in q.iter().enumerate() {
                        if u % 2 == 1 {
                            assert_eq!(after[a], out[a]);
                            z.unaffected += 1
                        } else if out[a] != 0 {
                            z.audited += 1;
                            z.removed += usize::from(after[a] == 0)
                        }
                    }
                });
                assert_eq!(s.value(0, id).unwrap().map(), out);
                assert_eq!(s.provenance(0, id), provenance)
            }
        }
    });
    z.us = timer.elapsed().as_micros();
    z
}
