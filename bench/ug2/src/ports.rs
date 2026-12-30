//! Expression search over maps with tied or independently addressable ports.
use crate::{data::Trial, graph::*, program::*};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;
#[derive(Clone, Serialize, Deserialize, PartialEq, Eq, Ord, PartialOrd, Debug)]
pub enum Term {
    Start,
    Apply(usize, Box<Term>),
    Split(usize, Box<Term>, Box<Term>),
}
impl Term {
    pub fn splits(&self) -> usize {
        match self {
            Self::Start => 0,
            Self::Apply(_, j) => j.splits(),
            Self::Split(_, a, b) => 1 + a.splits() + b.splits(),
        }
    }
    pub fn read(&self, ops: &[Code]) -> bool {
        match self {
            Self::Start => false,
            Self::Apply(i, a) => !ops[*i].jump.is_empty() || a.read(ops),
            Self::Split(..) => true,
        }
    }
}
pub struct Tables {
    n: usize,
    starts: Vec<usize>,
    labels: Vec<u32>,
    values: Vec<[u32; 3]>,
    one: Vec<Vec<u32>>,
    two: Vec<Vec<u32>>,
    offset: Vec<(usize, usize, usize)>,
    pub us: u128,
    pub cells: usize,
    pub nodes: u64,
}
impl Tables {
    pub fn compile(xs: &[Trial], vocab: &[Code], bound: usize, chunk: usize) -> Self {
        Self::build(xs, vocab, bound, chunk, false)
    }
    pub fn build(xs: &[Trial], vocab: &[Code], bound: usize, chunk: usize, fast: bool) -> Self {
        let now = Instant::now();
        let mut one = vec![vec![0u32]; vocab.len()];
        let mut two = vec![vec![0u32]; vocab.len()];
        let mut offset = vec![];
        let mut cells = 0;
        let mut nodes = 0;
        let (raw, starts, labels) = Trial::assemble(xs);
        let mut base = 0;
        for block in xs.chunks(chunk) {
            let (v, _, _) = Trial::assemble(block);
            let mut p = Plan::default();
            p.path("");
            let a = p.add("axis0", 0, &[INPUT]);
            let b = p.add("axis1", 0, &[INPUT]);
            let mut unary = vec![];
            let mut binary = vec![];
            for c in vocab {
                if fast && !c.jump.is_empty() {
                    unary.push(None);
                    binary.push(Some(square(&mut p, c, bound, a, b)));
                } else {
                    unary.push(Some(lower(&mut p, c, bound).output));
                    binary.push(
                        (!c.jump.is_empty())
                            .then(|| lower_ports(&mut p, c, bound, Some((a, b))).output),
                    )
                }
            }
            nodes += p.n;
            p.run(v, bound, |_, s| {
                let val = |k| s.value(0, k).unwrap().map();
                for (i, id) in unary.iter().enumerate() {
                    let shift = |j: &u32| if *j == 0 { 0 } else { *j + base as u32 };
                    if let Some(j) = id {
                        one[i].extend(val(*j)[1..].iter().map(shift));
                    }
                    if let Some(dest) = binary[i] {
                        two[i].extend(val(dest)[1..].iter().map(shift))
                    }
                }
                for x in block {
                    let dim = x.text.len();
                    offset.push((base + 1, cells + 1, dim));
                    for (j, row) in binary.iter().enumerate() {
                        if row.is_some() {
                            for k in 0..dim {
                                let effect = two[j][cells + 1 + k * (dim + 1)];
                                if unary[j].is_none() {
                                    one[j].push(effect)
                                } else {
                                    assert_eq!(one[j][base + 1 + k], effect)
                                }
                            }
                        }
                    }
                    base += dim;
                    cells += dim * dim;
                }
            })
        }
        Self {
            n: xs.len(),
            starts,
            labels,
            values: raw.data().to_vec(),
            one,
            two,
            offset,
            cells,
            nodes,
            us: now.elapsed().as_micros(),
        }
    }
    pub fn parity(&self, other: &Self) -> usize {
        assert_eq!(self.offset, other.offset);
        assert_eq!(self.starts, other.starts);
        assert_eq!(self.values, other.values);
        assert_eq!(self.labels, other.labels);
        let mut checked = 0;
        for (a, b) in self
            .one
            .iter()
            .chain(&self.two)
            .zip(other.one.iter().chain(&other.two))
        {
            assert_eq!(a.len(), b.len());
            if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
                panic!("mismatch at cell {i} {} {}", a[i], b[i])
            }
            checked += a.len() - 1;
        }
        checked
    }
    fn read(&self, lane: usize, op: usize, a: usize, b: Option<usize>) -> usize {
        match b {
            None => self.one[op][a] as usize,
            Some(j) => {
                let (start, offset, width) = self.offset[lane];
                let pos = offset + (a - start) * width + (j - start);
                self.two[op][pos] as usize
            }
        }
    }
}
#[derive(Serialize, Deserialize, Clone, Default)]
pub struct Search {
    pub term: Option<Term>,
    pub attempts: usize,
    pub states: usize,
    pub duplicate: usize,
    pub reads: usize,
    pub cut: bool,
    pub layer: usize,
    pub us: u128,
}
struct State {
    term: Term,
    refs: Vec<usize>,
    splits: usize,
    read: bool,
}
struct Work<'a> {
    stats: Search,
    levels: Vec<Vec<usize>>,
    states: Vec<State>,
    seen: BTreeSet<Vec<usize>>,
    data: &'a Tables,
    ops: &'a [Code],
    limit: usize,
    n: usize,
}
impl Work<'_> {
    fn extend(&mut self, k: usize, op: usize, a: usize, b: Option<usize>) -> bool {
        if self.stats.attempts == self.limit {
            self.stats.cut = true;
            return true;
        }
        self.stats.attempts += 1;
        self.stats.layer = k;
        let mut values = Vec::with_capacity(self.n);
        let mut hit = true;
        for i in 0..self.n {
            let v = self.data.read(
                i,
                op,
                self.states[a].refs[i],
                b.map(|j| self.states[j].refs[i]),
            );
            self.stats.reads += 1;
            if v == 0 {
                return false;
            }
            values.push(v);
            hit &= self.data.values[v][2] == self.data.labels[i]
        }
        if !self.seen.insert(values.clone()) {
            self.stats.duplicate += 1;
            return false;
        }
        let left = Box::new(self.states[a].term.clone());
        let term = if let Some(j) = b {
            Term::Split(op, left, Box::new(self.states[j].term.clone()))
        } else {
            Term::Apply(op, left)
        };
        if hit {
            self.stats.term = Some(term);
            return true;
        }
        self.levels[k].push(self.states.len());
        self.states.push(State {
            read: term.read(self.ops),
            splits: term.splits(),
            term,
            refs: values,
        });
        false
    }
}
pub fn search(
    data: &Tables,
    ops: &[Code],
    mode: &str,
    n: usize,
    depth: usize,
    budget: usize,
) -> Search {
    let now = Instant::now();
    assert!(n > 0 && n <= data.n);
    let mut levels = vec![vec![]; depth + 1];
    levels[0].push(0);
    let anchor = data.starts[..n].to_vec();
    let mut w = Work {
        stats: Search::default(),
        levels,
        states: vec![State {
            term: Term::Start,
            refs: anchor.clone(),
            read: false,
            splits: 0,
        }],
        seen: BTreeSet::from([anchor]),
        data,
        ops,
        limit: budget,
        n,
    };
    'layers: for k in 1..=depth {
        for i in 0..w.levels[k - 1].len() {
            let a = w.levels[k - 1][i];
            for op in 0..ops.len() {
                if w.extend(k, op, a, None) {
                    break 'layers;
                }
            }
        }
        if mode == "tied" {
            continue;
        }
        for x in 0..k {
            let y = k - 1 - x;
            for i in 0..w.levels[x].len() {
                let a = w.levels[x][i];
                for j in 0..w.levels[y].len() {
                    let b = w.levels[y][j];
                    if a == b
                        || (mode == "shifts" && w.states[b].read)
                        || (mode == "single" && (w.states[a].splits + w.states[b].splits > 0))
                    {
                        continue;
                    }
                    for (op, c) in ops.iter().enumerate() {
                        if c.jump.is_empty() {
                            continue;
                        }
                        if w.extend(k, op, a, Some(b)) {
                            break 'layers;
                        }
                    }
                }
            }
        }
    }
    w.stats.states = w.seen.len();
    w.stats.us = now.elapsed().as_micros();
    w.stats
}
#[derive(Default)]
struct Emit {
    plan: Plan,
    cache: BTreeMap<Term, u64>,
    maps: BTreeMap<usize, u64>,
    ports: Vec<u64>,
}
impl Emit {
    fn build(&mut self, t: &Term, ops: &[Code], bound: usize) -> u64 {
        if let Some(&id) = self.cache.get(t) {
            return id;
        }
        let id = match t {
            Term::Start => self.plan.path(""),
            Term::Apply(i, arg) => {
                let a = self.build(arg, ops, bound);
                let m = *self
                    .maps
                    .entry(*i)
                    .or_insert_with(|| lower(&mut self.plan, &ops[*i], bound).output);
                self.plan.add("compose", 0, &[a, m])
            }
            Term::Split(i, left, right) => {
                let x = self.build(left, ops, bound);
                let y = self.build(right, ops, bound);
                let identity = self.plan.path("");
                let wire = self.plan.add("compose", 0, &[y, identity]);
                self.ports.push(wire);
                lower_ports(&mut self.plan, &ops[*i], bound, Some((x, wire))).output
            }
        };
        self.cache.insert(t.clone(), id);
        id
    }
}
#[derive(Serialize, Default, Clone)]
pub struct ResultRow {
    pub refs: usize,
    pub hits: usize,
    pub n: usize,
    pub missing: usize,
    pub predictions: Vec<usize>,
    pub ports: usize,
    pub removed: usize,
    pub retained: usize,
    pub touched: usize,
    pub ran: usize,
    pub nodes: u64,
    pub edges: u64,
    pub us: u128,
}
pub fn run(xs: &[Trial], ops: &[Code], t: Option<&Term>, bound: usize, probe: bool) -> ResultRow {
    let timer = Instant::now();
    let mut r = ResultRow {
        n: xs.len(),
        ..Default::default()
    };
    let Some(t) = t else {
        r.missing = xs.len();
        return r;
    };
    let mut e = Emit::default();
    let id = e.build(t, ops, bound);
    let (v, starts, _) = Trial::assemble(xs);
    r.nodes = e.plan.n;
    r.edges = e.plan.edges;
    e.plan.run(v, bound, |g, s| {
        let values = s.value(0, id).unwrap().map().to_vec();
        for (x, &q) in xs.iter().zip(&starts) {
            let k = values[q] as usize;
            assert!(k == 0 || (k <= q && q - k < x.text.len()));
            let j = if k == 0 { 0 } else { x.text.len() - (q - k) };
            r.predictions.push(j);
            r.missing += usize::from(j == 0);
            r.refs += usize::from(j == x.referent + 1);
            r.hits += usize::from(j > 0 && x.text[j - 1] == x.goal)
        }
        if !probe {
            return;
        }
        let proof = s.provenance(0, id);
        for &port in &e.ports {
            let mut edited = s.value(0, port).unwrap().map().to_vec();
            for &q in starts.iter().step_by(2) {
                edited[q] = 0
            }
            s.probe(|pr| {
                let tr = pr.intervene(g, 0, port, Some(V::Map(edited))).unwrap();
                r.ran += tr.ran();
                r.ports += 1;
                let after = pr.value(0, id).unwrap().map();
                for (i, &q) in starts.iter().enumerate() {
                    if i % 2 == 0 && values[q] != 0 {
                        r.touched += 1;
                        r.removed += usize::from(after[q] == 0)
                    }
                    if i % 2 == 1 {
                        assert_eq!(after[q], values[q]);
                        r.retained += 1
                    }
                }
            });
            assert_eq!(s.value(0, id).unwrap().map(), values);
            assert_eq!(s.provenance(0, id), proof)
        }
    });
    r.us = timer.elapsed().as_micros();
    r
}
