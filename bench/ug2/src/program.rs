use crate::{data::Trial, graph::*};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, time::Instant};
#[derive(Clone, Serialize, Deserialize, Debug, PartialEq, Eq, Ord, PartialOrd)]
pub struct Atom {
    pub a: i8,
    pub b: i8,
}
#[derive(Clone, Serialize, Deserialize, Debug, PartialEq, Eq, Ord, PartialOrd)]
pub enum Decision {
    Stop,
    More,
    If(Atom, Box<Decision>, Box<Decision>),
}
impl Decision {
    pub fn tests(&self) -> usize {
        match self {
            Self::If(_, y, n) => 1 + y.tests() + n.tests(),
            _ => 0,
        }
    }
    pub fn nodes(&self) -> usize {
        match self {
            Self::If(a, y, n) => {
                1 + (a.a.unsigned_abs() + a.b.unsigned_abs()) as usize + y.nodes() + n.nodes()
            }
            _ => 0,
        }
    }
}
#[derive(Clone, Serialize, Deserialize, Debug, PartialEq, Eq, Ord, PartialOrd)]
pub struct Code {
    pub before: String,
    pub jump: String,
    pub after: String,
    pub guard: Decision,
}
impl Code {
    pub fn straight(path: &str) -> Self {
        Self {
            before: path.into(),
            jump: String::new(),
            after: String::new(),
            guard: Decision::Stop,
        }
    }
    pub fn cost(&self) -> usize {
        self.before.len()
            + self.jump.len()
            + self.after.len()
            + self.guard.nodes()
            + usize::from(!self.jump.is_empty())
    }
}
pub fn offset(n: i8) -> String {
    if n < 0 {
        "L".repeat((-n) as usize)
    } else {
        "R".repeat(n as usize)
    }
}
fn branch(p: &mut Plan, d: &Decision, cursor: u64, miss: u64, source: Option<u64>) -> u64 {
    match d {
        Decision::Stop => cursor,
        Decision::More => miss,
        Decision::If(a, y, n) => {
            let lhs = p.path(&offset(a.a));
            let rhs = p.path(&offset(a.b));
            let rhs = if let Some(anchor) = source {
                p.add("compose", 0, &[anchor, rhs])
            } else {
                rhs
            };
            let moved = p.add("compose", 0, &[cursor, lhs]);
            let yes = branch(p, y, cursor, miss, source);
            let no = branch(p, n, cursor, miss, source);
            p.add("if_equal", 0, &[INPUT, moved, rhs, yes, no])
        }
    }
}
pub struct Built {
    pub visits: Vec<u64>,
    pub selected: u64,
    pub output: u64,
}
pub fn lower(p: &mut Plan, c: &Code, bound: usize) -> Built {
    lower_ports(p, c, bound, None)
}
pub fn lower_ports(p: &mut Plan, c: &Code, bound: usize, ports: Option<(u64, u64)>) -> Built {
    assert!(bound > 0);
    let first = p.path(&c.before);
    let first = if let Some((from, _)) = ports {
        p.add("compose", 0, &[from, first])
    } else {
        first
    };
    if c.jump.is_empty() {
        assert_eq!(c.guard, Decision::Stop);
        assert!(c.after.is_empty());
        return Built {
            visits: vec![],
            selected: first,
            output: first,
        };
    }
    let mut visits = vec![first];
    let op = p.path(&c.jump);
    for _ in 1..bound {
        let last = *visits.last().unwrap();
        visits.push(p.add("compose", 0, &[last, op]));
    }
    let mut sel = if ports.is_some() {
        p.add("null_like", 0, &[first])
    } else {
        p.add("none", 0, &[INPUT])
    };
    for &cursor in visits.iter().rev() {
        sel = branch(p, &c.guard, cursor, sel, ports.map(|(_, a)| a))
    }
    let ret = p.path(&c.after);
    let out = p.add("compose", 0, &[sel, ret]);
    Built {
        visits,
        selected: sel,
        output: out,
    }
}
#[derive(Default, Clone, Serialize, Deserialize)]
pub struct Grade {
    pub n: usize,
    pub hits: usize,
    pub refs: usize,
    pub trace: usize,
    pub aligned: usize,
    pub missing: usize,
    pub nodes: u64,
    pub edges: u64,
    pub us: u128,
    pub pred: Vec<usize>,
    pub interventions: usize,
    pub affected: usize,
    pub redirected: usize,
    pub unaffected: usize,
    pub restored: usize,
    pub ran: usize,
    pub revoke: usize,
    pub sham: usize,
    pub audit_n: usize,
    pub edited_ran: usize,
    pub changed: usize,
}
pub fn evaluate(xs: &[Trial], code: Option<&Code>, bound: usize, audit: bool) -> Grade {
    let now = Instant::now();
    let mut z = Grade {
        n: xs.len(),
        ..Default::default()
    };
    let Some(c) = code else {
        z.missing = xs.len();
        return z;
    };
    let (val, qs, _) = Trial::assemble(xs);
    let mut p = Plan::default();
    let b = lower(&mut p, c, bound);
    z.nodes = p.n;
    z.edges = p.edges;
    p.run(val, bound, |g, s| {
        let read = |id| s.value(0, id).unwrap().map();
        let data = s.value(0, INPUT).unwrap().data();
        let predicted = read(b.output).to_vec();
        for ((&q, &j), x) in qs.iter().zip(qs.iter().map(|&i| &predicted[i])).zip(xs) {
            let start = q + 1 - x.text.len();
            let at = j as usize;
            assert!(at == 0 || (start..=q).contains(&at));
            z.pred.push(if at == 0 { 0 } else { at + 1 - start });
            z.missing += usize::from(at == 0);
            z.hits += usize::from(at != 0 && data[at][2] == x.goal);
            z.refs += usize::from(x.goal != 0 && at == start + x.referent);
            if at == start + x.referent && !b.visits.is_empty() {
                let mut history = vec![];
                for &id in &b.visits {
                    let pos = read(id)[q];
                    if pos == 0 {
                        break;
                    }
                    history.push(pos as usize - start);
                    if pos == read(b.selected)[q] {
                        break;
                    }
                }
                z.trace += usize::from(history == x.trail);
                z.aligned += usize::from(
                    history
                        .iter()
                        .skip_while(|&&i| i >= x.text.len() - 3)
                        .eq(x.trail.iter()),
                )
            }
        }
        if audit {
            let proof = s.provenance(0, b.output);
            z.audit_n = xs.len();
            for revoke in [false, true] {
                let mut edited = s.value(0, INPUT).unwrap().data().to_vec();
                let mut expected = vec![];
                for (&q, x) in qs.iter().zip(xs) {
                    let start = q + 1 - x.text.len();
                    assert!(x.other > 0 && x.sham != x.revoke);
                    edited[start + if revoke { x.revoke } else { x.sham }][2] = u32::MAX;
                    expected.push(if revoke {
                        (start + x.other) as u32
                    } else {
                        predicted[q]
                    });
                }
                s.probe(|pr| {
                    let counter = pr.intervene(g, 0, INPUT, Some(V::Data(edited))).unwrap();
                    z.edited_ran += counter.ran();
                    let out = pr.value(0, b.output).unwrap().map();
                    for (&q, want) in qs.iter().zip(expected) {
                        if revoke {
                            z.changed += usize::from(predicted[q] != out[q]);
                            z.revoke += usize::from(out[q] == want)
                        } else {
                            z.sham += usize::from(out[q] == want)
                        }
                    }
                });
                assert_eq!(s.value(0, b.output).unwrap().map(), &predicted);
                assert_eq!(s.provenance(0, b.output), proof);
            }
        }
        if !audit || b.visits.is_empty() {
            return;
        }
        let proof = s.provenance(0, b.output);
        let original = s.value(0, b.selected).unwrap().clone();
        let mut changed = original.map().to_vec();
        let mut controls = vec![];
        for (i, (&q, x)) in qs.iter().zip(xs).enumerate() {
            let start = q + 1 - x.text.len();
            if i % 2 == 0 && x.other > 0 && c.after.bytes().all(|o| o == b'L' || o == b'R') {
                let delta = c
                    .after
                    .bytes()
                    .map(|o| if o == b'L' { -1isize } else { 1 })
                    .sum::<isize>();
                if let Some(from) = (start + x.other).checked_add_signed(-delta) {
                    if (start..=q).contains(&from) {
                        changed[q] = from as u32;
                        if predicted[q] as usize != start + x.other {
                            z.affected += 1;
                            controls.push((q, (start + x.other) as u32, true));
                            continue;
                        }
                    }
                }
            }
            changed[q] = original.map()[q];
            controls.push((q, predicted[q], false));
        }
        for remove in [false, true] {
            let mut edit = changed.clone();
            if remove {
                for &j in &qs {
                    edit[j] = 0
                }
            }
            s.probe(|probe| {
                let tr = probe
                    .intervene(g, 0, b.selected, Some(V::Map(edit)))
                    .unwrap();
                let out = probe.value(0, b.output).unwrap().map();
                z.ran += tr.ran();
                z.interventions += 1;
                for &(i, expected, is_change) in &controls {
                    if remove {
                        assert_eq!(out[i], 0)
                    } else if is_change {
                        z.redirected += usize::from(out[i] == expected)
                    } else {
                        z.unaffected += usize::from(out[i] == expected)
                    }
                }
            });
            assert_eq!(s.value(0, b.selected), Some(&original));
            assert_eq!(s.value(0, b.output).unwrap().map(), &predicted);
            assert_eq!(s.provenance(0, b.output), proof);
            z.restored += 1;
        }
    });
    z.us = now.elapsed().as_micros();
    z
}
pub struct Basis {
    pub starts: Vec<usize>,
    pub labels: Vec<u32>,
    pub words: Vec<String>,
    pub maps: Vec<Vec<u32>>,
    pub tokens: Vec<[u32; 3]>,
    pub ids: BTreeMap<String, usize>,
    pub nodes: u64,
    pub us: u128,
}
pub fn words(depth: usize, alphabet: &str) -> Vec<String> {
    let mut out = vec![String::new()];
    let mut i = 0;
    while i < out.len() {
        if out[i].len() == depth {
            break;
        }
        for a in alphabet.chars() {
            out.push(format!("{}{a}", out[i]));
        }
        i += 1
    }
    out
}
impl Basis {
    pub fn new(xs: &[Trial], depth: usize, bound: usize, alphabet: &str) -> Self {
        let timer = Instant::now();
        let (v, starts, labels) = Trial::assemble(xs);
        let mut p = Plan::default();
        let words = words(depth, alphabet);
        let ids = words
            .iter()
            .enumerate()
            .map(|(i, w)| (w.clone(), i))
            .collect();
        let steps = words.iter().map(|w| p.path(w)).collect::<Vec<_>>();
        p.run(v, bound, |_, s| {
            let maps = steps
                .iter()
                .map(|&id| s.value(0, id).unwrap().map().to_vec())
                .collect();
            let tokens = s.value(0, INPUT).unwrap().data().to_vec();
            Self {
                starts,
                labels,
                words,
                maps,
                tokens,
                ids,
                nodes: p.n,
                us: timer.elapsed().as_micros(),
            }
        })
    }
    pub fn at(&self, i: usize, j: usize) -> usize {
        self.maps[i][j] as usize
    }
}
/// Build a powered transition map over an existing ordered product domain.
pub fn square(p: &mut Plan, c: &Code, bound: usize, cursor: u64, anchor: u64) -> u64 {
    assert!(bound > 0 && !c.jump.is_empty());
    let empty = p.add("null_like", 0, &[cursor]);
    let stop = branch(p, &c.guard, cursor, empty, Some(anchor));
    let delta = p.path(&c.jump);
    let step = p.add("compose", 0, &[cursor, delta]);
    let next = p.add("if_equal", 0, &[INPUT, stop, stop, cursor, step]);
    let mut power = p.add("advance", 0, &[INPUT, cursor, next]);
    let start = p.path(&c.before);
    let from = p.add("compose", 0, &[cursor, start]);
    let mut state = p.add("advance", 0, &[INPUT, cursor, from]);
    let mut n = bound - 1;
    while n > 0 {
        if n & 1 == 1 {
            state = p.add("compose", 0, &[state, power])
        }
        n >>= 1;
        if n > 0 {
            power = p.add("compose", 0, &[power, power])
        }
    }
    let selected = p.add("compose", 0, &[state, stop]);
    let after = p.path(&c.after);
    p.add("compose", 0, &[selected, after])
}
