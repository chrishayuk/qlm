//! The graph scheduler and ordered computation store are Knotrail's.
//! One-based references, zero is undefined. Inputs are anonymous arc columns.
use knotrail::{
    compute::{Call, Limits, Operations, Session},
    ordered2::{commit, Body, EdgeDecl, Edit, Graph, Store, Value},
    snapshot::{pin, Id, Pin},
};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, time::Instant};
pub type Map = Vec<u32>;
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum E {
    At(usize),
    Then(Box<E>, Box<E>),
    Or(Box<E>, Box<E>),
}
impl E {
    pub fn link(&self, b: &Self, or: bool) -> Self {
        let x = Box::new(self.clone());
        let y = Box::new(b.clone());
        if or {
            Self::Or(x, y)
        } else {
            Self::Then(x, y)
        }
    }
    pub fn args(&self) -> Option<(&E, &E)> {
        match self {
            Self::Then(a, b) | Self::Or(a, b) => Some((a, b)),
            _ => None,
        }
    }
    pub fn cost(&self) -> usize {
        self.args().map_or(1, |(a, b)| 1 + a.cost() + b.cost())
    }
    pub fn name(&self) -> String {
        match self {
            Self::At(i) => format!("{i}"),
            Self::Then(a, b) => format!("({}.{})", a.name(), b.name()),
            Self::Or(a, b) => format!("({}|{})", a.name(), b.name()),
        }
    }
    pub fn walk<'a>(&'a self, id: usize, out: &mut BTreeMap<usize, &'a E>) {
        out.insert(id, self);
        if let Some((a, b)) = self.args() {
            a.walk(2 * id, out);
            b.walk(2 * id + 1, out)
        }
    }
    pub fn replace(&self, site: usize, with: &Self) -> Self {
        fn go(e: &E, id: usize, i: usize, v: &E) -> E {
            if id == i {
                return v.clone();
            }
            if let Some((a, b)) = e.args() {
                go(a, id * 2, i, v).link(&go(b, id * 2 + 1, i, v), matches!(e, E::Or(..)))
            } else {
                e.clone()
            }
        }
        go(self, 1, site, with)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Scene {
    pub values: Map,
    pub arcs: Vec<Map>,
    pub root: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Observation {
    pub graph: Scene,
    pub answer: u32,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Case {
    pub obs: Observation,
    pub target: u32,
}
pub struct Batch {
    pub values: Map,
    pub maps: Vec<Map>,
    pub q: Vec<usize>,
    pub y: Map,
    pub limits: Vec<(usize, usize)>,
}
impl Batch {
    pub fn new<'a>(rows: impl IntoIterator<Item = &'a Observation>) -> Self {
        let mut b = Self {
            values: vec![0],
            q: vec![],
            maps: vec![],
            y: vec![],
            limits: vec![],
        };
        for r in rows {
            let g = &r.graph;
            if b.q.is_empty() {
                b.maps = vec![vec![0]; g.arcs.len()]
            }
            let lo = b.values.len();
            let n = g.values.len();
            let hi = lo + n;
            assert!(g.root < n && g.arcs.len() == b.maps.len() && hi < u32::MAX as usize);
            assert!(g.values.iter().all(|&v| v != 0));
            b.values.extend(&g.values);
            b.q.push(lo + g.root);
            b.y.push(r.answer);
            b.limits.push((lo, hi));
            for (m, c) in b.maps.iter_mut().zip(&g.arcs) {
                assert_eq!(c.len(), n);
                m.extend(c.iter().map(|&j| {
                    assert!(j as usize <= n);
                    if j == 0 {
                        0
                    } else {
                        j + lo as u32 - 1
                    }
                }))
            }
        }
        assert!(!b.q.is_empty() && !b.maps.is_empty());
        b
    }
    pub fn loss(&self, m: &[u32]) -> usize {
        self.q
            .iter()
            .zip(&self.y)
            .filter(|(q, y)| self.values[m[**q] as usize] != **y)
            .count()
    }
    pub fn local(&self, r: usize, j: u32) -> u32 {
        let (a, b) = self.limits[r];
        if j == 0 {
            0
        } else {
            assert!((a..b).contains(&(j as usize)));
            j + 1 - a as u32
        }
    }
}
pub struct Kernel;
impl Operations for Kernel {
    type Value = Map;
    type Error = &'static str;
    fn version(&self) -> Pin {
        pin(b"ug3-map-v6")
    }
    fn identity(&self, v: &Map) -> Pin {
        let mut bytes = Vec::with_capacity(v.len() * 4);
        for i in v {
            bytes.extend(i.to_le_bytes())
        }
        pin(&bytes)
    }
    fn size(&self, v: &Map) -> usize {
        24 + v.capacity() * 4
    }
    fn run(&self, c: Call<'_, Map>) -> Result<Map, Self::Error> {
        if c.node.record.label == "edge" {
            return c.observed.cloned().ok_or("unbound map");
        }
        let a = c.inputs[0].value().ok_or("left")?;
        if c.node.record.label.starts_with("rel_") {
            return crate::matrix::calc(
                c.node.record.label,
                a,
                c.inputs.get(1).and_then(|i| i.value()),
            );
        }
        if c.node.record.label == "read" {
            return Ok(a.clone());
        }
        let b = c.inputs[1].value().ok_or("right")?;
        if matches!(c.node.record.label, "until" | "while") {
            return crate::orbit::execute(a, b, c.node.record.label == "until");
        }
        if c.node.record.label == "branch" {
            let d = c.inputs[2].value().ok_or("alternative")?;
            if a.len() != b.len() || a.len() != d.len() {
                return Err("domain");
            }
            return Ok((0..a.len())
                .map(|i| if a[i] != 0 { b[i] } else { d[i] })
                .collect());
        }
        if c.node.record.label == "eqmap" {
            if b.len() != 1 {
                return Err("literal");
            }
            return Ok(a
                .iter()
                .enumerate()
                .map(|(j, &v)| if v == b[0] { j as u32 } else { 0 })
                .collect());
        }
        if a.len() != b.len() {
            return Err("domain");
        }
        match c.node.record.label {
            "when" => Ok(a
                .iter()
                .zip(b)
                .map(|(&x, &y)| if x == 0 { 0 } else { y })
                .collect()),
            "then" => a
                .iter()
                .map(|&i| b.get(i as usize).copied().ok_or("address"))
                .collect(),
            "or" => Ok(a
                .iter()
                .zip(b)
                .map(|(&i, &j)| if i == 0 { j } else { i })
                .collect()),
            _ => Err("operation"),
        }
    }
}
#[derive(Default)]
pub struct Plan {
    edits: Vec<Edit>,
    pub n: Id,
    pub edges: Id,
    pub inputs: Vec<(Id, usize)>,
}
impl Plan {
    pub fn add(&mut self, label: &str, k: usize, uses: &[Id]) -> Id {
        self.n += 1;
        self.edits.push(Edit::PutNode(
            self.n,
            Body::new(label, 1, &[("slot", Value::Int(k as i64))]).unwrap(),
        ));
        let row = uses
            .iter()
            .map(|&target| {
                self.edges += 1;
                EdgeDecl {
                    id: self.edges,
                    target,
                    port: 0,
                    weight: 1.,
                    body: Body::new("reads", 1, &[]).unwrap(),
                }
            })
            .collect();
        self.edits.push(Edit::SetRow(self.n, row));
        self.n
    }
    pub fn basis(&mut self, n: usize) -> Vec<Id> {
        (0..n)
            .map(|k| {
                let id = self.add("edge", k, &[]);
                self.inputs.push((id, k));
                id
            })
            .collect()
    }
    pub fn lower(&mut self, e: &E, base: &[Id], i: usize, ids: &mut BTreeMap<usize, Id>) -> Id {
        let id = match e {
            E::At(k) => self.add("read", 0, &[base[*k]]),
            E::Then(a, b) | E::Or(a, b) => {
                let l = self.lower(a, base, i * 2, ids);
                let r = self.lower(b, base, i * 2 + 1, ids);
                self.add(
                    if matches!(e, E::Then(..)) {
                        "then"
                    } else {
                        "or"
                    },
                    0,
                    &[l, r],
                )
            }
        };
        ids.insert(i, id);
        id
    }
    pub fn run<T>(&self, b: &Batch, cb: impl FnOnce(&Graph<'_>, &mut Session<Kernel>) -> T) -> T {
        assert!(self.n > 0 && self.n <= 150000);
        let mut store = Store::new();
        let rev = commit(&store, &[], &self.edits)
            .unwrap()
            .admit(&mut store)
            .unwrap();
        let g = Graph::open(&store, rev).unwrap();
        let mut s = Session::new(
            Kernel,
            &g,
            Limits {
                operations: self.n as usize + 1,
                workers: 1,
                remembered: 0,
            },
        )
        .unwrap();
        s.observe(
            &g,
            self.inputs.iter().map(|&(id, k)| (id, b.maps[k].clone())),
        )
        .unwrap();
        cb(&g, &mut s)
    }
}
#[derive(Default, Debug, Serialize, Deserialize, Clone)]
pub struct Grade {
    pub n: usize,
    pub hits: usize,
    pub refs: usize,
    pub null: usize,
    pub nodes: u64,
    pub edges: u64,
    pub picks: Map,
    pub us: u128,
}
pub fn evaluate(rows: &[Case], e: &E) -> Grade {
    let t = Instant::now();
    let b = Batch::new(rows.iter().map(|c| &c.obs));
    let mut p = Plan::default();
    let edges = p.basis(b.maps.len());
    let root = p.lower(e, &edges, 1, &mut BTreeMap::new());
    p.run(&b, |_, s| {
        let m = s.value(0, root).unwrap();
        let picks: Vec<_> =
            b.q.iter()
                .enumerate()
                .map(|(r, &q)| b.local(r, m[q]))
                .collect();
        let refs = picks
            .iter()
            .zip(rows)
            .filter(|(j, c)| **j == c.target)
            .count();
        Grade {
            n: rows.len(),
            hits: rows.len() - b.loss(m),
            refs,
            null: picks.iter().filter(|&&v| v == 0).count(),
            nodes: p.n,
            edges: p.edges,
            picks,
            us: t.elapsed().as_micros(),
        }
    })
}
