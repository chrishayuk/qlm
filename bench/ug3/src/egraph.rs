//! Recursive model data, lowering, and a disposable cache of observed maps.
use crate::{
    cover::{Path, Test},
    graph::*,
    orbit::{self, Loop},
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
pub type Code = Vec<Op>;
pub type Scope = Vec<(usize, bool)>;
#[derive(Serialize, Deserialize, Debug, Clone)]
pub enum Op {
    Move(usize),
    Cond(Test, Code, Code),
    Iter(Loop),
}
pub fn test_cost(t: &Test) -> usize {
    match t {
        Test::Always => 0,
        Test::Present(v) => 1 + v.len(),
        Test::Is(v, _) => 2 + v.len(),
    }
}
pub fn size(code: &[Op]) -> usize {
    code.iter()
        .map(|c| match c {
            Op::Move(_) => 1,
            Op::Iter(t) => 2 + test_cost(&t.check),
            Op::Cond(t, v, w) => 1 + test_cost(t) + size(v) + size(w),
        })
        .sum()
}
pub fn sub<'a>(code: &'a mut Code, scope: &Scope) -> &'a mut Code {
    let mut p = code;
    for &(i, yes) in scope {
        let Op::Cond(_, a, b) = &mut p[i] else {
            unreachable!()
        };
        p = if yes { a } else { b }
    }
    p
}
fn collect(code: &Code, dict: &mut BTreeMap<u32, usize>, b: &mut Batch, pool: &mut Vec<Loop>) {
    for c in code {
        match c {
            Op::Move(_) => (),
            Op::Iter(t) => {
                if !pool.contains(t) {
                    pool.push(t.clone())
                }
            }
            Op::Cond(t, x, y) => {
                if let Test::Is(_, v) = t {
                    dict.entry(*v).or_insert_with(|| {
                        let i = b.maps.len();
                        b.maps.push(vec![*v]);
                        i
                    });
                }
                collect(x, dict, b, pool);
                collect(y, dict, b, pool)
            }
        }
    }
}
#[derive(Default)]
struct Lower {
    p: Plan,
    slots: Vec<u64>,
    id: usize,
    dict: BTreeMap<u32, usize>,
    pool: Vec<Loop>,
    extra: Vec<u64>,
    members: BTreeMap<Scope, Vec<u64>>,
    guards: BTreeMap<Scope, u64>,
}
impl Lower {
    fn seq(&mut self, x: u64, y: u64) -> u64 {
        self.p.add("then", 0, &[x, y])
    }
    fn path(&mut self, word: &Path) -> u64 {
        let mut x = self.slots[self.id];
        for &j in word {
            x = self.seq(x, self.slots[j])
        }
        x
    }
    fn probe(&mut self, t: &Test) -> u64 {
        match t {
            Test::Always => self.slots[self.id],
            Test::Present(w) => self.path(w),
            Test::Is(w, z) => {
                let a = self.path(w);
                let eq = self.p.add(
                    "eqmap",
                    0,
                    &[self.slots[self.id + 1], self.slots[self.dict[z]]],
                );
                self.seq(a, eq)
            }
        }
    }
    fn compile(&mut self, code: &Code, scope: &Scope) -> u64 {
        let mut ids = vec![];
        let mut root = self.slots[self.id];
        for (i, c) in code.iter().enumerate() {
            let id = match c {
                Op::Move(j) => self.slots[*j],
                Op::Iter(q) => self.extra[self.pool.iter().position(|l| l == q).unwrap()],
                Op::Cond(q, a, b) => {
                    let gate = self.probe(q);
                    let mut path = scope.clone();
                    path.push((i, true));
                    self.guards.insert(path.clone(), gate);
                    let x = self.compile(a, &path);
                    *path.last_mut().unwrap() = (i, false);
                    let y = self.compile(b, &path);
                    self.p.add("branch", 0, &[gate, x, y])
                }
            };
            ids.push(id);
            root = self.seq(root, id)
        }
        self.members.insert(scope.clone(), ids);
        root
    }
}
#[derive(Default)]
pub struct Effects {
    pub members: BTreeMap<Scope, Vec<Map>>,
    pub guards: BTreeMap<Scope, Map>,
    pub root: Map,
    pub loops: Vec<Map>,
    pub nodes: u64,
    pub edges: u64,
}
pub fn execute(b: &mut Batch, code: &Code, loops: &[Loop]) -> Effects {
    let id = b.maps.len();
    let mut p = Lower {
        id,
        pool: loops.to_vec(),
        ..Lower::default()
    };
    b.maps.push((0..b.values.len() as u32).collect());
    b.maps.push(b.values.clone());
    collect(code, &mut p.dict, b, &mut p.pool);
    orbit::literals(b, &mut p.dict, &p.pool);
    p.slots = p.p.basis(b.maps.len());
    p.extra = orbit::lower(&mut p.p, &p.slots, id, &p.dict, &p.pool);
    let root = p.compile(code, &vec![]);
    let mut out = Effects {
        nodes: p.p.n,
        edges: p.p.edges,
        ..Effects::default()
    };
    p.p.run(b, |_, s| {
        let get = |j: &u64| s.value(0, *j).unwrap().clone();
        out.root = get(&root);
        for (key, ids) in &p.members {
            out.members
                .insert(key.clone(), ids.iter().map(get).collect());
        }
        for (key, j) in &p.guards {
            out.guards.insert(key.clone(), get(j));
        }
        out.loops = p.extra.iter().take(loops.len()).map(get).collect()
    });
    b.maps.truncate(id);
    out
}
