//! Relation values encode one local endpoint set per occurrence. A row stores
//! its world's offset and four words of bits. No scene types enter the kernel.
use crate::{graph::*, relation::Raw};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
fn bits(a: &[u32], i: usize) -> u128 {
    let k = i * 5;
    (a[k + 1] as u128)
        | ((a[k + 2] as u128) << 32)
        | ((a[k + 3] as u128) << 64)
        | ((a[k + 4] as u128) << 96)
}
fn store(a: &mut Vec<u32>, lo: u32, v: u128) {
    a.extend([
        lo,
        v as u32,
        (v >> 32) as u32,
        (v >> 64) as u32,
        (v >> 96) as u32,
    ])
}
fn raw(graphs: &[Raw]) -> Map {
    let mut out = vec![];
    let mut base = 0;
    for g in graphs {
        let n = g.values.len();
        assert!((1..128).contains(&n));
        let mut q = vec![0u128; n];
        for &(x, y) in &g.arcs {
            assert!(y < n);
            q[x] |= 1 << y
        }
        for v in q {
            store(&mut out, base, v)
        }
        base += n as u32
    }
    out
}
pub fn calc(op: &str, a: &Map, other: Option<&Map>) -> Result<Map, &'static str> {
    if !a.len().is_multiple_of(5) {
        return Err("matrix shape");
    }
    let n = a.len() / 5;
    if op == "rel_pick" {
        let mut out = Vec::with_capacity(n + 1);
        out.push(0);
        for i in 0..n {
            let mask = bits(a, i);
            out.push(if mask.is_power_of_two() {
                1 + a[i * 5] + mask.trailing_zeros()
            } else {
                0
            })
        }
        return Ok(out);
    }
    let mut out = Vec::with_capacity(a.len());
    if op == "rel_flip" {
        let mut rev = vec![0u128; n];
        for i in 0..n {
            let mut v = bits(a, i);
            let lo = a[5 * i] as usize;
            while v != 0 {
                let j = lo + v.trailing_zeros() as usize;
                v &= v - 1;
                if j >= n || a[5 * j] as usize != lo {
                    return Err("cross world");
                }
                rev[j] |= 1 << (i - lo)
            }
        }
        for (i, m) in rev.into_iter().enumerate() {
            store(&mut out, a[i * 5], m)
        }
        return Ok(out);
    }
    if op == "rel_single" {
        for i in 0..n {
            let v = bits(a, i);
            store(&mut out, a[i * 5], if v.is_power_of_two() { v } else { 0 })
        }
        return Ok(out);
    }
    let b = other.ok_or("second relation")?;
    if b.len() != a.len() {
        return Err("worlds");
    }
    for i in 0..n {
        let lo = a[i * 5] as usize;
        if a[i * 5] != b[i * 5] {
            return Err("alignment");
        }
        let mut v = bits(a, i);
        let mut m = 0;
        if op == "rel_meet" {
            m = v & bits(b, i)
        } else {
            while v != 0 {
                let x = v.trailing_zeros();
                let j = lo + x as usize;
                v &= v - 1;
                if j >= n || b[5 * j] as usize != lo {
                    return Err("cross world");
                }
                let y = bits(b, j);
                match op {
                    "rel_seq" => m |= y,
                    "rel_has" | "rel_lacks" => {
                        if (y == 0) == (op == "rel_lacks") {
                            m |= 1 << x
                        }
                    }
                    _ => return Err("unknown relation"),
                }
            }
        }
        store(&mut out, lo as u32, m)
    }
    Ok(out)
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Term {
    D,
    U,
    Seq(Box<Term>, Box<Term>),
    Meet(Box<Term>, Box<Term>),
    Check(Box<Term>, Box<Term>, bool),
    One(Box<Term>),
}
use Term::*;
impl Term {
    fn seq(&self, t: &Term) -> Term {
        Seq(Box::new(self.clone()), Box::new(t.clone()))
    }
    fn meet(&self, t: &Term) -> Term {
        Meet(Box::new(self.clone()), Box::new(t.clone()))
    }
    fn check(&self, t: &Term, yes: bool) -> Term {
        Check(Box::new(self.clone()), Box::new(t.clone()), yes)
    }
    fn lower(&self, p: &mut Plan, ids: &mut BTreeMap<Term, u64>, input: u64) -> u64 {
        if let Some(&id) = ids.get(self) {
            return id;
        }
        let id = match self {
            D => input,
            One(a) => {
                let x = a.lower(p, ids, input);
                p.add("rel_single", 0, &[x])
            }
            U => p.add("rel_flip", 0, &[input]),
            Seq(a, b) | Meet(a, b) | Check(a, b, _) => {
                let x = a.lower(p, ids, input);
                let y = b.lower(p, ids, input);
                p.add(
                    match self {
                        Seq(..) => "rel_seq",
                        Meet(..) => "rel_meet",
                        Check(_, _, true) => "rel_has",
                        _ => "rel_lacks",
                    },
                    0,
                    &[x, y],
                )
            }
        };
        ids.insert(self.clone(), id);
        id
    }
    pub fn name(&self) -> String {
        match self {
            D => "D".into(),
            U => "U".into(),
            One(a) => format!("only({})", a.name()),
            Seq(a, b) => format!("({}.{})", a.name(), b.name()),
            Meet(a, b) => format!("({}&{})", a.name(), b.name()),
            Check(a, b, v) => format!("({}{}{})", a.name(), if *v { "?" } else { "!" }, b.name()),
        }
    }
}
pub fn bases() -> Vec<Term> {
    let steps = [D, U];
    let mut t = steps.to_vec();
    for a in &steps {
        for b in &steps {
            t.push(a.seq(b))
        }
    }
    let n = t.len();
    for i in 0..n {
        for j in i + 1..n {
            t.push(t[i].meet(&t[j]))
        }
    }
    t
}
pub fn vocabulary() -> Vec<Term> {
    expand(&bases())
}
pub fn expand(guards: &[Term]) -> Vec<Term> {
    let mut t = bases();
    let steps = [D, U];
    for yes in [true, false] {
        for cond in guards {
            for a in &steps {
                for b in &steps {
                    let p = a.check(cond, yes).seq(b);
                    t.extend([p.clone(), D.meet(&p), U.meet(&p)])
                }
            }
        }
    }
    t
}
fn plan(graphs: &[Raw], terms: &[Term]) -> (Plan, Batch, Vec<u64>) {
    let mut p = Plan::default();
    let id = p.basis(1)[0];
    let mut ids = BTreeMap::new();
    let projections = terms
        .iter()
        .map(|t| {
            let v = t.lower(&mut p, &mut ids, id);
            p.add("rel_pick", 0, &[v])
        })
        .collect();
    let b = Batch {
        maps: vec![raw(graphs)],
        values: vec![],
        q: vec![],
        limits: vec![],
        y: vec![],
    };
    (p, b, projections)
}
pub fn derive(graphs: &[Raw], terms: &[Term]) -> (Vec<Map>, u64) {
    let (p, b, ids) = plan(graphs, terms);
    let maps = p.run(&b, |_, s| {
        ids.iter()
            .map(|&id| s.value(0, id).unwrap().clone())
            .collect()
    });
    (maps, p.n)
}
pub fn deploy(graphs: &[Raw], program: &[Term]) -> (Map, u64, u64) {
    let (mut p, b, slots) = plan(graphs, program);
    let mut root = slots[0];
    for &j in &slots[1..] {
        root = p.add("then", 0, &[root, j])
    }
    let m = p.run(&b, |_, s| s.value(0, root).unwrap().clone());
    (m, p.n, p.edges)
}
