//! A total, bounded operation on partial maps. If a component contains
//! a cycle with no matching stop, every path into it is unresolved.
use crate::{cover::Test, graph::*};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug)]
pub struct Loop {
    pub step: usize,
    pub check: Test,
    pub positive: bool,
}
pub fn execute(m: &Map, test: &Map, positive: bool) -> Result<Map, &'static str> {
    if m.len() != test.len() || m.is_empty() || m[0] != 0 {
        return Err("loop domain");
    }
    // pending means that a node is on this traversal. Earlier traversals
    // always finish marking their paths before the next traversal starts.
    let mut pending = vec![false; m.len()];
    let mut known = pending.clone();
    known[0] = true;
    let mut out = vec![0; m.len()];
    let mut path = vec![];
    for start in 1..m.len() {
        if known[start] {
            continue;
        }
        let mut x = start;
        let end = loop {
            if x >= m.len() {
                return Err("loop address");
            }
            if known[x] {
                break out[x];
            }
            if pending[x] {
                break 0;
            }
            path.push(x);
            pending[x] = true;
            if (test[x] != 0) == positive {
                break x as u32;
            }
            x = m[x] as usize
        };
        for a in path.drain(..) {
            known[a] = true;
            out[a] = end
        }
    }
    Ok(out)
}
pub fn literals(b: &mut Batch, lex: &mut BTreeMap<u32, usize>, pool: &[Loop]) {
    for z in pool {
        if let Test::Is(_, v) = z.check {
            lex.entry(v).or_insert_with(|| {
                let index = b.maps.len();
                b.maps.push(vec![v]);
                index
            });
        }
    }
}
pub fn lower(
    p: &mut Plan,
    ops: &[u64],
    id: usize,
    lex: &BTreeMap<u32, usize>,
    pool: &[Loop],
) -> Vec<u64> {
    let mut predicates = BTreeMap::new();
    pool.iter()
        .map(|z| {
            assert!(z.step < id);
            let g = match &z.check {
                Test::Present(w) => {
                    assert!(w.len() == 1 && w[0] < id);
                    ops[w[0]]
                }
                Test::Is(w, v) => {
                    assert!(w.is_empty());
                    *predicates
                        .entry(*v)
                        .or_insert_with(|| p.add("eqmap", 0, &[ops[id + 1], ops[lex[v]]]))
                }
                _ => unreachable!(),
            };
            p.add(
                if z.positive { "until" } else { "while" },
                0,
                &[ops[z.step], g],
            )
        })
        .collect()
}
pub fn extend(b: &mut Batch, pool: &[Loop]) -> u64 {
    let id = b.maps.len();
    let mut lex = BTreeMap::new();
    b.maps.push((0..b.values.len() as u32).collect());
    b.maps.push(b.values.clone());
    literals(b, &mut lex, pool);
    let mut p = Plan::default();
    let ops = p.basis(b.maps.len());
    let extra = lower(&mut p, &ops, id, &lex, pool);
    let effects = p.run(b, |_, s| {
        extra
            .iter()
            .map(|&j| s.value(0, j).unwrap().clone())
            .collect::<Vec<_>>()
    });
    b.maps.truncate(id);
    b.maps.extend(effects);
    p.n
}
