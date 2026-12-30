//! All primitive maps for an unlabelled directed multiset of arcs.
//! Row order is meaningful only to the optional positional controls.
use crate::graph::{Map, Scene};
use serde::{Deserialize, Serialize};
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Raw {
    pub values: Map,
    pub arcs: Vec<(usize, usize)>,
    pub root: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum Lens {
    Rank(usize, usize),
    Unique(usize),
    Meet(usize, usize),
}
pub fn menu(ranks: usize) -> Vec<Lens> {
    let mut a = vec![];
    for i in 0..ranks {
        for d in 0..2 {
            a.push(Lens::Rank(d, i))
        }
    }
    for i in 0..10 {
        a.push(Lens::Unique(i))
    }
    for i in 0..10 {
        for j in i + 1..10 {
            a.push(Lens::Meet(i, j))
        }
    }
    a
}
fn one(m: u128) -> u32 {
    if m.is_power_of_two() {
        1 + m.trailing_zeros()
    } else {
        0
    }
}
pub fn materialize(g: &Raw, ops: &[Lens]) -> Scene {
    let n = g.values.len();
    assert!(n <= 127);
    let mut sets = vec![[0u128; 10]; n];
    let mut lists = vec![[vec![], vec![]]; n];
    for &(x, y) in &g.arcs {
        sets[x][0] |= 1 << y;
        sets[y][1] |= 1 << x;
        lists[x][0].push(y as u32 + 1);
        lists[y][1].push(x as u32 + 1)
    }
    for x in 0..n {
        for a in 0..2 {
            for &id in &lists[x][a] {
                for b in 0..2 {
                    let middle = &sets[id as usize - 1];
                    let v = middle[b];
                    let straight = middle[0].is_power_of_two() && middle[1].is_power_of_two();
                    sets[x][2 + 2 * a + b] |= v;
                    if straight {
                        sets[x][6 + 2 * a + b] |= v
                    }
                }
            }
        }
    }
    let arcs = ops
        .iter()
        .map(|op| {
            (0..n)
                .map(|x| match *op {
                    Lens::Rank(d, k) => lists[x][d].get(k).copied().unwrap_or(0),
                    Lens::Unique(i) => one(sets[x][i]),
                    Lens::Meet(i, j) => one(sets[x][i] & sets[x][j]),
                })
                .collect()
        })
        .collect();
    Scene {
        values: g.values.clone(),
        root: g.root,
        arcs,
    }
}
