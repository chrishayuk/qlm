//! Surface adapter and conventional next-token comparators.
use crate::graph::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
#[derive(Default, Clone, Serialize, Deserialize)]
pub struct Lex {
    pub words: Vec<String>,
    pub ids: BTreeMap<String, u32>,
}
impl Lex {
    pub fn id(&mut self, x: &str) -> u32 {
        if let Some(&id) = self.ids.get(x) {
            return id;
        }
        self.words.push(x.into());
        let id = self.words.len() as u32;
        self.ids.insert(x.into(), id);
        id
    }
    pub fn name(&self, v: u32) -> &str {
        if v == 0 {
            "∅"
        } else {
            &self.words[v as usize - 1]
        }
    }
    pub fn render(&self, ids: &[u32]) -> String {
        ids.iter()
            .map(|&i| self.name(i))
            .collect::<Vec<_>>()
            .join(" ")
    }
}
pub fn row(values: Map, answer: u32, target: u32) -> Case {
    let n = values.len();
    let mut arcs = vec![vec![0; n]; 4];
    let mut last = BTreeMap::new();
    for (i, &x) in values.iter().enumerate() {
        arcs[0][i] = i as u32;
        if i + 1 < n {
            arcs[1][i] = i as u32 + 2
        }
        if let Some(p) = last.insert(x, i) {
            arcs[2][i] = p as u32 + 1;
            arcs[3][p] = i as u32 + 1
        }
    }
    Case {
        obs: Observation {
            graph: Scene {
                values,
                arcs,
                root: n - 1,
            },
            answer,
        },
        target,
    }
}
fn mode(freq: &BTreeMap<u32, usize>) -> u32 {
    freq.iter()
        .max_by_key(|(x, n)| (**n, std::cmp::Reverse(**x)))
        .map(|(&x, _)| x)
        .unwrap_or(0)
}
pub struct Base {
    counts: BTreeMap<Map, u32>,
    exact: BTreeMap<Map, u32>,
    depth: usize,
    windows: Vec<(Map, u32)>,
}
fn suffix(x: &Map, k: usize) -> &[u32] {
    &x[x.len().saturating_sub(k)..]
}
impl Base {
    pub fn fit(rows: &[Case], depth: usize, near: bool) -> Self {
        let mut tables = BTreeMap::<Map, BTreeMap<u32, usize>>::new();
        let mut exact = BTreeMap::new();
        let mut windows = vec![];
        for c in rows {
            let v = &c.obs.graph.values;
            for k in 0..=depth.min(v.len()) {
                *tables
                    .entry(suffix(v, k).to_vec())
                    .or_default()
                    .entry(c.obs.answer)
                    .or_default() += 1
            }
            exact.insert(v.clone(), c.obs.answer);
            if near {
                windows.push((v.clone(), c.obs.answer))
            }
        }
        let counts = tables.into_iter().map(|(p, h)| (p, mode(&h))).collect();
        Self {
            counts,
            exact,
            depth,
            windows,
        }
    }
    pub fn scores(&self, rows: &[Case]) -> BTreeMap<String, usize> {
        let mut out = BTreeMap::new();
        for c in rows {
            let x = &c.obs.graph.values;
            let mut add = |k: &str, v: u32| {
                *out.entry(k.to_string()).or_default() += usize::from(v == c.obs.answer);
            };
            let mut v = 0;
            for k in 0..=self.depth {
                if let Some(&w) = self.counts.get(suffix(x, k)) {
                    v = w
                }
                add(&format!("order{}", k + 1), v)
            }
            let mut freq = BTreeMap::new();
            for &v in x {
                *freq.entry(v).or_insert(0) += 1
            }
            add("local", mode(&freq));
            add("last", x[x.len() - 1]);
            add("memorize", *self.exact.get(x).unwrap_or(&0));
            add(
                "reachable",
                if x.contains(&c.obs.answer) {
                    c.obs.answer
                } else {
                    0
                },
            );
            if !self.windows.is_empty() {
                let mut best = None;
                for (w, y) in &self.windows {
                    let cost = x
                        .iter()
                        .rev()
                        .zip(w.iter().rev())
                        .filter(|(u, v)| u != v)
                        .count()
                        + x.len().abs_diff(w.len());
                    if best.is_none_or(|(m, _)| cost < m) {
                        best = Some((cost, *y))
                    }
                }
                add("nearest", best.unwrap().1)
            }
            let mut next = 0;
            for k in 1..=self.depth.min(x.len() - 1) {
                if let Some(i) = x[..x.len() - 1].windows(k).rposition(|w| w == suffix(x, k)) {
                    next = x[i + k]
                } else {
                    break;
                }
            }
            add("continuation", next)
        }
        out
    }
}
