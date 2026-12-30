//! Disposable reachability and split indices over executed graph maps.
use crate::program::*;
use serde::{Deserialize, Serialize};
use std::time::Instant;
#[derive(Default, Serialize, Deserialize, Clone)]
pub struct Cost {
    pub tried: usize,
    pub visits: usize,
    pub viable: usize,
    pub guards: usize,
    pub checks: usize,
    pub fits: usize,
    pub ties: usize,
    pub us: u128,
    pub cut: bool,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Limits {
    pub entry: usize,
    pub step: usize,
    pub exit: usize,
    pub radius: i8,
    pub depth: usize,
    pub bound: usize,
    pub proposals: usize,
    pub nodes: usize,
}
use crate::guards::{solve, Walks};
pub fn cycles(
    b: &Basis,
    lim: &Limits,
    multiple: bool,
    shuffle: Option<u64>,
) -> (Option<Code>, Cost) {
    let start = Instant::now();
    let mut z = Cost::default();
    let mut best = None;
    let mut score = usize::MAX;
    let mut obs = Walks::new(b.starts.len());
    let mut sizes = vec![];
    for (i, w) in b
        .words
        .iter()
        .enumerate()
        .take_while(|(_, w)| w.len() <= lim.entry)
    {
        for (j, v) in b
            .words
            .iter()
            .enumerate()
            .skip(1)
            .take_while(|(_, v)| v.len() <= lim.step)
        {
            for (k, t) in b
                .words
                .iter()
                .enumerate()
                .take_while(|(_, t)| t.len() <= lim.exit)
            {
                sizes.push((w.len() + v.len() + t.len(), i, j, k))
            }
        }
    }
    sizes.sort_unstable();
    if let Some(seed) = shuffle {
        crate::data::Rng(seed).perm(&mut sizes)
    }
    for (len, i, j, k) in sizes {
        if z.cut {
            break;
        }
        if len + 2 > score {
            if shuffle.is_some() {
                continue;
            }
            break;
        }
        if z.tried == lim.proposals {
            z.cut = true;
            break;
        }
        z.tried += 1;
        if !obs.collect(b, [i, j, k], lim.bound, multiple, &mut z) {
            continue;
        }
        z.viable += 1;
        if let Some(guard) = solve(b, &obs, lim, &mut z, score - len - 1) {
            z.fits += 1;
            let code = Code {
                before: b.words[i].clone(),
                jump: b.words[j].clone(),
                after: b.words[k].clone(),
                guard,
            };
            if code.cost() < score {
                z.ties = 1;
                score = code.cost();
                best = Some(code)
            } else if code.cost() == score {
                z.ties += 1
            }
        }
    }
    z.us = start.elapsed().as_micros();
    (best, z)
}
pub fn straight(b: &Basis, depth: usize, alphabet: &str) -> (Vec<String>, Cost) {
    let now = Instant::now();
    let (hits, mut cost) = filter(b, &words(depth, alphabet));
    cost.us = now.elapsed().as_micros();
    (hits, cost)
}
pub fn filter(b: &Basis, candidates: &[String]) -> (Vec<String>, Cost) {
    let now = Instant::now();
    let mut z = Cost::default();
    let mut result = vec![];
    'c: for path in candidates {
        z.tried += 1;
        let (u, v) = path.split_at(path.len() / 2);
        let i = b.ids[u];
        let j = b.ids[v];
        for (&at, &label) in b.starts.iter().zip(&b.labels) {
            let y = b.at(j, b.at(i, at));
            z.visits += 1;
            if y == 0 || b.tokens[y][2] != label {
                continue 'c;
            }
        }
        result.push(path.clone());
    }
    z.fits = result.len();
    z.us = now.elapsed().as_micros();
    (result, z)
}
