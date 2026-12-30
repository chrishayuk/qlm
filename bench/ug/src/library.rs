//! Reusable structure learned only from terminal labels on separate tasks.
use crate::{graph::*, search::*, world::*};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
#[derive(Default, Serialize, Deserialize, Debug, Clone)]
pub struct Bank {
    pub pieces: Vec<String>,
    pub exclusive: bool,
}
const KEYS: &[u8] = b"!#$%&()+-./:;<=>?@[]^_{|}~";
impl Bank {
    pub fn register(&self, p: &mut Plan) -> Vec<String> {
        let mut tokens = vec![];
        for (j, s) in self.pieces.iter().enumerate() {
            assert!(j < 26 && s.as_bytes().iter().all(|c| ALPHA.contains(c)));
            let id = p.path(s);
            let key = (KEYS[j] as char).to_string();
            p.names.insert(key.clone(), id);
            tokens.push(key);
        }
        tokens
    }
    pub fn expand(&self, s: &str) -> String {
        let mut out = String::new();
        for c in s.bytes() {
            if let Some(k) = KEYS.iter().position(|&a| a == c) {
                out.push_str(&self.pieces[k])
            } else {
                out.push(c as char)
            }
        }
        out
    }
}
pub fn mine(fits: &[Fit], n: usize) -> Vec<String> {
    let mut counts = BTreeMap::new();
    for f in fits.iter().filter(|f| f.hits == f.train) {
        let mut local = std::collections::BTreeSet::new();
        for k in 2..f.winner.len() {
            for x in f.winner.as_bytes().windows(k) {
                local.insert(String::from_utf8(x.to_vec()).unwrap());
            }
        }
        for x in local {
            *counts.entry(x).or_insert(0usize) += 1
        }
    }
    let mut list = counts
        .into_iter()
        .filter(|(_, v)| *v > 1)
        .collect::<Vec<_>>();
    list.sort_by_key(|(s, n)| std::cmp::Reverse((s.len() - 1) * (n - 1)));
    list.iter().take(n).map(|(s, _)| s.clone()).collect()
}
pub fn sources(seed: usize, lim: Limits, n: usize, complex: bool) -> Vec<Fit> {
    let mut rng = Rng(0x92a841f ^ seed as u64);
    let mut out = vec![];
    for (i, d) in [-1, 2, 1, -2]
        .into_iter()
        .cycle()
        .take(if complex { 16 } else { 4 })
        .enumerate()
    {
        let steps = if complex {
            (0..3).map(|_| [-1, 1, 2, -2][rng.pick(4)]).collect()
        } else {
            vec![d]
        };
        let train = (0..n)
            .map(|_| chain(&mut rng, &steps, 4, 2, false))
            .collect::<Vec<_>>();
        let f = fit(
            &train,
            lim,
            "pair_retain",
            seed as u64 + 29 * i as u64,
            &Bank::default(),
        );
        out.push(f)
    }
    out
}
pub fn bank(fits: &[Fit], mode: &str, seed: usize) -> Bank {
    let mut rng = Rng(0x9ff181 ^ seed as u64);
    let mut pieces = match mode {
        "primitive" | "independent" | "forward" | "pair_wrong" | "multiplicity" | "wide"
        | "pair_ring" | "branch" => vec![],
        "mine" | "mine_only" | "mine_wrong" => mine(fits, 6),
        _ => fits
            .iter()
            .filter(|f| f.train == f.hits)
            .map(|f| f.winner.clone())
            .collect(),
    };
    if mode.contains("wrong") {
        for s in &mut pieces {
            let mut b = s.as_bytes().to_vec();
            rng.shuffle(&mut b);
            *s = String::from_utf8(b).unwrap()
        }
    }
    Bank {
        exclusive: mode.ends_with("only") && !pieces.is_empty(),
        pieces,
    }
}
fn bits(src: &[&str], items: &[String]) -> usize {
    let mut total = items.iter().map(|w| 4 + 4 * w.len()).sum::<usize>();
    for w in src {
        let mut cost = vec![0; w.len() + 1];
        for i in (0..w.len()).rev() {
            cost[i] = cost[i + 1] + 5;
            for x in items {
                if w[i..].starts_with(x) {
                    cost[i] = cost[i].min(4 + cost[i + x.len()])
                }
            }
        }
        total += cost[0];
    }
    total
}
pub fn compress(src: &[Fit], limit: usize, passes: usize) -> Vec<String> {
    assert!(limit <= 8);
    let words = src
        .iter()
        .filter(|f| f.hits == f.train)
        .map(|f| f.winner.as_str())
        .collect::<Vec<_>>();
    let mut dictionary = vec![];
    let candidates = mine(src, usize::MAX);
    let mut loss = bits(&words, &dictionary);
    for _ in 0..passes {
        let old = dictionary.clone();
        for i in 0..=old.len() {
            let mut shorter = old.clone();
            if i < old.len() {
                shorter.remove(i);
            }
            let cost = bits(&words, &shorter);
            if cost < loss {
                dictionary = shorter.clone();
                loss = cost
            }
            if shorter.len() == limit {
                continue;
            }
            for w in &candidates {
                if old.contains(w) {
                    continue;
                }
                shorter.push(w.clone());
                let cost = bits(&words, &shorter);
                if cost < loss {
                    dictionary = shorter.clone();
                    loss = cost
                }
                shorter.pop();
            }
        }
        if old == dictionary {
            break;
        }
    }
    dictionary
}
