//! Counterfactual substitution at every address path in an acquired block.
//! Scoring uses actual session-produced maps. Full graph deployment verifies
//! that the selected program gives all the same reference addresses.
use crate::{
    cover::{Path, Test},
    graph::*,
    hinge::{Block, Branch},
    orbit::{self, Loop},
};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, time::Instant};
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Program {
    pub body: Block,
    pub acquired: Vec<Loop>,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Policy {
    pub unroll: usize,
    pub min: usize,
    pub words: usize,
    pub budget: usize,
}
#[derive(Default, Serialize, Deserialize)]
pub struct Log {
    pub before: usize,
    pub after: usize,
    pub labels: usize,
    pub nodes: u64,
    pub considered: usize,
    pub changes: usize,
    pub protected: usize,
    pub blocked: usize,
    pub vocabulary: usize,
    pub ties: usize,
    pub capped: bool,
    pub site: Option<(usize, usize, usize, Path)>,
    pub build_us: u128,
    pub us: u128,
}
fn path(b: &Batch, x: usize, p: &Path) -> usize {
    p.iter().fold(x, |j, &i| b.maps[i][j] as usize)
}
fn branch(b: &Batch, x: usize, c: &Branch) -> usize {
    let yes = match &c.cond {
        Test::Present(p) => path(b, x, p) != 0,
        Test::Is(p, v) => b.values[path(b, x, p)] == *v,
        Test::Always => true,
    };
    path(b, x, if yes { &c.yes } else { &c.no })
}
pub fn read(b: &Batch, p: &Block, i: usize) -> usize {
    branch(b, branch(b, b.q[i], &p.a), &p.b)
}
pub fn part(p: &mut Block, i: usize) -> &mut Path {
    let c = if i < 3 { &mut p.a } else { &mut p.b };
    match i % 3 {
        0 => match &mut c.cond {
            Test::Is(w, _) | Test::Present(w) => w,
            _ => unreachable!(),
        },
        1 => &mut c.yes,
        _ => &mut c.no,
    }
}
pub fn language(b: &Batch, ops: &[Loop], pol: &Policy) -> Vec<Loop> {
    let mut counts = BTreeMap::new();
    for &(lo, hi) in &b.limits {
        let mut words = b.values[lo..hi].to_vec();
        words.sort_unstable();
        words.dedup();
        for i in words {
            *counts.entry(i).or_insert(0usize) += 1
        }
    }
    let mut ranked = counts.into_iter().collect::<Vec<_>>();
    ranked.sort_by_key(|x| std::cmp::Reverse(x.1));
    let mut checks = (0..b.maps.len())
        .map(|i| Test::Present(vec![i]))
        .collect::<Vec<_>>();
    for (word, k) in ranked.into_iter().take(pol.words) {
        if k >= pol.min {
            checks.push(Test::Is(vec![], word))
        }
    }
    let mut out = ops.to_vec();
    for c in checks {
        for step in 0..b.maps.len() {
            for positive in [true, false] {
                let op = Loop {
                    step,
                    check: c.clone(),
                    positive,
                };
                if !ops.contains(&op) {
                    out.push(op)
                }
            }
        }
    }
    out
}
pub struct ResultSet {
    pub finite: Program,
    pub elastic: Program,
    pub stats: Log,
    pub finite_hits: usize,
}
pub fn update(rows: &[Case], old: &Program, pol: &Policy, allow: bool) -> ResultSet {
    let t = Instant::now();
    let mut b = Batch::new(rows.iter().map(|c| &c.obs));
    let k = b.maps.len();
    let pool = if allow {
        language(&b, &old.acquired, pol)
    } else {
        old.acquired.clone()
    };
    let nodes = orbit::extend(&mut b, &pool);
    let valid = (0..rows.len())
        .map(|i| b.values[read(&b, &old.body, i)] == b.y[i])
        .collect::<Vec<_>>();
    let before = valid.iter().filter(|&&x| x).count();
    let mut stat = Log {
        nodes,
        before,
        after: before,
        labels: rows.len(),
        protected: before,
        vocabulary: pool.len(),
        build_us: t.elapsed().as_micros(),
        ..Log::default()
    };
    let mut full = old.clone();
    let mut finite = old.clone();
    let mut best = usize::MAX;
    let mut cheap = usize::MAX;
    let mut fixed = before;
    let mut terms = vec![(vec![], 0, true)];
    for j in 0..k {
        for n in 1..=pol.unroll {
            terms.push((vec![j; n], n, true))
        }
    }
    for (j, z) in pool.iter().enumerate() {
        terms.push((
            vec![j + k],
            if j < old.acquired.len() {
                1
            } else {
                3 + usize::from(matches!(z.check, Test::Is(..)))
            },
            false,
        ))
    }
    let mut candidate = old.body.clone();
    'search: for site in 0..6 {
        let origin = part(&mut candidate, site).clone();
        for l in 0..=origin.len() {
            for r in l..=origin.len() {
                for (insert, cost, static_only) in &terms {
                    if origin[l..r] == insert[..] {
                        continue;
                    }
                    if stat.considered == pol.budget {
                        stat.capped = true;
                        break 'search;
                    }
                    stat.considered += 1;
                    let path = part(&mut candidate, site);
                    path.clear();
                    path.extend(&origin[..l]);
                    path.extend(insert);
                    path.extend(&origin[r..]);
                    let mut score = 0;
                    let mut harm = false;
                    for (i, &safe) in valid.iter().enumerate() {
                        if b.values[read(&b, &candidate, i)] == b.y[i] {
                            score += 1
                        } else if safe {
                            harm = true;
                            break;
                        }
                    }
                    if harm {
                        stat.blocked += 1;
                        continue;
                    }
                    if score <= before {
                        continue;
                    }
                    stat.changes += 1;
                    let price = cost + r - l;
                    if *static_only && (score > fixed || score == fixed && price < cheap) {
                        fixed = score;
                        cheap = price;
                        finite.body = candidate.clone()
                    }
                    if score > stat.after || score == stat.after && price < best {
                        stat.after = score;
                        stat.ties = 1;
                        best = price;
                        full = old.clone();
                        full.body = candidate.clone();
                        let mut saved = insert.clone();
                        if !*static_only && insert[0] >= k + old.acquired.len() {
                            full.acquired.push(pool[insert[0] - k].clone());
                            let idx = k + old.acquired.len();
                            part(&mut full.body, site)[l] = idx;
                            saved[0] = idx
                        }
                        stat.site = Some((site, l, r, saved))
                    } else if score == stat.after && price == best {
                        stat.ties += 1
                    }
                }
            }
        }
        *part(&mut candidate, site) = origin
    }
    stat.us = t.elapsed().as_micros();
    ResultSet {
        finite,
        elastic: full,
        stats: stat,
        finite_hits: fixed,
    }
}
