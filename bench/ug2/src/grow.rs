//! Expand nonempty paths of acquired code. No parameter of the hidden
//! eligibility law passes from the experiment harness to the synthesis code.
use crate::{chain_data::Example, data::*, micro::*, program::*};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Serialize, Deserialize)]
pub struct Spec {
    seed: u64,
    tied: bool,
    unanchored: bool,
    counts: Vec<usize>,
    limit: usize,
    depth: usize,
    visits: usize,
    examples: usize,
    expand: usize,
    quota: usize,
    origin: usize,
    parents: Vec<Code>,
}
#[derive(Serialize, Deserialize)]
pub struct Model {
    s: Spec,
    ops: Vec<Code>,
    allow: BTreeMap<String, Vec<usize>>,
    fits: BTreeMap<String, Vec<Fit>>,
    nodes: u64,
    edges: u64,
    compile_us: u128,
    ranks: BTreeMap<String, Vec<Rank>>,
}
fn grow(c: &Code, bound: usize, linked: bool) -> BTreeSet<Code> {
    let mut out = BTreeSet::new();
    if c.jump.is_empty() {
        out.insert(c.clone());
        return out;
    }
    for a in 1..=bound {
        for b in 1..=bound {
            if !linked || a == b {
                out.insert(Code {
                    before: c.before.repeat(a),
                    jump: c.jump.repeat(b),
                    ..c.clone()
                });
            }
        }
    }
    out
}
fn grammar(s: &Spec) -> (Vec<Code>, BTreeMap<String, Vec<usize>>) {
    let mut ops = language();
    let fixed = (0..ops.len()).collect::<Vec<_>>();
    let mut allow = BTreeMap::from([
        ("old".to_string(), fixed.clone()),
        ("large".to_string(), fixed),
    ]);
    for (name, bound, tied, reverse) in [
        ("parents", 1, true, false),
        ("shared", s.expand, true, false),
        ("split", s.expand, false, false),
        ("inverted", s.expand, false, true),
    ] {
        let mut items = BTreeSet::new();
        for p in &s.parents {
            let mut op = p.clone();
            if reverse {
                if let Decision::If(_, a, b) = &mut op.guard {
                    std::mem::swap(a, b)
                }
            }
            items.extend(grow(&op, bound, tied))
        }
        let mut ids = vec![];
        for op in items {
            let i = ops.iter().position(|q| q == &op).unwrap_or_else(|| {
                ops.push(op);
                ops.len() - 1
            });
            ids.push(i)
        }
        ids.sort_by_key(|&i| (ops[i].cost(), i));
        allow.insert(name.to_string(), ids);
    }
    allow.insert("flat".into(), allow["split"].clone());
    for (to, from) in [
        ("flat_old", "old"),
        ("flat_shared", "shared"),
        ("flat_inverted", "inverted"),
        ("flat_large", "large"),
        ("flat_wide", "split"),
        ("flat_first", "split"),
    ] {
        allow.insert(to.into(), allow[from].clone());
    }
    (ops, allow)
}
#[derive(Serialize, Deserialize)]
struct Rank {
    subset: Vec<usize>,
    votes: Vec<(usize, usize)>,
    checks: usize,
    us: u128,
}
// Inverse images in observed maps only. No distances, token meanings, hidden
// pivots or task types. A reachable witness need not use the same continuation
// across rows. The subsequent program check demands one common program.
fn shortlist(
    ix: &Index,
    n: usize,
    allow: &BTreeMap<String, Vec<usize>>,
    s: &Spec,
    name: &str,
) -> Rank {
    let timer = std::time::Instant::now();
    let parents = &allow["parents"];
    let mut checks = 0;
    let base = match name {
        "old_two" => "old",
        "shared_two" => "shared",
        _ => "split",
    };
    let mut ids = allow[base]
        .iter()
        .copied()
        .filter(|i| !parents.contains(i))
        .collect::<Vec<_>>();
    let mut votes = vec![];
    let mut rng = Rng(s.seed ^ (997 << 40));
    rng.perm(&mut ids);
    if name != "random" {
        let data = ix.data.data();
        let end = data
            .iter()
            .position(|row| row[0] as usize > n)
            .unwrap_or(data.len());
        let mut supported = vec![false; end];
        for j in 1..end {
            supported[j] = data[j][2] == ix.labels[data[j][0] as usize - 1];
            checks += 1
        }
        if name == "scramble" || name == "both_bad" {
            let mut begin = 1;
            for j in 2..=end {
                if j == end || data[j][0] != data[begin][0] {
                    rng.perm(&mut supported[begin..j]);
                    begin = j;
                }
            }
        }
        let depth = match name {
            "now" => 0,
            "one" => 1,
            _ => 2,
        };
        for _ in 0..depth {
            let mut next = supported.clone();
            for &i in parents {
                for (j, b) in next.iter_mut().enumerate().skip(1) {
                    *b |= supported[ix.maps[&i][j] as usize];
                    checks += 1
                }
            }
            supported = next
        }
        let mut front = ix.q[..n].iter().map(|&j| vec![j]).collect::<Vec<_>>();
        if name == "both" || name == "both_bad" {
            for row in &mut front {
                for _ in 0..2 {
                    let len = row.len();
                    for j in 0..len {
                        for &op in parents {
                            checks += 1;
                            let v = ix.maps[&op][row[j]] as usize;
                            if v != 0 && !row.contains(&v) {
                                row.push(v)
                            }
                        }
                    }
                }
            }
        }
        for &i in &ids {
            let mut score = 0;
            for row in &front {
                if row.iter().any(|&j| {
                    checks += 1;
                    supported[ix.maps[&i][j] as usize]
                }) {
                    score += 1
                }
            }
            votes.push((i, score))
        }
        votes.sort_by_key(|&(_, x)| std::cmp::Reverse(x));
        ids = votes.iter().map(|&(i, _)| i).collect();
    }
    let mut subset = parents.clone();
    subset.extend(ids.into_iter().take(s.quota));
    subset.sort_unstable();
    Rank {
        subset,
        votes,
        checks,
        us: timer.elapsed().as_micros(),
    }
}
fn fit(s: Spec, xs: Vec<Example>) -> Model {
    let (ops, allow) = grammar(&s);
    let ids = (0..ops.len()).collect::<Vec<_>>();
    let ix = Index::compile(&xs, &ops, &ids, s.visits);
    let mut fits = BTreeMap::new();
    for (name, list) in &allow {
        let w = ops
            .iter()
            .map(|c| {
                if name.starts_with("flat") {
                    1
                } else {
                    c.cost()
                }
            })
            .collect::<Vec<_>>();
        let mut rows = vec![];
        for &n in &s.counts {
            let f = ix.layers(
                n,
                (
                    list,
                    if name == "flat_first" {
                        &allow["parents"]
                    } else {
                        list
                    },
                ),
                if matches!(name.as_str(), "large" | "flat_large" | "flat_wide") {
                    s.limit * 10
                } else {
                    s.limit
                },
                s.depth,
                &w,
            );
            if let Some(prog) = &f.program {
                let z = execute(&xs[..n], &ops, Some(prog), s.visits, false);
                assert_eq!(z.correct, n);
            }
            rows.push(f)
        }
        fits.insert(name.clone(), rows);
    }
    let mut ranks = BTreeMap::new();
    for name in [
        "random",
        "now",
        "one",
        "two",
        "scramble",
        "both",
        "both_bad",
        "old_two",
        "shared_two",
    ] {
        let mut ranklist = vec![];
        let mut rows = vec![];
        for &n in &s.counts {
            let r = shortlist(&ix, n, &allow, &s, name);
            let f = ix.solve(n, &r.subset, s.limit, s.depth, &vec![1; ops.len()]);
            if let Some(prog) = &f.program {
                let z = execute(&xs[..n], &ops, Some(prog), s.visits, false);
                assert_eq!(z.correct, n);
            }
            rows.push(f);
            ranklist.push(r)
        }
        fits.insert(name.into(), rows);
        ranks.insert(name.into(), ranklist);
    }
    Model {
        ranks,
        s,
        ops,
        allow,
        fits,
        nodes: ix.nodes,
        edges: ix.edges,
        compile_us: ix.us,
    }
}
// The code below creates tests, validates ground truth, and grades frozen outputs.
fn world(s: &Spec) -> (usize, usize, isize, isize) {
    let mut r = Rng(s.seed);
    let b = 3 + r.pick(6);
    let a = 1 + r.pick(b - 1);
    (
        if s.tied { b } else { a },
        b,
        [-1, 1][r.pick(2)],
        [-2, -1, 1, 2][r.pick(4)],
    )
}
fn cases(s: &Spec, n: usize, salt: u64) -> Vec<Example> {
    let (a, b, d, shift) = world(s);
    let mut r = Rng(s.seed ^ (salt << 40));
    let mut rows = vec![];
    for _ in 0..n {
        let steps = match salt {
            3 => 10 + r.pick(13),
            4 => 0,
            _ => r.pick(6),
        };
        let span = if salt == 3 { 210 } else { 66 };
        let size = 2 * span + 9;
        let mut used = BTreeSet::new();
        let mut text = (0..size)
            .map(|_| loop {
                let x = (1 + r.pick(1000000000)) as u32;
                if used.insert(x) {
                    break x;
                }
            })
            .collect::<Vec<_>>();
        let start = span + r.pick(9);
        let pos = |k: usize| start.checked_add_signed(d * k as isize).unwrap();
        let dist = a + steps * b;
        let selected = pos(dist);
        let referent = selected.checked_add_signed(shift).unwrap();
        // Prevent an answer at the anchor even for a first-visit question.
        // Keep the shift and use the next eligible position on collision.
        let dist = if referent == start { dist + b } else { dist };
        let selected = pos(dist);
        let referent = selected.checked_add_signed(shift).unwrap();
        let key = text[start];
        let p = if salt == 5 { 80 } else { 25 };
        for (j, v) in text.iter_mut().enumerate() {
            let delta = d * (j as isize - start as isize);
            let skip = delta >= a as isize
                && (delta as usize - a).is_multiple_of(b)
                && delta < dist as isize;
            if !skip && j != referent && r.pick(100) < p {
                *v = key
            }
        }
        text[selected] = key;
        let first = (a..=span).step_by(b).map(pos).find(|&j| text[j] == key);
        assert_eq!(first, Some(selected));
        let goal = text[referent];
        assert_eq!(text.iter().filter(|&&x| x == goal).count(), 1);
        rows.push(Example {
            start: if s.unanchored {
                start
                    .checked_add_signed([-2isize, -1, 1, 2][Rng(s.seed ^ (127 << 40)).pick(4)])
                    .unwrap()
            } else {
                start
            },
            seq: Trial {
                text,
                goal,
                referent,
                trail: vec![selected],
                revoke: 0,
                sham: 0,
                other: 0,
            },
        })
    }
    rows
}
pub fn train(s: Spec) -> Model {
    let xs = cases(&s, *s.counts.last().unwrap(), 1);
    fit(s, xs)
}
pub fn test(m: Model) -> serde_json::Value {
    let s = &m.s;
    let mut scores = vec![];
    for (salt, regime) in [(2, "iid"), (3, "long"), (4, "first"), (5, "dense")] {
        let xs = cases(s, s.examples, salt);
        let mut cache = BTreeMap::new();
        for (name, fs) in &m.fits {
            for (&n, f) in s.counts.iter().zip(fs) {
                let out = cache.entry(f.program.clone()).or_insert_with(|| {
                    execute(&xs, &m.ops, f.program.as_deref(), s.visits, salt == 3)
                });
                scores.push(json!({"regime":regime,"arm":name,"count":n,"out":out}));
            }
        }
    }
    json!({"world":world(s),"seed":s.seed,"tied":s.tied,"scores":scores})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn edit_remains_tied_or_splits() {
        let c = &language()[3];
        assert_eq!(grow(c, 8, false).len(), 64);
        assert!(grow(c, 8, true).is_subset(&grow(c, 8, false)));
        assert_eq!(grow(c, 8, true).len(), 8);
        assert_eq!(grow(&Code::straight("L"), 8, false).len(), 1);
    }
}

pub mod joint;
