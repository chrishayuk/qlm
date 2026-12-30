//! Use a set of possible endpoint witnesses rather than treating the first
//! occurrence carrying a label as the uniquely correct stop.
use crate::{
    program::*,
    search::{Cost, Limits},
};
use std::collections::BTreeMap;
pub struct Walks {
    pub records: Vec<Vec<usize>>,
    pub accepts: Vec<u32>,
    pub valid: Vec<u32>,
}
impl Walks {
    pub fn new(n: usize) -> Self {
        Self {
            records: vec![vec![]; n],
            accepts: vec![0; n],
            valid: vec![0; n],
        }
    }
    pub fn collect(
        &mut self,
        b: &Basis,
        paths: [usize; 3],
        bound: usize,
        multiple: bool,
        z: &mut Cost,
    ) -> bool {
        let [i, j, k] = paths;
        let mut first = 0u32;
        let mut diff = false;
        for (u, &q) in b.starts.iter().enumerate() {
            let t = &mut self.records[u];
            t.clear();
            let mut m = b.at(i, q);
            let mut ok = 0u32;
            while m != 0 && t.len() < bound && !t.contains(&m) {
                let y = b.at(k, m);
                z.visits += 1;
                if y != 0 && b.tokens[y][2] == b.labels[u] {
                    ok |= 1 << t.len()
                }
                t.push(m);
                if !multiple && ok != 0 {
                    break;
                }
                m = b.at(j, m)
            }
            if ok == 0 {
                return false;
            }
            if u == 0 {
                first = ok.trailing_zeros()
            } else {
                diff |= first != ok.trailing_zeros()
            }
            self.valid[u] = (1u32 << t.len()) - 1;
            self.accepts[u] = ok;
        }
        diff
    }
}
// For one fixed set of paths, a constant or identical truth column can be
// represented by its cheapest test for training fit. Retention is lossy.
struct Branch {
    rule: Decision,
    bits: Vec<u32>,
}
fn columns(b: &Basis, tr: &Walks, r: i8, z: &mut Cost) -> Vec<Branch> {
    let mut table = BTreeMap::<Vec<u32>, Atom>::new();
    for a in -r..=r {
        let l = b.ids[&offset(a)];
        for v in -r..=r {
            let right = b.ids[&offset(v)];
            let mut bits = vec![0u32; tr.records.len()];
            for (u, path) in tr.records.iter().enumerate() {
                let y = b.at(right, b.starts[u]);
                if y == 0 {
                    continue;
                }
                for (i, &m) in path.iter().enumerate() {
                    let x = b.at(l, m);
                    z.checks += 1;
                    if x != 0 && b.tokens[x][2] == b.tokens[y][2] {
                        bits[u] |= 1 << i
                    }
                }
            }
            if bits.iter().all(|&i| i == 0) || bits == tr.valid {
                continue;
            }
            let key = Atom { a, b: v };
            let score = |at: &Atom| at.a.unsigned_abs() + at.b.unsigned_abs();
            let old = table.entry(bits).or_insert_with(|| key.clone());
            if score(&key) < score(old) {
                *old = key
            }
        }
    }
    let mut out = vec![
        Branch {
            rule: Decision::Stop,
            bits: tr.valid.clone(),
        },
        Branch {
            rule: Decision::More,
            bits: vec![0; tr.valid.len()],
        },
    ];
    let mut distinct = table.into_iter().collect::<Vec<_>>();
    distinct.sort_by_key(|(_, a)| a.clone());
    for (bits, at) in distinct {
        let neg = bits.iter().zip(&tr.valid).map(|(a, b)| a ^ b).collect();
        out.push(Branch {
            rule: Decision::If(
                at.clone(),
                Box::new(Decision::Stop),
                Box::new(Decision::More),
            ),
            bits,
        });
        out.push(Branch {
            rule: Decision::If(at, Box::new(Decision::More), Box::new(Decision::Stop)),
            bits: neg,
        })
    }
    out
}
pub fn solve(
    b: &Basis,
    tr: &Walks,
    l: &Limits,
    z: &mut Cost,
    max_nodes: usize,
) -> Option<Decision> {
    assert!(l.depth <= 2 && l.bound <= 31);
    let actions = columns(b, tr, l.radius, z);
    let mut best = None;
    let mut cost = max_nodes + 1;
    for feature in actions[2..].iter().step_by(2) {
        let Decision::If(a, _, _) = &feature.rule else {
            unreachable!()
        };
        let branches = if l.depth == 1 {
            &actions[..2]
        } else {
            &actions[..]
        };
        for y in branches {
            'pairs: for n in branches {
                if z.guards >= l.nodes {
                    z.cut = true;
                    return best;
                }
                let c = feature.rule.nodes() + y.rule.nodes() + n.rule.nodes();
                if c >= cost || y.rule == n.rule {
                    continue;
                }
                z.guards += 1;
                for (i, &target) in tr.accepts.iter().enumerate() {
                    let bits = feature.bits[i];
                    let mask = (bits & y.bits[i]) | (!bits & n.bits[i]);
                    z.checks += 1;
                    if mask == 0 || (mask.isolate_lowest_one() & target) == 0 {
                        continue 'pairs;
                    }
                }
                best = Some(Decision::If(
                    a.clone(),
                    Box::new(y.rule.clone()),
                    Box::new(n.rule.clone()),
                ));
                cost = c
            }
        }
    }
    best
}
