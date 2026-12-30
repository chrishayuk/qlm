//! Locally exact terminal credit for recursive graph changes.
use crate::{
    cover::{Path, Test},
    egraph::*,
    graph::*,
    orbit::Loop,
    rewrite,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    time::Instant,
};
#[derive(Serialize, Deserialize, Clone)]
pub struct Limit {
    pub depth: usize,
    pub probes: usize,
    pub width: usize,
    pub checks: usize,
    pub conditions: usize,
    pub words: usize,
    pub min: usize,
}
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Change {
    pub at: Scope,
    pub low: usize,
    pub high: usize,
    pub cond: Test,
    pub yes: bool,
    pub write: Code,
    pub gain: usize,
    pub saved: usize,
    pub improved: Vec<usize>,
}
#[derive(Default, Serialize, Deserialize)]
pub struct Log {
    pub n: usize,
    pub before: usize,
    pub after: usize,
    pub places: usize,
    pub prefixes: usize,
    pub paths: usize,
    pub candidates: usize,
    pub checks: usize,
    pub conditional: usize,
    pub words: usize,
    pub loops: usize,
    pub clipped: usize,
    pub clipped_guards: usize,
    pub halted: bool,
    pub proposed: Option<Change>,
    pub cost: usize,
    pub size: usize,
    pub nodes: u64,
    pub preparation_us: u128,
    pub search_us: u128,
    pub us: u128,
}
struct Guard {
    mask: u128,
    test: Test,
    yes: bool,
}
struct Action {
    ids: Map,
    body: Code,
}
fn options(b: &Batch, x: Map, all: u128, lim: &Limit, z: &mut Log) -> (Vec<Action>, Vec<Guard>) {
    let mut seen = HashSet::new();
    seen.insert(x.clone());
    let mut q = vec![Action {
        ids: x,
        body: vec![],
    }];
    let mut masks = HashSet::from([0, all]);
    let mut predicates = vec![Guard {
        mask: all,
        test: Test::Always,
        yes: true,
    }];
    let mut i = 0;
    while i < q.len() {
        if q[i].body.len() <= lim.probes {
            let v = q[i]
                .body
                .iter()
                .map(|op| {
                    if let Op::Move(a) = op {
                        *a
                    } else {
                        unreachable!()
                    }
                })
                .collect::<Path>();
            let mut symbols = BTreeMap::new();
            let mut used = 0u128;
            for (r, &a) in q[i].ids.iter().enumerate() {
                if a != 0 {
                    used |= 1 << r;
                    *symbols.entry(b.values[a as usize]).or_insert(0u128) |= 1u128 << r
                }
            }
            let mut add = |m: u128, test: Test| {
                for yes in [true, false] {
                    let mask = if yes { m } else { m ^ all };
                    if masks.insert(mask) {
                        if predicates.len() < lim.conditions {
                            predicates.push(Guard {
                                mask,
                                test: test.clone(),
                                yes,
                            })
                        } else {
                            z.clipped_guards += 1
                        }
                    }
                }
            };
            add(used, Test::Present(v.clone()));
            for (w, m) in symbols {
                if m.count_ones() as usize >= lim.min {
                    add(m, Test::Is(v.clone(), w))
                }
            }
        }
        if q[i].body.len() < lim.depth {
            for (j, m) in b.maps.iter().enumerate() {
                let ids = q[i].ids.iter().map(|&u| m[u as usize]).collect::<Map>();
                if ids.iter().all(|&a| a == 0) || !seen.insert(ids.clone()) {
                    continue;
                }
                if q.len() == lim.width {
                    z.clipped += 1;
                    break;
                }
                let mut body = q[i].body.clone();
                body.push(Op::Move(j));
                q.push(Action { ids, body })
            }
        }
        i += 1
    }
    z.paths += q.len();
    z.words += predicates.len();
    (q, predicates)
}
struct Search<'a> {
    b: &'a Batch,
    old: &'a Effects,
    limits: &'a Limit,
    pool: &'a [Loop],
    prior: &'a [(Code, Map)],
    all: u128,
    safe: u128,
    rank: (i32, usize, usize),
    z: Log,
}
impl Search<'_> {
    fn visit(&mut self, code: &Code, scope: &Scope, mut x: Map, outer: &Map) {
        let b = self.b;
        let effects = &self.old.members[scope];
        let mut after = vec![outer.clone()];
        for map in effects.iter().rev() {
            let tail = after.last().unwrap();
            let next = map.iter().map(|&a| tail[a as usize]).collect();
            after.push(next)
        }
        after.reverse();
        for l in 0..=code.len() {
            if self.z.halted {
                return;
            }
            let mut active = 0u128;
            for (i, &u) in x.iter().enumerate() {
                if u > 0 {
                    active |= 1 << i
                }
            }
            if active & !self.safe != 0 {
                self.z.prefixes += 1;
                let (mut acts, guards) = options(b, x.clone(), active, self.limits, &mut self.z);
                for (op, m) in self.pool.iter().zip(&self.old.loops) {
                    acts.push(Action {
                        body: vec![Op::Iter(op.clone())],
                        ids: x.iter().map(|&a| m[a as usize]).collect(),
                    })
                }
                for (prior, m) in self.prior {
                    acts.push(Action {
                        body: prior.clone(),
                        ids: x.iter().map(|&a| m[a as usize]).collect(),
                    })
                }
                for h in l..=code.len() {
                    self.z.places += 1;
                    let removed = size(&code[l..h]);
                    for new in &acts {
                        self.z.candidates += 1;
                        let mut correct = 0u128;
                        for (r, (&a, &y)) in new.ids.iter().zip(&b.y).enumerate() {
                            correct |= u128::from(b.values[after[h][a as usize] as usize] == y) << r
                        }
                        let gains = correct & !self.safe;
                        if gains == 0 || -(gains.count_ones() as i32) > self.rank.0 {
                            continue;
                        }
                        let breaks = active & self.safe & !correct;
                        let added = size(&new.body);
                        for g in &guards {
                            if self.z.checks == self.limits.checks {
                                self.z.halted = true;
                                return;
                            }
                            self.z.checks += 1;
                            if g.mask & breaks != 0 {
                                continue;
                            }
                            let improved = gains & g.mask;
                            if improved == 0 {
                                continue;
                            }
                            let unconditional = matches!(g.test, Test::Always);
                            let adjustment = if unconditional {
                                self.z.cost - removed
                            } else {
                                self.z.cost + 1 + test_cost(&g.test)
                            };
                            let gain = improved.count_ones() as usize;
                            let rank = (-(gain as i32), adjustment + added, removed);
                            if !unconditional {
                                self.z.conditional += 1
                            }
                            if rank < self.rank {
                                self.rank = rank;
                                self.z.proposed = Some(Change {
                                    at: scope.clone(),
                                    low: l,
                                    high: h,
                                    cond: g.test.clone(),
                                    yes: g.yes,
                                    write: new.body.clone(),
                                    gain,
                                    saved: breaks.count_ones() as usize,
                                    improved: (0..b.y.len())
                                        .filter(|&i| improved & (1 << i) != 0)
                                        .collect(),
                                })
                            }
                            if unconditional {
                                break;
                            }
                        }
                    }
                }
            }
            if l == code.len() {
                break;
            }
            if let Op::Cond(_, yes, no) = &code[l] {
                let mut key = scope.clone();
                key.push((l, true));
                let guard = &self.old.guards[&key];
                for (flag, path) in [(true, yes), (false, no)] {
                    *key.last_mut().unwrap() = (l, flag);
                    let entry = x
                        .iter()
                        .map(|&a| {
                            if (guard[a as usize] != 0) == flag {
                                a
                            } else {
                                0
                            }
                        })
                        .collect();
                    self.visit(path, &key, entry, &after[l + 1])
                }
            }
            for u in &mut x {
                *u = effects[l][*u as usize]
            }
        }
    }
}
pub fn enact(code: &mut Code, h: &Change) {
    let path = sub(code, &h.at);
    let prev = path[h.low..h.high].to_vec();
    let insert = if matches!(h.cond, Test::Always) {
        h.write.clone()
    } else {
        let (yes, no) = if h.yes {
            (h.write.clone(), prev)
        } else {
            (prev, h.write.clone())
        };
        vec![Op::Cond(h.cond.clone(), yes, no)]
    };
    path.splice(h.low..h.high, insert);
}
pub fn revise(rows: &[Case], code: &mut Code, lim: &Limit, iterate: bool) -> Log {
    revise_with(rows, code, lim, iterate, &[])
}
pub fn revise_with(
    rows: &[Case],
    code: &mut Code,
    lim: &Limit,
    iterate: bool,
    prior: &[Code],
) -> Log {
    let t = Instant::now();
    let mut b = Batch::new(rows.iter().map(|x| &x.obs));
    let n = b.y.len();
    assert!(n <= 128 && lim.width > 0 && lim.conditions > 0 && b.y.iter().all(|&y| y > 0));
    let pool = if iterate {
        rewrite::language(
            &b,
            &[],
            &rewrite::Policy {
                words: lim.words,
                min: lim.min,
                budget: 0,
                unroll: 0,
            },
        )
    } else {
        vec![]
    };
    let imports = prior
        .iter()
        .map(|c| (c.clone(), execute(&mut b, c, &[]).root))
        .collect::<Vec<_>>();
    let old = execute(&mut b, code, &pool);
    let mut safe = 0u128;
    for (i, (&q, &y)) in b.q.iter().zip(&b.y).enumerate() {
        safe |= u128::from(b.values[old.root[q] as usize] == y) << i
    }
    let before = safe.count_ones() as usize;
    let z = Log {
        n,
        before,
        after: before,
        cost: size(code),
        nodes: old.nodes,
        loops: pool.len(),
        preparation_us: t.elapsed().as_micros(),
        ..Log::default()
    };
    let mut search = Search {
        b: &b,
        old: &old,
        prior: &imports,
        pool: &pool,
        limits: lim,
        safe,
        all: u128::MAX >> (128 - n),
        rank: (0, usize::MAX, 0),
        z,
    };
    let start = Instant::now();
    if safe != search.all {
        let x = b.q.iter().map(|&a| a as u32).collect();
        search.visit(code, &vec![], x, &(0..b.values.len() as u32).collect());
    }
    let picked = search.rank.1;
    let mut z = search.z;
    z.search_us = start.elapsed().as_micros();
    if let Some(h) = &z.proposed {
        enact(code, h);
        z.after += h.gain;
        let y = execute(&mut b, code, &[]);
        assert_eq!(n - b.loss(&y.root), z.after);
        for (i, &q) in b.q.iter().enumerate() {
            let hit = b.values[y.root[q] as usize] == b.y[i];
            assert_eq!(hit, (safe & (1 << i) != 0) || h.improved.contains(&i));
        }
        assert_eq!(size(code), picked)
    }
    z.size = size(code);
    z.us = t.elapsed().as_micros();
    z
}
