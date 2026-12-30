//! Pull back the success set through the unchanged part of an executable tree.
//! No target location, operation type or intended intermediate is an input.
use crate::{graph::*, Rng};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};
pub type Nodes = BTreeMap<usize, Map>;
#[derive(Clone)]
pub struct Need {
    pub at: usize,
    pub ok: u128,
}
impl Need {
    fn permits(&self, b: &Batch, r: usize, j: u32) -> bool {
        (self.ok >> (b.local(r, j))) & 1 == 1
    }
}
pub fn obligations(b: &Batch, tree: &E, t: &Nodes) -> BTreeMap<usize, Vec<Need>> {
    let mut all = BTreeMap::new();
    let root =
        b.q.iter()
            .enumerate()
            .map(|(r, &at)| {
                let (a, c) = b.limits[r];
                assert!(c - a < 128);
                let mut ok = u128::from(b.y[r] == 0);
                for j in a..c {
                    if b.values[j] == b.y[r] {
                        ok |= 1 << (j - a + 1)
                    }
                }
                Need { at, ok }
            })
            .collect::<Vec<_>>();
    all.insert(1, root);
    let mut sites = BTreeMap::new();
    tree.walk(1, &mut sites);
    for (&i, e) in &sites {
        if e.args().is_none() {
            continue;
        }
        let (l, h) = (2 * i, 2 * i + 1);
        let mut left = vec![];
        let mut right = vec![];
        for (r, w) in all[&i].iter().enumerate() {
            let (a, c) = b.limits[r];
            let at = w.at;
            let prev = t[&l][at];
            if matches!(e, E::Then(..)) {
                let mut ok = w.ok & 1;
                for (j, &v) in t[&h].iter().enumerate().take(c).skip(a) {
                    if w.permits(b, r, v) {
                        ok |= 1 << (j - a + 1)
                    }
                }
                left.push(Need { at, ok });
                right.push(Need {
                    at: prev as usize,
                    ok: w.ok,
                });
            } else {
                left.push(Need {
                    at,
                    ok: (w.ok & !1) | u128::from(w.permits(b, r, t[&h][at])),
                });
                right.push(if prev == 0 {
                    w.clone()
                } else {
                    Need {
                        at: 0,
                        ok: u128::from(w.permits(b, r, prev)),
                    }
                });
            }
        }
        all.insert(l, left);
        all.insert(h, right);
    }
    all
}
pub fn loss(b: &Batch, need: &[Need], m: &Map) -> usize {
    need.iter()
        .enumerate()
        .filter(|(r, w)| !w.permits(b, *r, m[w.at]))
        .count()
}
pub fn floor(need: &[Need]) -> usize {
    need.iter()
        .filter(|w| if w.at == 0 { w.ok & 1 == 0 } else { w.ok == 0 })
        .count()
}
#[derive(Serialize, Deserialize, Default, Clone)]
pub struct Stats {
    pub initial: usize,
    pub left: usize,
    pub nodes: u64,
    pub edges: u64,
    pub places: usize,
    pub eligible: usize,
    pub generated: usize,
    pub cold_us: u128,
    pub templates: usize,
    pub checks: usize,
    pub fitting: usize,
    pub min_edits: usize,
    pub sites: Vec<usize>,
    pub plausible: Vec<usize>,
    pub first_exact: Option<usize>,
    pub best_site: Option<usize>,
    pub replacement: Option<E>,
    pub probed: usize,
    pub ran: usize,
    pub cold: usize,
    pub built_us: u128,
    pub demand_us: u128,
    pub score_us: u128,
    pub probe_us: u128,
}
fn memo(e: &E, p: &mut Plan, ids: &mut BTreeMap<E, u64>, base: &[u64]) -> u64 {
    if let Some(id) = ids.get(e) {
        return *id;
    }
    let id = match e {
        E::At(k) => base[*k],
        E::Then(a, b) | E::Or(a, b) => {
            let x = memo(a, p, ids, base);
            let y = memo(b, p, ids, base);
            p.add(
                if matches!(e, E::Then(..)) {
                    "then"
                } else {
                    "or"
                },
                0,
                &[x, y],
            )
        }
    };
    ids.insert(e.clone(), id);
    id
}
pub fn effects(b: &Batch, terms: &[E]) -> (Vec<Map>, u64, u64) {
    let mut plan = Plan::default();
    let inputs = plan.basis(b.maps.len());
    let mut table = BTreeMap::new();
    let ids = terms
        .iter()
        .map(|e| memo(e, &mut plan, &mut table, &inputs))
        .collect::<Vec<_>>();
    let rows = plan.run(b, |_, s| {
        ids.iter()
            .map(|&id| s.value(0, id).unwrap().clone())
            .collect()
    });
    (rows, plan.n, plan.edges)
}
pub fn proposals(tree: &E, k: usize, full: bool) -> Vec<E> {
    let mut sites = BTreeMap::new();
    tree.walk(1, &mut sites);
    let mut items = (0..k).map(E::At).collect::<BTreeSet<_>>();
    items.extend(sites.into_values().cloned());
    if full {
        let v = items.iter().collect::<Vec<_>>();
        let mut extra = vec![];
        for x in &v {
            for y in &v {
                for or in [false, true] {
                    extra.push(x.link(y, or))
                }
            }
        }
        items.extend(extra);
    }
    items.into_iter().collect()
}
pub fn distance(x: &E, y: &E) -> usize {
    match (x.args(), y.args()) {
        (Some((a, b)), Some((c, d))) => {
            usize::from(std::mem::discriminant(x) != std::mem::discriminant(y))
                + distance(a, c)
                + distance(b, d)
        }
        _ if x == y => 0,
        _ => x.cost().max(y.cost()),
    }
}
pub struct Policy {
    pub full: bool,
    pub screen: bool,
    pub shuffle: bool,
    pub limit: usize,
    pub probes: usize,
    pub oracle: Option<usize>,
    pub seed: u64,
}
pub fn repair(b: &Batch, e: &E, policy: Policy) -> (E, Stats) {
    let start = Instant::now();
    let mut z = Stats::default();
    let mut sites = BTreeMap::new();
    e.walk(1, &mut sites);
    let terms = proposals(e, b.maps.len(), policy.full);
    z.templates = terms.len();
    let (maps, n, edges) = effects(b, &terms);
    z.nodes = n;
    z.edges = edges;
    let mut p = Plan::default();
    let inputs = p.basis(b.maps.len());
    let mut ids = BTreeMap::new();
    let root = p.lower(e, &inputs, 1, &mut ids);
    z.nodes += p.n;
    z.edges += p.edges;
    p.run(b, |g, s| {
        let now = ids
            .iter()
            .map(|(&i, &node)| (i, s.value(0, node).unwrap().clone()))
            .collect::<Nodes>();
        z.initial = b.loss(&now[&1]);
        z.left = z.initial;
        z.built_us = start.elapsed().as_micros();
        let timer = Instant::now();
        let requirements = obligations(b, e, &now);
        let mut queue = vec![];
        for (&i, &old) in &sites {
            if policy.oracle.is_some_and(|id| id != i) {
                continue;
            }
            z.places += 1;
            let lower = floor(&requirements[&i]);
            if lower == 0 {
                z.plausible.push(i)
            }
            let priority = if policy.screen { lower } else { 0 };
            for (j, t) in terms.iter().enumerate() {
                if t == old {
                    continue;
                }
                z.generated += 1;
                if priority == 0 {
                    z.eligible += 1
                }
                queue.push((priority, distance(old, t), old.cost(), i, j))
            }
        }
        if policy.shuffle {
            Rng(policy.seed).perm(&mut queue)
        } else {
            queue.sort_unstable()
        }
        z.demand_us = timer.elapsed().as_micros();
        let timer = Instant::now();
        let mut best = e.clone();
        let mut checked = vec![];
        let mut sampler = Rng(policy.seed ^ (301 << 40));
        let mut winner = None;
        let mut answers = BTreeSet::new();
        let mut first_cost = usize::MAX;
        for (lo, d, _, i, j) in queue {
            if z.checks >= policy.limit {
                break;
            }
            if policy.screen && lo > 0 && z.left == 0 {
                break;
            }
            z.checks += 1;
            let err = loss(b, &requirements[&i], &maps[j]);
            if err == 0 {
                z.fitting += 1;
                answers.insert(i);
                if z.first_exact.is_none() {
                    z.first_exact = Some(z.checks)
                }
                if d < first_cost {
                    first_cost = d;
                    z.min_edits = 0
                }
                if d == first_cost {
                    z.min_edits += 1
                }
            }
            if err < z.left {
                best = e.replace(i, &terms[j]);
                z.best_site = Some(i);
                z.left = err;
                z.replacement = Some(terms[j].clone());
                winner = Some((i, j, err));
            }
            if checked.len() < policy.probes {
                checked.push((i, j, err))
            } else if policy.probes > 0 {
                let u = sampler.pick(z.checks);
                if u < policy.probes {
                    checked[u] = (i, j, err)
                }
            }
        }
        z.sites = answers.into_iter().collect();
        z.score_us = timer.elapsed().as_micros();
        if policy.probes > 0 {
            if let Some(row) = winner {
                if !checked.contains(&row) {
                    checked.push(row)
                }
            }
        }
        let before = s.provenance(0, root);
        for (i, j, err) in checked {
            let t = Instant::now();
            let mut cold = Plan::default();
            let base = cold.basis(b.maps.len());
            let output = cold.lower(&e.replace(i, &terms[j]), &base, 1, &mut BTreeMap::new());
            let expected = cold.run(b, |_, st| st.value(0, output).unwrap().clone());
            z.cold_us += t.elapsed().as_micros();
            let t = Instant::now();
            s.probe(|probe| {
                let trace = probe
                    .intervene(g, 0, ids[&i], Some(maps[j].clone()))
                    .unwrap();
                let output = probe.value(0, root).unwrap();
                assert_eq!(output, &expected);
                assert_eq!(b.loss(output), err);
                for (r, &q) in b.q.iter().enumerate() {
                    let w = &requirements[&i][r];
                    assert_eq!(
                        w.permits(b, r, maps[j][w.at]),
                        b.values[output[q] as usize] == b.y[r]
                    );
                }
                z.probed += 1;
                z.ran += trace.ran();
                z.cold += cold.n as usize;
            });
            assert_eq!(s.value(0, root).unwrap(), &now[&1]);
            assert_eq!(s.provenance(0, root), before);
            z.probe_us += t.elapsed().as_micros()
        }

        (best, z)
    })
}
