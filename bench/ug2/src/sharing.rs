use crate::{ambiguity::*, certificate::Audit, data::*, graph::*, program::*, search::*};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::time::Instant;

#[derive(Serialize, Deserialize)]
pub struct Spec {
    world: Seed,
    lim: Limits,
    prior: usize,
    additional: usize,
    prefixes: Vec<usize>,
    regimes: Vec<String>,
    batch: usize,
    policies: Vec<String>,
}
#[derive(Serialize, Deserialize)]
pub struct Schedule {
    pub spec: Spec,
    pub code: Option<Code>,
    pub cost: Cost,
    pub flips: Vec<u16>,
    pub passive: Vec<[u64; D]>,
    pub probe_us: u128,
    pub ran: usize,
    pub direct_us: u128,
    pub fit_us: u128,
    pub fit_n: usize,
}
fn graph(code: Option<&Code>, bound: usize) -> (Plan, u64) {
    let mut p = Plan::default();
    let id = if let Some(c) = code {
        lower(&mut p, c, bound).output
    } else {
        p.path("");
        p.add("none", 0, &[INPUT])
    };
    (p, id)
}
fn observations(
    a: &Arena,
    items: &[u16],
    p: &Plan,
    id: u64,
    bound: usize,
    trace: bool,
) -> Vec<(usize, u16)> {
    let n = a.length();
    p.run(a.rows(items), bound, |_, s| {
        let out = s.value(0, id).unwrap().map();
        (0..items.len())
            .map(|i| {
                let q = (i + 1) * n;
                let j = out[q] as usize;
                let m = if trace {
                    Audit {
                        p,
                        session: s,
                        choices: a,
                        start: i * n + 1,
                    }
                    .result(id, q)
                } else {
                    0
                };
                (if j == 0 { 0 } else { j - i * n }, m)
            })
            .collect()
    })
}
pub fn train(spec: Spec) -> Schedule {
    let start = Instant::now();
    let mut xs = generate(&spec.world, spec.prior, "start", 400 << 40);
    xs.extend(generate(
        &spec.world,
        spec.additional,
        "feedback",
        401 << 40,
    ));
    let bound = spec.lim.bound;
    let b = Basis::new(&xs, 3, bound, "LRPN");
    let (paths, base) = straight(&b, 6, "LRPN");
    let (code, cost) = if let Some(path) = paths.first() {
        (Some(Code::straight(path)), base)
    } else {
        cycles(&b, &spec.lim, true, None)
    };
    let fit = evaluate(&xs, code.as_ref(), bound, false);
    if code.is_some() {
        assert_eq!(fit.hits, xs.len())
    }
    let fit_us = start.elapsed().as_micros();
    let a = Arena::new(&spec.world, 402 << 40, "iid");
    let mut r = Rng(spec.world.seed ^ (403 << 40));
    let n = *spec.prefixes.last().unwrap();
    let assignments = (0..n).map(|_| r.pick(TOTAL) as u16).collect::<Vec<_>>();
    let mut flips = vec![0u16; n];
    let (p, id) = graph(code.as_ref(), bound);
    let now = Instant::now();
    let mut ran = 0;
    p.run(a.rows(&assignments), bound, |g, s| {
        let old = s.value(0, id).unwrap().map().to_vec();
        let proof = s.provenance(0, id);
        for k in 0..D {
            let alt = assignments.iter().map(|v| v ^ (1 << k)).collect::<Vec<_>>();
            s.probe(|trial| {
                let info = trial.intervene(g, 0, INPUT, Some(a.rows(&alt))).unwrap();
                ran += info.ran();
                let out = trial.value(0, id).unwrap().map();
                for (i, entry) in flips.iter_mut().enumerate() {
                    let idx = (i + 1) * a.length();
                    if out[idx] != old[idx] {
                        *entry |= 1 << k
                    }
                }
            });
            assert_eq!(s.provenance(0, id), proof);
            assert_eq!(s.value(0, id).unwrap().map(), old)
        }
    });
    let probe_us = now.elapsed().as_micros();
    let begin = Instant::now();
    let items = (0..n * (D + 1))
        .map(|_| r.pick(TOTAL) as u16)
        .collect::<Vec<_>>();
    let direct = items
        .chunks(spec.batch)
        .flat_map(|v| observations(&a, v, &p, id, bound, false))
        .collect::<Vec<_>>();
    // Passive predictor of impact, ranked by sum of within-output squared
    // imbalances in the observed bit. No matched pairs or structural access.
    let mut passive = vec![];
    for &count in &spec.prefixes {
        let m = count * (D + 1);
        let mut scores = [0; D];
        for (k, v) in scores.iter_mut().enumerate() {
            let mut sums = vec![0i64; a.length() + 1];
            for (&i, &(j, _)) in items[..m].iter().zip(&direct) {
                sums[j] += if i & (1 << k) == 0 { -1 } else { 1 };
            }
            *v = sums.iter().map(|x| (x * x) as u64).sum()
        }
        passive.push(scores)
    }
    let direct_us = begin.elapsed().as_micros();
    Schedule {
        spec,
        code,
        cost,
        flips,
        passive,
        probe_us,
        ran,
        direct_us,
        fit_us,
        fit_n: fit.hits,
    }
}
#[derive(Default, Serialize)]
pub struct Pack {
    pub groups: Vec<(u16, u16, usize, u16)>,
    pub calls: usize,
    pub peak: usize,
    pub layers: usize,
    pub lanes: usize,
    pub us: u128,
    pub wrong: usize,
    pub wrong_payload: usize,
    pub coverage: usize,
}
struct Context<'a> {
    p: &'a Plan,
    id: u64,
    a: &'a Arena,
    bound: usize,
    batch: usize,
}
impl Context<'_> {
    fn split(&self, order: &[usize]) -> Pack {
        let start = Instant::now();
        let mut z = Pack::default();
        let mut pending = vec![(0u16, 0u16, None)];
        while !pending.is_empty() {
            let inputs = pending
                .iter()
                .filter(|(_, _, r)| r.is_none())
                .map(|&(_, v, _)| v)
                .collect::<Vec<_>>();
            z.peak = z.peak.max(pending.len());
            z.lanes += inputs.len();
            z.layers += 1;
            let mut batch = inputs
                .chunks(self.batch)
                .flat_map(|h| {
                    z.calls += 1;
                    observations(self.a, h, self.p, self.id, self.bound, true)
                })
                .collect::<Vec<_>>()
                .into_iter();
            let mut next = vec![];
            for (fixed, bits, old) in pending {
                let (result, support) = old.unwrap_or_else(|| batch.next().unwrap());
                let open = support & !fixed;
                if open == 0 {
                    z.groups.push((fixed, bits, result, support));
                    continue;
                }
                let k = *order.iter().find(|&&i| open & (1 << i) != 0).unwrap();
                let mark = 1 << k;
                next.push((fixed | mark, bits, Some((result, support))));
                next.push((fixed | mark, bits | mark, None))
            }
            assert!(batch.next().is_none());
            pending = next
        }
        assert_eq!(z.groups.len(), z.lanes);
        z.us = start.elapsed().as_micros();
        z
    }
    fn project(&self, mask: u16) -> Pack {
        let start = Instant::now();
        let mut z = Pack::default();
        let inputs = (0..=ALL).filter(|x| x & !mask == 0).collect::<Vec<_>>();
        z.lanes = inputs.len();
        for batch in inputs.chunks(self.batch) {
            z.calls += 1;
            let rows = observations(self.a, batch, self.p, self.id, self.bound, false);
            z.groups
                .extend(batch.iter().zip(rows).map(|(&v, (j, _))| (mask, v, j, 0)));
        }
        z.us = start.elapsed().as_micros();
        z
    }
    fn check(&self, z: &mut Pack, truth: &[usize]) {
        let mut seen = vec![false; TOTAL];
        for &(fixed, bits, reference, support) in &z.groups {
            let free = ALL ^ fixed;
            assert_eq!((support | bits) & free, 0);
            let mut x = free;
            loop {
                let i = (bits | x) as usize;
                assert!(!seen[i]);
                seen[i] = true;
                z.coverage += 1;
                let value = |j: usize| {
                    if j == 0 {
                        0
                    } else {
                        self.a.at(j - 1, i as u16)
                    }
                };
                z.wrong += usize::from(truth[i] != reference);
                z.wrong_payload += usize::from(value(truth[i]) != value(reference));
                if x == 0 {
                    break;
                }
                x = (x - 1) & free
            }
        }
        assert!(seen.iter().all(|&v| v))
    }
}
pub fn test(m: Schedule) -> serde_json::Value {
    let s = &m.spec;
    let (p, id) = graph(m.code.as_ref(), s.lim.bound);
    let mut results = vec![];
    for kind in &s.regimes {
        let a = Arena::new(&s.world, 404 << 40, kind);
        let ctx = Context {
            p: &p,
            id,
            a: &a,
            bound: s.lim.bound,
            batch: s.batch,
        };
        let mut rng = Rng(s.world.seed ^ (405 << 40));
        let mut perm = (0..D).collect::<Vec<_>>();
        rng.perm(&mut perm);
        let mut packs = vec![];
        for (i, &count) in s.prefixes.iter().enumerate() {
            let effect = (0..D)
                .map(|j| {
                    m.flips[..count]
                        .iter()
                        .filter(|&&v| v & (1 << j) != 0)
                        .count()
                })
                .collect::<Vec<_>>();
            let empirical = m.flips[..count].iter().fold(0, |a, x| a | x);
            for name in &s.policies {
                if i + 1 != s.prefixes.len()
                    && !matches!(name.as_str(), "trust" | "active" | "passive")
                {
                    continue;
                }
                let mut order = (0..D).collect::<Vec<_>>();
                match name.as_str() {
                    "trust" | "active" => order.sort_by_key(|&j| std::cmp::Reverse(effect[j])),
                    "passive" => order.sort_by_key(|&j| std::cmp::Reverse(m.passive[i][j])),
                    "wrong" => order.sort_by_key(|&j| effect[j]),
                    "first" => (),
                    "last" => order.reverse(),
                    "random" => order.clone_from(&perm),
                    _ => panic!(),
                }
                let z = if name == "trust" {
                    ctx.project(empirical)
                } else {
                    ctx.split(&order)
                };
                packs.push((count, name, order, z))
            }
        }
        let direct = ctx.project(ALL);
        let gold = direct.groups.iter().map(|v| v.2).collect::<Vec<_>>();
        let relevant = (0..D)
            .filter(|k| (0..TOTAL).any(|i| gold[i] != gold[i ^ (1 << k)]))
            .fold(0, |v, k| v | (1 << k));
        let mut entries = vec![];
        for (count, name, order, mut z) in packs {
            ctx.check(&mut z, &gold);
            if name != "trust" {
                assert_eq!((z.wrong, z.wrong_payload), (0, 0))
            }
            if name != "active" || count != *s.prefixes.last().unwrap() {
                z.groups.clear()
            }
            entries.push(json!({"n":count,"name":name,"order":order,"result":z}))
        }
        results.push(json!({"kind":kind,"oracle":relevant,"entries":entries,"direct_us":direct.us,
            "direct_calls":direct.calls,"distinct":gold.iter().copied().collect::<std::collections::BTreeSet<_>>().len(),
            "absent":gold.iter().filter(|&&v|v==0).count()}))
    }
    json!({"world":s.world,"trained":m.code.is_some(),"nodes":p.n,"edges":p.edges,"panels":results})
}
#[path = "historical.rs"]
pub mod historical;
