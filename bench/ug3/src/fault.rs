//! Fixtures and assessment. The clean expression and intended locations are
//! deliberately outside the learner API. Only "oracle" is privileged.
use crate::{graph::*, revise::*, Rng};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeMap;
#[derive(Serialize, Deserialize, Clone)]
pub struct Spec {
    pub seed: u64,
    pub condition: String,
    pub depth: usize,
    pub k: usize,
    pub labels: usize,
    pub n: usize,
    pub tests: usize,
    pub cap: usize,
    pub bound: usize,
    pub probes: usize,
}
#[derive(Serialize, Deserialize)]
pub struct Model {
    pub spec: Spec,
    pub old: E,
    pub fits: BTreeMap<String, (E, Vec<Stats>)>,
}
pub fn random_tree(r: &mut Rng, k: usize, d: usize) -> E {
    if d == 0 {
        return E::At(r.pick(k));
    }
    let x = r.pick(3);
    let a = random_tree(r, k, if x == 0 { 0 } else { d - 1 });
    let b = random_tree(r, k, if x == 1 { 0 } else { d - 1 });
    a.link(&b, r.pick(3) == 0)
}
pub fn fixture(s: &Spec) -> (E, E, Vec<usize>) {
    let mut r = Rng(s.seed);
    let old = random_tree(&mut r, s.k, s.depth);
    let mut sites = BTreeMap::new();
    old.walk(1, &mut sites);
    let (leaves, inner): (Vec<_>, Vec<_>) = sites
        .keys()
        .copied()
        .partition(|i| sites[i].args().is_none());
    let mut desired = old.clone();
    let mut pos = vec![];
    let alt = |e: &E, r: &mut Rng| {
        if let E::At(i) = e {
            E::At((i + 1 + r.pick(s.k - 1)) % s.k)
        } else {
            unreachable!()
        }
    };
    match s.condition.as_str() {
        "source" | "double" => {
            let mut v = leaves;
            r.perm(&mut v);
            for &i in v.iter().take(if s.condition == "source" { 1 } else { 2 }) {
                desired = desired.replace(i, &alt(sites[&i], &mut r));
                pos.push(i)
            }
        }
        "switch" | "reverse" | "cut" => {
            let i = inner[r.pick(inner.len())];
            let e = sites[&i];
            let (a, b) = e.args().unwrap();
            let g = match s.condition.as_str() {
                "reverse" => b.link(a, matches!(e, E::Or(..))),
                "switch" => a.link(b, !matches!(e, E::Or(..))),
                _ => {
                    if r.pick(2) == 0 {
                        a.clone()
                    } else {
                        b.clone()
                    }
                }
            };
            desired = desired.replace(i, &g);
            pos.push(i)
        }
        "extend" => {
            let i = *sites.keys().nth(r.pick(sites.len())).unwrap();
            let e = sites[&i];
            let t = E::At(r.pick(s.k));
            let flag = r.pick(3) == 0;
            let g = if r.pick(2) == 0 {
                e.link(&t, flag)
            } else {
                t.link(e, flag)
            };
            desired = desired.replace(i, &g);
            pos.push(i)
        }
        "clean" => (),
        _ => panic!("unknown scenario"),
    }
    (old, desired, pos)
}
pub fn scene(r: &mut Rng, k: usize, n: usize, palette: usize, rate: usize) -> Scene {
    let values = (0..n)
        .map(|i| {
            if palette == 0 {
                1 + i as u32
            } else {
                1 + r.pick(palette) as u32
            }
        })
        .collect();
    let mut arcs = vec![];
    for _ in 0..k {
        let mut a = (1..=n as u32).collect::<Vec<_>>();
        r.perm(&mut a);
        for j in &mut a {
            if r.pick(100) < rate {
                *j = 0
            }
        }
        arcs.push(a)
    }
    Scene {
        values,
        arcs,
        root: r.pick(n),
    }
}
pub fn target(e: &E, s: &Scene, start: u32) -> u32 {
    if start == 0 {
        return 0;
    }
    match e {
        E::At(i) => s.arcs[*i][start as usize - 1],
        E::Then(a, b) => target(b, s, target(a, s, start)),
        E::Or(a, b) => {
            let j = target(a, s, start);
            if j == 0 {
                target(b, s, start)
            } else {
                j
            }
        }
    }
}
pub fn project(graph: Scene, e: &E) -> Case {
    let t = target(e, &graph, graph.root as u32 + 1);
    let answer = if t == 0 {
        0
    } else {
        graph.values[t as usize - 1]
    };
    Case {
        obs: Observation { graph, answer },
        target: t,
    }
}
pub fn draws(s: &Spec, correct: &E, salt: u64) -> Vec<Case> {
    let mut r = Rng(s.seed ^ (salt << 42));
    (0..if salt == 1 { s.n } else { s.tests })
        .map(|_| {
            let n = if salt == 3 {
                35 + r.pick(20)
            } else {
                9 + r.pick(9)
            };
            let rate = if salt == 3 { 8 } else { 25 };
            let palette = match salt {
                1 | 2 => s.labels,
                3 => 0,
                4 => 2,
                _ => unreachable!(),
            };
            project(scene(&mut r, s.k, n, palette, rate), correct)
        })
        .collect()
}
pub fn train(spec: Spec) -> Model {
    let (old, truth, sites) = fixture(&spec);
    let rows = draws(&spec, &truth, 1);
    let b = Batch::new(rows.iter().map(|r| &r.obs));
    let mut fits = BTreeMap::new();
    for name in ["joint", "cost", "random", "all", "reuse", "oracle", "twice"] {
        let mut e = old.clone();
        let mut logs = vec![];
        for j in 0..if name == "twice" { 2 } else { 1 } {
            let (repaired, z) = repair(
                &b,
                &e,
                Policy {
                    full: name != "reuse",
                    screen: matches!(name, "joint" | "twice" | "reuse"),
                    shuffle: name == "random",
                    limit: if matches!(name, "all" | "oracle") {
                        spec.bound
                    } else {
                        spec.cap
                    },
                    probes: if name == "all" { spec.probes } else { 0 },
                    oracle: if name == "oracle" {
                        sites.first().copied()
                    } else {
                        None
                    },
                    seed: spec.seed ^ (461 << 40) ^ j,
                },
            );
            let verify = evaluate(&rows, &repaired);
            assert_eq!(verify.hits + z.left, rows.len());
            let end = z.left == 0 || z.left == z.initial;
            logs.push(z);
            e = repaired;
            if end {
                break;
            }
        }
        fits.insert(name.into(), (e, logs));
    }
    Model { spec, old, fits }
}
pub fn test(m: Model) -> serde_json::Value {
    let (old, truth, pos) = fixture(&m.spec);
    assert_eq!(old, m.old);
    let mut results = vec![];
    for (salt, name) in [(2, "iid"), (3, "larger"), (4, "collision")] {
        let cases = draws(&m.spec, &truth, salt);
        let oracle = evaluate(&cases, &truth);
        assert_eq!(oracle.refs, cases.len());
        let base = evaluate(&cases, &old);
        let mut metrics = vec![];
        let mut cache = BTreeMap::new();
        for (arm, (e, logs)) in &m.fits {
            let z = cache
                .entry(e.clone())
                .or_insert_with(|| evaluate(&cases, e));
            let mut harmed = 0;
            let mut rescued = 0;
            for ((a, c), row) in base.picks.iter().zip(&z.picks).zip(&cases) {
                harmed += usize::from(*a == row.target && *c != row.target);
                rescued += usize::from(*a != row.target && *c == row.target)
            }
            let h = &logs[0];
            metrics.push(json!({"arm":arm,"expr":e.name(),"score":z,"same":*e==truth,"changed":*e!=old,"harmed":harmed,"rescued":rescued,
                "located":h.best_site.is_some_and(|id|pos.contains(&id)),"retained":pos.iter().all(|id|h.plausible.contains(id))}))
        }
        results.push(json!({"regime":name,"base":base,"oracle":oracle,"arms":metrics}))
    }
    json!({"seed":m.spec.seed,"condition":m.spec.condition,"before":old.name(),"after":truth.name(),"truth":truth,"faults":pos,"same":truth==old,"results":results})
}
