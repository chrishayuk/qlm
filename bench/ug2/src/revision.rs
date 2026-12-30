//! Identical evidence and operator language across all generators.
use crate::{data::*, program::*, search::*};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeMap;
#[derive(Clone, Serialize, Deserialize)]
pub struct Spec {
    pub world: Seed,
    pub prior: usize,
    pub curve: Vec<usize>,
    pub tests: usize,
    pub lim: Limits,
    pub shortlist: usize,
    pub fixed: usize,
    pub arms: Vec<String>,
    pub regimes: Vec<String>,
}
#[derive(Serialize, Deserialize)]
pub struct Choice {
    pub code: Option<Code>,
    pub bytes: usize,
    pub cost: Cost,
    pub retained: usize,
    pub new_hits: usize,
    pub us: u128,
}
#[derive(Serialize, Deserialize)]
pub struct Stage {
    pub n: usize,
    pub basis_us: u128,
    pub basis_nodes: u64,
    pub fresh_us: u128,
    pub old_survivors: Vec<String>,
    pub choices: BTreeMap<String, Choice>,
}
#[derive(Serialize, Deserialize)]
pub struct Revision {
    pub spec: Spec,
    pub initial: Vec<String>,
    pub initial_us: u128,
    pub initial_cost: Cost,
    pub stages: Vec<Stage>,
}
fn one(v: &[String]) -> Option<Code> {
    v.first().map(|p| Code::straight(p))
}
fn choice(code: Option<Code>, cost: Cost, old: &[Trial], new: &[Trial], lim: &Limits) -> Choice {
    let (retained, new_hits, us, bytes) = if let Some(c) = &code {
        let xs = [old, new].concat();
        let fit = evaluate(&xs, Some(c), lim.bound, false);
        let hits = xs
            .iter()
            .zip(&fit.pred)
            .map(|(x, &j)| usize::from(j != 0 && x.text[j - 1] == x.goal))
            .collect::<Vec<_>>();
        let (a, b) = hits.split_at(old.len());
        assert_eq!(fit.hits, a.iter().sum::<usize>() + b.iter().sum::<usize>());
        (
            a.iter().sum(),
            b.iter().sum(),
            fit.us,
            serde_json::to_vec(c).unwrap().len(),
        )
    } else {
        (0, 0, 0, 0)
    };
    Choice {
        code,
        bytes,
        cost,
        retained,
        new_hits,
        us,
    }
}
fn distance_one(a: &str, b: &str) -> bool {
    let (s, t) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    if t.len() == s.len() {
        return s.bytes().zip(t.bytes()).filter(|(x, y)| x != y).count() <= 1;
    }
    if t.len() > s.len() + 1 {
        return false;
    }
    (0..t.len()).any(|i| s[..i] == t[..i] && s[i..] == t[i + 1..])
}
pub fn train(spec: Spec) -> Revision {
    const OPS: &str = "LRPN";
    let lim = &spec.lim;
    let old = generate(&spec.world, spec.prior, "start", 1 << 40);
    let extra = generate(
        &spec.world,
        *spec.curve.last().unwrap(),
        "feedback",
        2 << 40,
    );
    let a = Basis::new(&old, 3, lim.bound, OPS);
    let (initial, initial_cost) = straight(&a, spec.fixed, OPS);
    let mut stages = vec![];
    for &n in &spec.curve {
        let new = &extra[..n];
        let both = [&old[..], new].concat();
        let b = Basis::new(new, 3, lim.bound, OPS);
        let joint = Basis::new(&both, 3, lim.bound, OPS);
        let mut choices = BTreeMap::new();
        let (old_survivors, reopen) = filter(&b, &initial);
        let (fresh, refit) = straight(&joint, spec.fixed, OPS);
        assert_eq!(old_survivors, fresh);
        for arm in &spec.arms {
            let (program, cost) = match arm.as_str() {
                "frozen" => (one(&initial), Cost::default()),
                "reject" | "tier" | "near" => {
                    let allowed = initial
                        .iter()
                        .filter(|s| match arm.as_str() {
                            "reject" => s == &initial.first().unwrap(),
                            "tier" => s.len() == initial.first().unwrap().len(),
                            _ => distance_one(s, initial.first().unwrap()),
                        })
                        .cloned()
                        .collect::<Vec<_>>();
                    let (v, c) = filter(&b, &allowed);
                    (one(&v), c)
                }
                "restore" => (one(&old_survivors), reopen.clone()),
                "refit" => (one(&fresh), refit.clone()),
                "forget" => {
                    let (v, c) = straight(&b, spec.fixed, OPS);
                    (one(&v), c)
                }
                _ if !fresh.is_empty() => (one(&fresh), Cost::default()),
                _ => {
                    let mut l = lim.clone();
                    let shuffle = match arm.as_str() {
                        "budget" | "random" => {
                            l.proposals = spec.shortlist;
                            (arm == "random").then_some(spec.world.seed ^ (77 << 40))
                        }
                        "minimal" => {
                            l.depth = 1;
                            None
                        }
                        "first_plus" => {
                            l.nodes *= 10;
                            None
                        }
                        "grow" | "first" => None,
                        _ => panic!("unknown {arm}"),
                    };
                    cycles(&joint, &l, !arm.starts_with("first"), shuffle)
                }
            };
            let c = choice(program, cost, &old, new, lim);
            if c.code.is_some() && !matches!(arm.as_str(), "frozen" | "forget") {
                assert_eq!((c.retained, c.new_hits), (old.len(), n))
            }
            choices.insert(arm.clone(), c);
        }
        stages.push(Stage {
            n,
            basis_us: b.us,
            basis_nodes: b.nodes,
            fresh_us: joint.us,
            old_survivors,
            choices,
        })
    }
    Revision {
        spec,
        initial,
        initial_us: a.us,
        initial_cost,
        stages,
    }
}
pub fn test(r: Revision) -> serde_json::Value {
    let s = &r.spec;
    let mut panels = BTreeMap::new();
    for regime in &s.regimes {
        let salt = match regime.as_str() {
            "iid" | "reordered" | "duplicates" | "relocate" => 10,
            "gaps" => 11,
            "long" => 12,
            "boundary" => 13,
            "absent" => 14,
            _ => panic!(),
        };
        let xs = generate(&s.world, s.tests, regime, salt << 40);
        let mut cache = BTreeMap::new();
        let mut programs = vec![];
        let mut stages = vec![];
        for stage in &r.stages {
            let mut choices = BTreeMap::new();
            for (arm, c) in &stage.choices {
                let index = cache.entry(c.code.clone()).or_insert_with(|| {
                    let grade = evaluate(
                        &xs,
                        c.code.as_ref(),
                        s.lim.bound,
                        regime == "long" || regime == "iid",
                    );
                    let k = programs.len();
                    programs.push(grade);
                    k
                });
                choices.insert(arm, *index);
            }
            stages.push(json!({"n":stage.n,"choices":choices}));
        }
        panels.insert(regime, json!({"programs":programs,"stages":stages}));
    }
    json!({"world":s.world,"panels":panels})
}
