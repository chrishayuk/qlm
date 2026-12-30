//! Recurrent changes hidden in a source distribution. Only the old graph
//! and observed terminal feedback are passed into the fit functions.
use crate::{
    fault::{project, random_tree, scene},
    graph::*,
    revise::*,
    strategy::*,
    Rng,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{collections::BTreeMap, time::Instant};
#[derive(Clone, Serialize, Deserialize)]
pub struct Spec {
    seed: u64,
    history: usize,
    targets: usize,
    n: usize,
    tests: usize,
    caps: Vec<usize>,
    bound: usize,
    k: usize,
    train_depth: usize,
    test_depth: usize,
}
#[derive(Serialize, Deserialize)]
pub struct Model {
    spec: Spec,
    bank: Vec<Entry>,
    cost: usize,
    learn_us: u128,
    targets: Vec<Strategies>,
}
fn remap(e: &E, k: usize) -> E {
    match e {
        E::At(x) => E::At(k + x),
        E::Or(a, b) | E::Then(a, b) => remap(a, k).link(&remap(b, k), matches!(e, E::Or(..))),
    }
}
fn world(s: &Spec, slot: usize, kind: usize) -> (E, E, usize) {
    let src = kind == 0;
    let mut r = Rng(s.seed ^ ((slot as u64 + if src { 1 } else { 10000 }) << 36));
    let mut old = random_tree(&mut r, s.k, if src { s.train_depth } else { s.test_depth });
    if !src {
        old = remap(&old, s.k)
    }
    let mut sites = BTreeMap::new();
    old.walk(1, &mut sites);
    let inner = sites
        .keys()
        .filter(|&&i| i > 1 && sites[&i].args().is_some())
        .copied()
        .collect::<Vec<_>>();
    let i = inner[r.pick(inner.len())];
    let node = sites[&i];
    let mut law = [0, 1, 2, 3];
    Rng(s.seed ^ (55 << 41)).perm(&mut law);
    let op = matches!(node, E::Or(..));
    let (a, b) = node.args().unwrap();
    let rule = law[(i % 2 + 2 * usize::from(op) + usize::from(kind == 2)) % 4];
    let change = match rule {
        0 => a.link(b, !op),
        1 => b.link(a, op),
        2 => a.clone(),
        _ => b.clone(),
    };
    let truth = old.replace(i, &change);
    (old, truth, i)
}
fn examples(s: &Spec, slot: usize, kind: usize, test: bool, e: &E) -> Vec<Case> {
    let mut r = Rng(s.seed
        ^ ((slot as u64 + if kind == 0 { 30000 } else { 60000 }) << 36)
        ^ ((test as u64) << 61));
    (0..if test { s.tests } else { s.n })
        .map(|_| {
            let n = if test { 37 } else { 13 };
            project(
                scene(
                    &mut r,
                    if kind == 0 { s.k } else { 2 * s.k },
                    n,
                    if test { 0 } else { 4 },
                    if test { 11 } else { 20 },
                ),
                e,
            )
        })
        .collect()
}
pub fn train(s: Spec) -> Model {
    let t = Instant::now();
    let mut bank = vec![];
    let mut cost = 0;
    for j in 0..s.history {
        let (old, goal, _) = world(&s, j, 0);
        let data = examples(&s, j, 0, false, &goal);
        let b = Batch::new(data.iter().map(|r| &r.obs));
        let (e, z) = repair(
            &b,
            &old,
            Policy {
                screen: false,
                full: true,
                shuffle: false,
                limit: s.bound,
                oracle: None,
                seed: 0,
                probes: 0,
            },
        );
        assert!(z.generated <= s.bound);
        cost += z.checks;
        if let Some(edit) = extract(&old, &z) {
            assert_eq!(evaluate(&data, &e).hits, data.len());
            bank.push(edit)
        }
    }
    let learn_us = t.elapsed().as_micros();
    let mut targets = vec![];
    for j in 0..s.targets {
        for kind in 1..=2 {
            let (old, goal, _) = world(&s, j, kind);
            let data = examples(&s, j, kind, false, &goal);
            let b = Batch::new(data.iter().map(|r| &r.obs));
            targets.push(rank(
                &b,
                &old,
                &bank,
                &s.caps,
                s.seed ^ ((j as u64 + 601) << 40),
                s.bound,
            ))
        }
    }
    Model {
        spec: s,
        bank,
        cost,
        learn_us,
        targets,
    }
}
pub fn test(m: Model) -> serde_json::Value {
    let mut all = vec![];
    for (idx, result) in m.targets.into_iter().enumerate() {
        let j = idx / 2;
        let kind = 1 + idx % 2;
        let (old, goal, site) = world(&m.spec, j, kind);
        let data = examples(&m.spec, j, kind, true, &goal);
        let baseline = evaluate(&data, &old);
        assert_eq!(evaluate(&data, &goal).refs, data.len());
        let mut cache = BTreeMap::new();
        let mut rows = vec![];
        for (policy, fs) in result.fits {
            for v in fs {
                let z = cache
                    .entry(v.tree.clone())
                    .or_insert_with(|| evaluate(&data, &v.tree));
                rows.push(json!({"policy":policy,"budget":v.count,"fits":v.left==0,"recovered":v.tree==goal,
                "located":v.site==Some(site),"changed":v.tree!=old,"tested":v.tested,"correct":z.refs,"n":z.n}))
            }
        }
        all.push(json!({"example":j,"kind":kind,"site":site,"prior":baseline.refs,"old":old.name(),"truth":goal.name(),"initial":result.initial,"rows":rows}))
    }
    json!({"seed":m.spec.seed,"panels":all})
}
