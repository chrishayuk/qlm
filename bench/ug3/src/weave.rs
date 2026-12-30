use crate::{bind::sample, graph::*, join::*, matrix::*, relation::Raw, revise::effects, Rng};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{collections::HashMap, time::Instant};
#[derive(Serialize, Deserialize)]
pub struct Spec {
    seed: u64,
    depth: usize,
    labels: usize,
    tests: usize,
    budget: Limit,
}
pub struct Data {
    pub graphs: Vec<Raw>,
    pub b: Batch,
    pub truth: Map,
}
fn build(s: &Spec, name: &str) -> Data {
    let mut z = Rng(s.seed);
    let rule = (0..s.depth).map(|_| z.pick(2)).collect::<Vec<_>>();
    let train = name == "learn";
    let mut r = Rng(s.seed ^ if train { 0xc6800a } else { 0x8e6715 });
    let mut q = Rng(s.seed ^ if train { 0xbc3434 } else { 0x2127de });
    let mut graphs = vec![];
    let mut truth = vec![];
    let mut rows = vec![];
    for _ in 0..if train { s.labels } else { s.tests } {
        let mut g = sample(&mut r, &rule, if train { "interior" } else { name }, !train);
        if matches!(name, "redirect" | "sham" | "erase") {
            g = g.change(name)
        }
        g.shuffle(&mut q, true, true);
        let target = g.answers[0];
        let values = g.raw.values.clone();
        rows.push(Observation {
            answer: values[target as usize - 1],
            graph: Scene {
                root: g.raw.root,
                arcs: vec![vec![0; values.len()]],
                values,
            },
        });
        truth.push(target);
        graphs.push(g.raw)
    }
    let b = Batch::new(&rows);
    Data { graphs, b, truth }
}
#[derive(Serialize, Deserialize)]
pub struct Trial {
    pub arm: String,
    pub fit: Fit,
    pub groups: Vec<Vec<usize>>,
    pub first: Vec<Term>,
    pub last: Vec<Term>,
    pub same: Vec<Term>,
}
#[derive(Serialize, Deserialize)]
pub struct Model {
    s: Spec,
    trials: Vec<Trial>,
    nodes: u64,
    derivation_us: u128,
}
pub fn infer(b: &mut Batch, all: &[Term], maps: &[Map], arm: &str, lim: Limit) -> Trial {
    let mut index = HashMap::<&Map, usize>::new();
    let mut groups: Vec<Vec<usize>> = vec![];
    for (i, m) in maps.iter().enumerate() {
        if i >= 21
            && match arm {
                "none" => true,
                "positive" => i >= 273,
                "negative" => i < 273,
                _ => false,
            }
        {
            continue;
        }
        if let Some(&j) = index.get(m) {
            groups[j].push(i)
        } else {
            index.insert(m, groups.len());
            groups.push(vec![i])
        }
    }
    b.maps = groups.iter().map(|g| maps[g[0]].clone()).collect();
    let ops = (0..groups.len()).map(E::At).collect::<Vec<_>>();
    let fit = learn(b, &ops, lim);
    let decode = |w: &[usize], last: bool| {
        w.iter()
            .map(|&i| {
                let g = &groups[i];
                all[if last { *g.last().unwrap() } else { g[0] }].clone()
            })
            .collect::<Vec<_>>()
    };
    let (first, last, same) = (
        decode(&fit.first, false),
        decode(&fit.last, false),
        decode(&fit.first, true),
    );
    Trial {
        arm: arm.into(),
        fit,
        groups,
        first,
        last,
        same,
    }
}
pub fn train(s: Spec) -> Model {
    let mut data = build(&s, "learn");
    let start = Instant::now();
    let terms = vocabulary();
    assert_eq!(terms.len(), 525);
    let (maps, nodes) = derive(&data.graphs, &terms);
    let derivation_us = start.elapsed().as_micros();
    let trials = ["none", "positive", "negative", "all"]
        .iter()
        .map(|arm| infer(&mut data.b, &terms, &maps, arm, s.budget))
        .collect();
    Model {
        s,
        trials,
        nodes,
        derivation_us,
    }
}
pub fn assess(data: &Data, program: &[Term]) -> serde_json::Value {
    if program.is_empty() {
        return json!(null);
    }
    let clock = Instant::now();
    let (m, nodes, edges) = deploy(&data.graphs, program);
    let us = clock.elapsed().as_micros();
    let b = &data.b;
    let picks =
        b.q.iter()
            .enumerate()
            .map(|(i, &j)| b.local(i, m[j]))
            .collect::<Map>();
    let refs = picks
        .iter()
        .zip(&data.truth)
        .filter(|(a, b)| a == b)
        .count();
    let hits = b.y.len() - b.loss(&m);
    let missing = picks.iter().filter(|&&a| a == 0).count();
    json!({"picks":picks,"hits":hits,"refs":refs,"null":missing,"us":us,"nodes":nodes,"edges":edges})
}
pub fn test(m: Model) -> serde_json::Value {
    let s = &m.s;
    let mut results = vec![];
    for name in [
        "learn",
        "clean",
        "cycle",
        "wide",
        "fanout",
        "both",
        "triangles",
        "redirect",
        "sham",
        "erase",
    ] {
        let mut d = build(s, name);
        let target = &d.truth;
        let mut rows = vec![];
        for a in &m.trials {
            if a.first.is_empty() {
                rows.push(json!(null));
                continue;
            }
            let first = assess(&d, &a.first);
            let last = assess(&d, &a.last);
            let alternate = assess(&d, &a.same);
            if name == "learn" {
                for g in [&first, &last, &alternate] {
                    assert_eq!(g["hits"], s.labels)
                }
            }
            let (maps, _) = derive(&d.graphs, &a.first);
            d.b.maps = maps;
            let expr = (0..a.first.len())
                .map(E::At)
                .reduce(|a, b| a.link(&b, false))
                .unwrap();
            let (maps, _, _) = effects(&d.b, &[expr]);
            assert_eq!(maps[0], deploy(&d.graphs, &a.first).0);
            let mut ablated = vec![];
            if name == "clean" {
                for i in 0..a.first.len() {
                    let mut p = a.first.clone();
                    p.remove(i);
                    ablated.push(assess(&d, &p))
                }
            }
            rows.push(json!({"first":first,"last":last,"alternate":alternate,"without":ablated}))
        }
        results.push(json!({"name":name,"target":target,"rows":rows}))
    }
    let names = m
        .trials
        .iter()
        .map(|a| a.first.iter().map(Term::name).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    json!({"arms":names,"results":results})
}
