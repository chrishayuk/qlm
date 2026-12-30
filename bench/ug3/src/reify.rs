use crate::{
    bind::sample,
    graph::*,
    join::Limit,
    matrix::*,
    weave::{assess, infer, Data, Trial},
    Rng,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{collections::BTreeMap, time::Instant};
#[derive(Serialize, Deserialize)]
pub struct Spec {
    seed: u64,
    depth: usize,
    labels: usize,
    tests: usize,
    episodes: usize,
    budget: Limit,
}
fn population(s: &Spec, episode: usize, reverse: bool, test: bool) -> Data {
    let k = s.seed ^ (73729131 * (1 + episode as u64));
    let mut choice = Rng(k);
    let inv = (choice.pick(2) == 1) ^ reverse;
    let rule = if episode < s.episodes {
        vec![choice.pick(2)]
    } else if episode == s.episodes {
        vec![1; s.depth]
    } else {
        (0..s.depth).map(|_| choice.pick(2)).collect()
    };
    let mut r = Rng(k ^ if test { 0xf1374c } else { 0x772311 });
    let mut graphs = vec![];
    let mut truth = vec![];
    let mut rows = vec![];
    for _ in 0..if test { s.tests } else { s.labels } {
        let mut g = sample(&mut r, &rule, if test { "cycle" } else { "interior" }, true);
        g.shuffle(&mut r, true, true);
        if inv {
            for (x, y) in &mut g.raw.arcs {
                std::mem::swap(x, y)
            }
        }
        let y = g.answers[0];
        let values = g.raw.values.clone();
        rows.push(Observation {
            answer: values[y as usize - 1],
            graph: Scene {
                root: g.raw.root,
                arcs: vec![vec![0; values.len()]],
                values,
            },
        });
        truth.push(y);
        graphs.push(g.raw)
    }
    Data {
        graphs,
        b: Batch::new(&rows),
        truth,
    }
}
#[derive(Serialize, Deserialize)]
struct Attempt {
    probes: Vec<Term>,
    trial: Trial,
    elapsed_us: u128,
    nodes: u64,
}
fn attempt(data: &mut Data, probes: Vec<Term>, name: &str, budget: Limit) -> Attempt {
    let start = Instant::now();
    let guards = probes
        .iter()
        .map(|p| Term::One(Box::new(p.clone())))
        .collect::<Vec<_>>();
    let ops = expand(&guards);
    let (maps, nodes) = derive(&data.graphs, &ops);
    let trial = infer(&mut data.b, &ops, &maps, name, budget);
    Attempt {
        probes,
        trial,
        elapsed_us: start.elapsed().as_micros(),
        nodes,
    }
}
#[derive(Serialize, Deserialize)]
pub struct Model {
    s: Spec,
    source: Vec<Vec<Attempt>>,
    tasks: Vec<Vec<Attempt>>,
}
fn count(source: &[Attempt]) -> Vec<Term> {
    let mut table = BTreeMap::new();
    for episode in source {
        for t in &episode.trial.first {
            *table.entry(t.clone()).or_insert(0) += 1
        }
    }
    let mut keys = table.keys().cloned().collect::<Vec<_>>();
    keys.sort_by_key(|t| -table[t]);
    keys
}
fn coverage(trial: &Trial, b: &Batch) -> Term {
    let mut ranked: Vec<_> = (0..b.maps.len()).collect();
    ranked.sort_by_key(|&i| {
        b.q.iter()
            .filter(|&&q| b.maps[i][q] == 0 || b.maps[i][q] == q as u32)
            .count()
    });
    bases()[trial.groups[ranked[0]][0]].clone()
}
pub fn train(s: Spec) -> Model {
    let mut pending = vec![];
    for i in s.episodes..s.episodes + 2 {
        let mut d = population(&s, i, false, false);
        let base = attempt(&mut d, vec![], "base", s.budget);
        let cov = coverage(&base.trial, &d.b);
        pending.push((d, base, cov))
    }
    let mut source = vec![];
    for reverse in [false, true] {
        source.push(
            (0..s.episodes)
                .map(|i| {
                    attempt(
                        &mut population(&s, i, reverse, false),
                        vec![],
                        "source",
                        s.budget,
                    )
                })
                .collect::<Vec<_>>(),
        )
    }
    let bank = count(&source[0]);
    let other = count(&source[1]);
    let mut tasks = vec![];
    for (i, (mut data, base, cov)) in pending.into_iter().enumerate() {
        let mut group = vec![base];
        let terms = bases();
        for (name, probes) in [
            ("bank", bank.clone()),
            ("leading", bank.iter().take(1).cloned().collect()),
            ("swapped", other.clone()),
            ("coverage", vec![cov]),
            (
                "random",
                vec![terms[Rng(s.seed ^ 357082 ^ i as u64).pick(terms.len())].clone()],
            ),
            ("exhaust", terms),
        ] {
            group.push(attempt(&mut data, probes, name, s.budget))
        }
        tasks.push(group)
    }
    Model { s, source, tasks }
}
fn alter(t: &Term, reverse: bool) -> Term {
    use Term::*;
    let a = |x: &Term| Box::new(alter(x, reverse));
    match t {
        D if reverse => U,
        U if reverse => D,
        D | U => t.clone(),
        Seq(x, y) => Seq(a(x), a(y)),
        Meet(x, y) => Meet(a(x), a(y)),
        One(x) => One(a(x)),
        Check(x, y, b) => Check(a(x), Box::new(alter(y, true)), *b),
    }
}
pub fn test(m: Model) -> serde_json::Value {
    let s = &m.s;
    let mut sources = vec![];
    let mut tasks = vec![];
    for (id, bank) in m.source.iter().enumerate() {
        sources.push(
            bank.iter()
                .enumerate()
                .map(|(i, a)| {
                    let x = assess(&population(s, i, id == 1, false), &a.trial.first);
                    if !x.is_null() {
                        assert_eq!(x["hits"], s.labels)
                    }
                    assess(&population(s, i, id == 1, true), &a.trial.first)
                })
                .collect::<Vec<_>>(),
        )
    }
    for (i, group) in m.tasks.iter().enumerate() {
        let train = population(s, s.episodes + i, false, false);
        let test = population(s, s.episodes + i, false, true);
        let mut scores = vec![];
        for a in group {
            let p = &a.trial.first;
            let altered = p.iter().map(|t| alter(t, false)).collect::<Vec<_>>();
            let tr = assess(&train, p);
            if !tr.is_null() {
                assert_eq!(tr["hits"], s.labels)
            }
            scores.push(json!({"train":tr,"test":assess(&test,p),"counter":assess(&test,&altered),"touch":altered!=*p,
    "names":p.iter().map(Term::name).collect::<Vec<_>>() }))
        }
        tasks.push(scores)
    }
    json!({"source":sources,"tasks":tasks})
}
