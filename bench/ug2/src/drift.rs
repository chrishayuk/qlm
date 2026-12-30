use crate::{data::*, graph::*, program::*, search::*};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{collections::BTreeMap, time::Instant};

#[derive(Serialize, Deserialize, Clone)]
pub struct Protocol {
    seed: u64,
    prior: usize,
    cal: usize,
    n: usize,
    tests: usize,
    path: usize,
    noise: usize,
    window: usize,
    regimes: Vec<String>,
}
#[derive(Serialize, Deserialize)]
struct Timeline {
    decisions: BTreeMap<String, Vec<Option<usize>>>,
    rates: Vec<Vec<f64>>,
    live: Vec<usize>,
    partitions: Vec<usize>,
    us: u128,
}
#[derive(Serialize, Deserialize)]
pub struct Archive {
    s: Protocol,
    paths: Vec<String>,
    old_cost: Cost,
    clauses: usize,
    compile_us: u128,
    runs: BTreeMap<String, Timeline>,
}
fn boundaries(seed: u64) -> (usize, usize) {
    let mut rng = Rng(seed ^ (1200 << 40));
    (24 + rng.pick(13), 56 + rng.pick(19))
}
struct Sample {
    input: Trial,
    pair: [usize; 2],
    flip: usize,
}
fn worlds(s: &Protocol, n: usize, kind: &str, salt: u64) -> Vec<Sample> {
    let mut r = Rng(s.seed ^ (salt << 40));
    let lay = Layout::generate(&Seed {
        seed: s.seed,
        family: String::new(),
        size: 0,
        noise: 0,
    });
    let mut symbols = Rng(s.seed ^ (salt << 40) ^ 0x5300ea);
    let mut used = std::collections::BTreeSet::new();
    let mut fresh = || loop {
        let k = 1 + symbols.pick(1_000_000_000) as u32;
        if used.insert(k) {
            break k;
        }
    };
    (0..n)
        .map(|_| {
            let q = [fresh(), fresh(), fresh()];
            let mut history = (0..1 + r.pick(3)).map(|_| r.pick(8)).collect::<Vec<_>>();
            let mut updates = match kind {
                "prior" => vec![7],
                "mixed" if r.pick(4) == 0 => vec![3, 4],
                _ => vec![1, 2, 4],
            };
            r.perm(&mut updates);
            history.extend(updates);
            let mut text = vec![];
            let mut pair = [0, 0];
            for mask in history {
                text.extend((0..1 + r.pick(3)).map(|_| fresh()));
                let mut v = [0; 4];
                for (j, &k) in q.iter().enumerate() {
                    if mask & (1 << j) != 0 {
                        v[lay.fields[j]] = k;
                        if j < 2 {
                            pair[j] = text.len() + lay.fields[3]
                        }
                    } else {
                        v[lay.fields[j]] = fresh()
                    }
                }
                v[lay.fields[3]] = fresh();
                text.extend(v);
            }
            text.extend((0..1 + r.pick(3)).map(|_| fresh()));
            text.extend(lay.tail.map(|i| q[i]));
            let input = Trial {
                goal: text[pair[0]],
                text,
                referent: pair[0],
                trail: vec![],
                revoke: 0,
                sham: 0,
                other: 0,
            };
            Sample {
                input,
                pair,
                flip: r.pick(100),
            }
        })
        .collect()
}
fn effects(xs: &[Trial], paths: &[String]) -> (Vec<Vec<usize>>, u64) {
    let mut p = Plan::default();
    let ids = paths.iter().map(|w| p.path(w)).collect::<Vec<_>>();
    let (data, anchors, _) = Trial::assemble(xs);
    let values = p.run(data, 1, |_, s| {
        anchors
            .iter()
            .zip(xs)
            .map(|(&q, x)| {
                ids.iter()
                    .map(|&id| {
                        let i = s.value(0, id).unwrap().map()[q] as usize;
                        if i == 0 {
                            0
                        } else {
                            assert!(i <= q && q - i < x.text.len());
                            x.text.len() - (q - i)
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    });
    (values, p.n)
}
fn refine(groups: &mut [usize], next: &[usize]) -> usize {
    let mut index = BTreeMap::new();
    for (g, &p) in groups.iter_mut().zip(next) {
        let id = index.len();
        *g = *index.entry((*g, p)).or_insert(id)
    }
    index.len()
}
struct Mixture {
    mass: Vec<Vec<f64>>,
    prior: Vec<f64>,
    rates: Vec<(f64, f64)>,
}
impl Mixture {
    fn new(prior: Vec<f64>, rates: Vec<(f64, f64)>) -> Self {
        let mass = vec![prior.iter().map(|&a| a / rates.len() as f64).collect(); rates.len()];
        Self { mass, prior, rates }
    }
    fn observe(&mut self, ok: &[bool], groups: &[usize]) -> (usize, Vec<f64>) {
        let mut post = vec![0.; ok.len()];
        let mut ev = vec![];
        for (row, &(reset, trust)) in self.mass.iter_mut().zip(&self.rates) {
            let total = row.iter().sum::<f64>();
            for (j, x) in row.iter_mut().enumerate() {
                *x = ((1. - reset) * *x + reset * total * self.prior[j])
                    * if ok[j] { trust } else { 1. - trust };
                post[groups[j]] += *x
            }
            ev.push(row.iter().sum::<f64>())
        }
        let total = ev.iter().sum::<f64>();
        assert!(total > 0.);
        for x in self.mass.iter_mut().flatten() {
            *x /= total
        }
        for a in &mut ev {
            *a /= total
        }
        let mut chosen = 0;
        for j in 1..groups.len() {
            if post[groups[j]] > post[groups[chosen]] {
                chosen = j
            }
        }
        (chosen, ev)
    }
}
fn choose(
    outputs: &[Vec<usize>],
    correct: &[Vec<bool>],
    initial: &[usize],
    window: usize,
) -> Timeline {
    let now = Instant::now();
    let n = initial.len();
    let mut group = initial.to_vec();
    let mut sizes = vec![0; n];
    for &i in &group {
        sizes[i] += 1
    }
    let classes = sizes.iter().filter(|&&k| k > 0).count();
    let prior = group
        .iter()
        .map(|&g| 1. / (classes * sizes[g]) as f64)
        .collect::<Vec<_>>();
    let options = [0., 0.015625, 0.0625, 0.25]
        .iter()
        .flat_map(|&p| [0.55, 0.75, 0.95, 0.995].map(|q| (p, q)))
        .collect::<Vec<_>>();
    let mut fixed = Mixture::new(prior.clone(), vec![(0.0625, 0.9)]);
    let mut mixture = Mixture::new(prior, options.clone());
    let mut raw = Mixture::new(vec![1. / n as f64; n], options);
    let mut joint = vec![0; n];
    let mut recent = vec![0; n];
    let mut restart = vec![0; n];
    let mut saved = BTreeMap::<String, Vec<Option<usize>>>::new();
    let mut live = vec![];
    let mut partitions = vec![];
    let mut rates = vec![];
    for (t, (row, ok)) in outputs.iter().zip(correct).enumerate() {
        partitions.push(refine(&mut group, row));
        for (j, &pass) in ok.iter().enumerate() {
            let loss = usize::from(!pass);
            joint[j] += loss;
            restart[j] += loss;
            recent[j] += loss;
            if t >= window {
                recent[j] -= usize::from(!correct[t - window][j])
            }
        }
        if !restart.contains(&0) {
            for (j, &v) in ok.iter().enumerate() {
                restart[j] = usize::from(!v)
            }
        }
        let mut keep = |arm: &str, j| saved.entry(arm.into()).or_default().push(j);
        keep("frozen", Some(0));
        keep("strict", joint.iter().position(|&v| v == 0));
        keep("restart", restart.iter().position(|&v| v == 0));
        keep("all", Some((0..n).min_by_key(|&i| joint[i]).unwrap()));
        keep("window", Some((0..n).min_by_key(|&i| recent[i]).unwrap()));
        keep("switch", Some(fixed.observe(ok, &group).0));
        let (chosen, p) = mixture.observe(ok, &group);
        rates.push(p);
        keep("adaptive", Some(chosen));
        keep("unpooled_prior", Some(raw.observe(ok, &group).0));
        live.push(joint.iter().filter(|&&v| v == 0).count());
    }
    Timeline {
        decisions: saved,
        rates,
        live,
        partitions,
        us: now.elapsed().as_micros(),
    }
}
pub fn train(s: Protocol) -> Archive {
    let prior = worlds(&s, s.prior, "prior", 1201)
        .into_iter()
        .map(|x| x.input)
        .collect::<Vec<_>>();
    let basis = Basis::new(&prior, s.path.div_ceil(2), 1, "LRPN");
    let (paths, old_cost) = straight(&basis, s.path, "LRPN");
    assert!(!paths.is_empty());
    let start = Instant::now();
    let mut groups = vec![0; paths.len()];
    let cal = worlds(&s, s.cal, "separate", 1202)
        .into_iter()
        .map(|x| x.input)
        .collect::<Vec<_>>();
    for row in effects(&cal, &paths).0 {
        refine(&mut groups, &row);
    }
    let stream = worlds(&s, s.n, "mixed", 1203);
    let inputs = stream.iter().map(|x| x.input.clone()).collect::<Vec<_>>();
    let (output, nodes) = effects(&inputs, &paths);
    let compile_us = start.elapsed().as_micros() + basis.us;
    let (begin, end) = boundaries(s.seed);
    let mut runs = BTreeMap::new();
    for name in &s.regimes {
        let mut correct = vec![];
        for (t, (x, z)) in stream.iter().zip(&output).enumerate() {
            let change =
                matches!(name.as_str(), "switch" | "mixed" | "burst") && (begin..end).contains(&t);
            let flip = matches!(name.as_str(), "noise" | "mixed") && x.flip < s.noise;
            let label = x.input.text[x.pair[usize::from(change ^ flip)]];
            correct.push(
                z.iter()
                    .map(|&j| j > 0 && x.input.text[j - 1] == label)
                    .collect::<Vec<_>>(),
            )
        }
        runs.insert(name.clone(), choose(&output, &correct, &groups, s.window));
    }
    assert_eq!(runs["switch"].decisions, runs["burst"].decisions);
    Archive {
        s,
        paths,
        old_cost,
        clauses: nodes as usize,
        compile_us,
        runs,
    }
}
pub fn test(a: Archive) -> serde_json::Value {
    let s = &a.s;
    let (begin, end) = boundaries(s.seed);
    let raw = worlds(s, s.n * s.tests, "test", 1204);
    let inputs = raw.iter().map(|x| x.input.clone()).collect::<Vec<_>>();
    let (table, nodes) = effects(&inputs, &a.paths);
    let mut reports = BTreeMap::new();
    for (regime, model) in &a.runs {
        let mut panel = BTreeMap::new();
        for (arm, choices) in &model.decisions {
            let mut response = vec![];
            let mut start_law = vec![];
            let mut old = vec![];
            let mut missing = 0;
            for (t, &choice) in choices.iter().enumerate() {
                let alt =
                    matches!(regime.as_str(), "switch" | "mixed") && (begin..end).contains(&t);
                let (mut hits, mut base, mut frozen) = (0, 0, 0);
                for j in t * s.tests..(t + 1) * s.tests {
                    let x = &raw[j];
                    assert_ne!(x.pair[0], x.pair[1]);
                    let y = choice.map_or(0, |id| table[j][id]);
                    missing += usize::from(y == 0);
                    hits += usize::from(y == x.pair[usize::from(alt)] + 1);
                    base += usize::from(y == x.pair[0] + 1);
                    frozen += usize::from(
                        choices[begin - 1].is_some_and(|k| table[j][k] == x.pair[0] + 1),
                    )
                }
                response.push(hits);
                start_law.push(base);
                old.push(frozen)
            }
            panel.insert(
                arm,
                json!({"hits":response,"base":start_law,"snapshot":old,"null":missing}),
            );
        }
        reports.insert(regime, panel);
    }
    json!({"seed":s.seed,"span":[begin,end],"tests":s.tests,"nodes":nodes,"reports":reports})
}
