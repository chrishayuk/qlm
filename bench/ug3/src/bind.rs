//! Assessment-only incidence graph generator. The learner receives only
//! materialized candidate maps, the root address and the observed value.
use crate::{graph::*, join::*, relation::*, Rng};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::time::Instant;
#[derive(Clone, Serialize, Deserialize)]
pub struct Spec {
    pub seed: u64,
    pub depth: usize,
    pub labels: usize,
    pub tests: usize,
    pub ranks: usize,
    pub budget: Limit,
}
#[derive(Serialize, Deserialize)]
struct Trial {
    layout: String,
    menu: String,
    fit: Fit,
    arm: Vec<Lens>,
}
#[derive(Serialize, Deserialize)]
pub struct Model {
    spec: Spec,
    ops: Vec<Lens>,
    fits: Vec<Trial>,
    adapter_us: u128,
}
#[derive(Clone)]
pub struct Sample {
    pub raw: Raw,
    pub answers: [u32; 2],
    last: usize,
    other: usize,
    connections: Vec<[usize; 2]>,
    witness: usize,
}
impl Sample {
    fn observe(&self, ops: &[Lens], i: usize) -> Case {
        let target = self.answers[i];
        let answer = self.raw.values[target as usize - 1];
        Case {
            obs: Observation {
                graph: materialize(&self.raw, ops),
                answer,
            },
            target,
        }
    }
    pub fn change(&self, which: &str) -> Self {
        let mut g = self.clone();
        match which {
            "redirect" | "sham" => {
                let id = if which == "redirect" {
                    g.answers.swap(0, 1);
                    g.last
                } else {
                    g.other
                };
                let [x, y] = self.connections[id];
                let a = g.raw.arcs[x].1;
                g.raw.arcs[x].1 = g.raw.arcs[y].0;
                g.raw.arcs[y].0 = a
            }
            "erase" => g.raw.arcs.truncate(g.witness),
            "equal" => {
                let [a, b] = g.answers;
                g.raw.values[b as usize - 1] = g.raw.values[a as usize - 1]
            }
            _ => panic!("change"),
        }
        g
    }
    pub fn shuffle(&mut self, r: &mut Rng, ids: bool, edges: bool) {
        if ids {
            let n = self.raw.values.len();
            let mut p: Vec<_> = (0..n).collect();
            r.perm(&mut p);
            let v = self.raw.values.clone();
            for (i, &j) in p.iter().enumerate() {
                self.raw.values[j] = v[i]
            }
            self.raw.root = p[self.raw.root];
            for (i, j) in &mut self.raw.arcs {
                *i = p[*i];
                *j = p[*j]
            }
            for x in &mut self.answers {
                *x = p[*x as usize - 1] as u32 + 1
            }
        }
        if edges {
            r.perm(&mut self.raw.arcs)
        }
    }
}
pub fn sample(r: &mut Rng, rule: &[usize], layout: &str, unique: bool) -> Sample {
    let cyclic = layout == "cycle";
    let ood = cyclic || layout == "wide";
    let width = if ood { 6 } else { 4 };
    let branches = if ood { 4 + r.pick(2) } else { 3 };
    let offset = usize::from(layout == "interior");
    let levels = if cyclic { 5 } else { rule.len() + offset };
    let rows = width * levels;
    let hubs = rows + if cyclic { 0 } else { width };
    let n = hubs + rows * 2 + if ood { 5 } else { 0 };
    assert!(n <= 127);
    let mut values = (0..n)
        .map(|i| {
            if unique {
                (i + 1) as u32
            } else {
                (r.pick(4) + 1) as u32
            }
        })
        .collect::<Map>();
    r.perm(&mut values);
    let mut arcs = vec![];
    let mut choices = vec![];
    for i in 0..rows {
        let next = ((i / width + 1) * width) % hubs;
        let mut endpoints = (next..next + width).collect::<Vec<_>>();
        r.perm(&mut endpoints);
        choices.push([endpoints[0], endpoints[1]]);
        if layout == "mix" && r.pick(2) == 1 {
            endpoints[..branches].reverse()
        }
        for &j in &endpoints[..branches] {
            arcs.push((i, j))
        }
    }
    if ood {
        for i in n - 5..n {
            arcs.push((i, n - 5 + r.pick(5)))
        }
    }
    for i in 0..rows {
        arcs.push((i, hubs + 2 * i));
        arcs.push((hubs + 2 * i + 1, i));
    }
    let witness = arcs.len();
    let mut connections = vec![];
    for (i, &[a, b]) in choices.iter().enumerate() {
        connections.push([arcs.len(), arcs.len() + 1]);
        arcs.push((hubs + 2 * i, a));
        arcs.push((b, hubs + 2 * i + 1))
    }
    if matches!(layout, "fanout" | "both" | "triangles") {
        let sink = values.len();
        values.push(sink as u32 + 1);
        for j in hubs..sink {
            arcs.push((j, sink));
            if layout == "both" {
                arcs.push((sink, j))
            }
            if layout == "triangles" {
                arcs.push((j, sink + 1))
            }
        }
    }
    if layout == "triangles" {
        values.push(values.len() as u32 + 1);
        arcs.push((values.len() - 2, values.len() - 1))
    }
    let root = offset * width + r.pick(width);
    let mut last = root;
    for &step in &rule[..rule.len() - 1] {
        last = choices[last][step]
    }
    let b = rule[rule.len() - 1];
    let answers = [choices[last][b] as u32 + 1, choices[last][1 - b] as u32 + 1];
    // Same layer, different hub. For a cycle the new probe must never have
    // occurred earlier on the path.
    let mut used = vec![];
    let mut at = root;
    for &step in rule {
        used.push(at);
        at = choices[at][step]
    }
    let other = (0..width)
        .map(|j| last / width * width + j)
        .find(|j| !used.contains(j))
        .unwrap();
    Sample {
        raw: Raw { values, arcs, root },
        answers,
        last,
        other,
        connections,
        witness,
    }
}
fn rule(s: &Spec) -> Vec<usize> {
    let mut r = Rng(s.seed);
    (0..s.depth).map(|_| r.pick(2)).collect()
}
fn labels(s: &Spec, layout: &str, ops: &[Lens]) -> Vec<Case> {
    let mut r = Rng(s.seed ^ 454249);
    let w = rule(s);
    (0..s.labels)
        .map(|_| {
            let mut g = sample(&mut r, &w, layout, false);
            g.shuffle(&mut r, true, matches!(layout, "varied" | "interior"));
            g.observe(ops, 0)
        })
        .collect()
}
pub fn train(spec: Spec) -> Model {
    let ops = menu(spec.ranks);
    let mut fits = vec![];
    let mut adapter_us = 0;
    for layout in ["fixed", "mix", "varied", "interior"] {
        let clock = Instant::now();
        let cases = labels(&spec, layout, &ops);
        let b = Batch::new(cases.iter().map(|x| &x.obs));
        adapter_us += clock.elapsed().as_micros();
        for name in ["union", "topology", "position", "no_gate"] {
            let terms: Vec<_> = ops
                .iter()
                .enumerate()
                .filter(|(_, o)| match name {
                    "no_gate" => matches!(o, Lens::Unique(0..=5) | Lens::Meet(_, 0..=5)),
                    "position" => matches!(o, Lens::Rank(..)),
                    "topology" => !matches!(o, Lens::Rank(..)),
                    _ => true,
                })
                .map(|(i, _)| E::At(i))
                .collect();
            let fit = learn(&b, &terms, spec.budget);
            let arm = fit
                .first
                .iter()
                .map(|&j| match terms[j] {
                    E::At(k) => ops[k].clone(),
                    _ => unreachable!(),
                })
                .collect();
            fits.push(Trial {
                layout: layout.into(),
                menu: name.into(),
                fit,
                arm,
            })
        }
    }
    Model {
        spec,
        ops,
        fits,
        adapter_us,
    }
}
fn trial(s: &Spec, name: &str, ops: &[Lens]) -> Vec<Case> {
    let w = rule(s);
    let mut r = Rng(s.seed ^ 86671211);
    let mut q = Rng(s.seed ^ 34488052);
    (0..s.tests)
        .map(|_| {
            let mut g = sample(&mut r, &w, name, true);
            g = match name {
                "redirect" | "sham" => g.change(name),
                "equal" => g.change("equal"),
                "equal_redirect" => g.change("equal").change("redirect"),
                "twin_a" | "twin_b" => g.change("erase"),
                _ => g,
            };
            g.shuffle(&mut q, name != "sorted", name != "sorted" && name != "ids");
            g.observe(ops, usize::from(name == "twin_b"))
        })
        .collect()
}
pub fn test(m: Model) -> serde_json::Value {
    let s = &m.spec;
    let mut results = vec![];
    let mut examples = vec![];
    for name in [
        "sorted",
        "ids",
        "shuffle",
        "wide",
        "cycle",
        "fanout",
        "redirect",
        "sham",
        "equal",
        "equal_redirect",
        "twin_a",
        "twin_b",
    ] {
        let t = Instant::now();
        let cases = trial(s, name, &m.ops);
        let adapter_us = t.elapsed().as_micros();
        let grades = m
            .fits
            .iter()
            .map(|a| a.fit.solution.as_ref().map(|e| evaluate(&cases, e)))
            .collect::<Vec<_>>();
        results.push(json!({"which":name,"adapter_us":adapter_us,"grades":grades,"target":cases.iter().map(|c|c.target).collect::<Map>()}));
        if name == "shuffle" || name == "redirect" {
            let mut g = sample(&mut Rng(s.seed ^ 86671211), &rule(s), name, true);
            if name == "redirect" {
                g = g.change(name)
            }
            g.shuffle(&mut Rng(s.seed ^ 34488052), true, true);
            assert_eq!(g.answers[0], cases[0].target);
            examples.push(g.raw);
        }
    }
    let train = m
        .fits
        .iter()
        .map(|a| {
            a.fit.solution.as_ref().map(|e| {
                let g = evaluate(&labels(s, &a.layout, &m.ops), e);
                assert_eq!(g.hits, s.labels);
                g
            })
        })
        .collect::<Vec<_>>();
    json!({"truth":rule(s),"raw":examples,"results":results,"train":train})
}
