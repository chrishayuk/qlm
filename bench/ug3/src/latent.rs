//! Identical solver for unlabelled partial transformations and raw language.
use crate::{
    cover,
    fault::scene,
    graph::*,
    hinge::*,
    readout::*,
    stories::{self, Spec},
    stream::Lex,
    Rng,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
#[derive(Serialize, Deserialize)]
pub struct Config {
    course: Spec,
    bounds: Limits,
}
#[derive(Serialize, Deserialize)]
pub struct Model {
    s: Config,
    lex: Lex,
    fit: Fit,
    flat: cover::List,
    shuffled: Fit,
}
pub fn synthetic(s: &Spec, name: &str) -> (Vec<Case>, Vec<[u32; 3]>) {
    let mut rng = Rng(s.seed ^ 0x2ab399);
    let mut words = vec![];
    for _ in 0..4 {
        let mut w = vec![];
        for _ in 0..100 {
            w = (0..1 + rng.pick(4))
                .map(|_| rng.pick(2))
                .collect::<Vec<_>>();
            if !words.contains(&w) {
                break;
            }
        }
        assert!(!words.contains(&w));
        words.push(w)
    }
    let gate = [2 + rng.pick(2), 2 + rng.pick(2)];
    if name == "drift" {
        let mut rr = Rng(s.seed ^ 0x233adf5);
        let w = &mut words[rr.pick(4)];
        w.insert(rr.pick(w.len() + 1), rr.pick(2));
    }
    let train = name == "train";
    let mut r = Rng(s.seed ^ if train { 0x6891ac } else { 0x754f });
    let mut rows = vec![];
    let mut trace = vec![];
    for _ in 0..if train { s.labels } else { s.tests } {
        let n = if train { 23 } else { 43 + r.pick(20) };
        let mut g = scene(&mut r, 4, n, 0, 0);
        r.perm(&mut g.values);
        for col in &mut g.arcs[2..] {
            for x in col {
                if r.pick(2) == 1 {
                    *x = 0
                }
            }
        }
        if name == "functions" {
            for col in &mut g.arcs[..2] {
                for x in col {
                    *x = r.pick(n) as u32 + 1
                }
            }
        }
        let walk =
            |idx: usize, x: usize| words[idx].iter().fold(x, |j, &a| g.arcs[a][j] as usize - 1);
        let select = |x: usize| walk(2 + usize::from(g.arcs[gate[1]][x] == 0), x);
        let choice = usize::from(g.arcs[gate[0]][g.root] == 0);
        let mid = walk(choice, g.root);
        let alt = walk(1 - choice, g.root);
        let out = select(mid);
        trace.push([mid as u32 + 1, alt as u32 + 1, select(alt) as u32 + 1]);
        rows.push(Case {
            obs: Observation {
                answer: g.values[out],
                graph: g,
            },
            target: out as u32 + 1,
        })
    }
    (rows, trace)
}
fn population(s: &Spec, lex: &mut Lex, name: &str) -> (Vec<Case>, Vec<[u32; 3]>) {
    if s.style == "synthetic" {
        synthetic(s, name)
    } else {
        stories::traced(s, lex, name)
    }
}
pub fn train(s: Config) -> Model {
    let mut lex = Lex::default();
    let (rows, _) = population(&s.course, &mut lex, "train");
    let mut b = Batch::new(rows.iter().map(|x| &x.obs));
    let fit = discover(&b, s.bounds);
    let flat = cover::induce(&b, &[0, 1, 2, 3], s.course.cap);
    verify(&rows, &flat);
    Rng(s.course.seed ^ 0xfaaf5).perm(&mut b.y);
    let shuffled = discover(&b, s.bounds);
    Model {
        s,
        lex,
        fit,
        flat,
        shuffled,
    }
}
pub fn test(m: Model) -> serde_json::Value {
    let s = &m.s.course;
    let mut lex = Lex::default();
    let mut results = vec![];
    let names = if s.style == "synthetic" {
        vec!["train", "fresh", "functions"]
    } else {
        vec![
            "train",
            "fresh",
            "switch",
            "separator",
            "active",
            "passive",
            "third",
            "negative",
            "wide",
            "cipher",
            "adverb",
            "verb",
            "collision",
        ]
    };
    for name in names {
        let (rows, trace) = population(s, &mut lex, name);
        if name == "train" {
            assert_eq!(lex.words, m.lex.words)
        }
        let flat = apply(&rows, &m.flat.rules);
        let first = m.fit.first.as_ref().map(|p| intervene(&rows, &trace, p));
        let last = m.fit.last.as_ref().map(|p| intervene(&rows, &trace, p));
        if name == "train" {
            for g in [&first, &last].into_iter().flatten() {
                assert_eq!(g["hits"], s.labels)
            }
        }
        let raw = &rows[0].obs.graph;
        let example = if s.style == "synthetic" {
            json!(raw)
        } else {
            json!(lex.render(&raw.values))
        };
        results.push(json!({"name":name,"trace":trace,"target":rows.iter().map(|r|r.target).collect::<Map>(),"first":first,"last":last,"flat":flat,"example":example}))
    }
    json!({"results":results})
}
