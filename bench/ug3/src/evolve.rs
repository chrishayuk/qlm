use crate::{
    egraph::*,
    frontier::*,
    graph::*,
    latent::synthetic,
    stories::{traced, Spec},
    stream::Lex,
    Rng,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::time::Instant;
#[derive(Serialize, Deserialize)]
pub struct Config {
    course: Spec,
    limits: Limit,
    expose: Vec<usize>,
    arms: Vec<String>,
}
#[derive(Serialize, Deserialize)]
struct Series {
    arm: String,
    log: Vec<Log>,
    code: Code,
}
#[derive(Serialize, Deserialize)]
pub struct Model {
    s: Config,
    lex: Lex,
    models: Vec<Series>,
}
pub fn evidence(s: &Spec, lex: &mut Lex) -> Vec<Case> {
    if s.style == "synthetic" {
        return synthetic(s, "train").0;
    }
    let mut rows = vec![];
    let n = s.labels / 5;
    for (i, (style, lesson)) in [
        ("active", "train"),
        ("mixed", "train"),
        ("time", "train"),
        ("time", "age"),
        ("time", "phrase"),
    ]
    .into_iter()
    .enumerate()
    {
        let mut spec = s.clone();
        spec.labels = n;
        spec.tests = n;
        spec.style = style.into();
        spec.seed ^= 0xcecab7301 * (i as u64 + 1);
        let v = traced(&spec, lex, lesson).0;
        assert_eq!(v.len(), n);
        rows.extend(v)
    }
    rows
}
fn tests(s: &Spec, lex: &mut Lex, name: &str) -> Vec<Case> {
    if s.style == "synthetic" {
        return synthetic(s, name).0;
    }
    let mut spec = s.clone();
    let kind = if matches!(name, "forward" | "two_voices") {
        spec.style = if name == "forward" { "active" } else { "mixed" }.into();
        "fresh"
    } else {
        name
    };
    traced(&spec, lex, kind).0
}
pub fn train(s: Config) -> Model {
    let mut lex = Lex::default();
    let data = evidence(&s.course, &mut lex);
    assert_eq!(data.len(), s.course.labels);
    let mut models = vec![];
    for arm in &s.arms {
        let mut code = vec![];
        let mut log = vec![];
        let mut rows = data.clone();
        if arm == "scramble" {
            Rng(s.course.seed ^ 0xabababa7).perm(&mut rows)
        }
        if arm == "reverse" {
            rows.reverse()
        }
        if arm == "noise" {
            let mut y = rows.iter().map(|c| c.obs.answer).collect::<Map>();
            Rng(s.course.seed ^ 98761235).perm(&mut y);
            for (c, v) in rows.iter_mut().zip(y) {
                c.obs.answer = v
            }
        }
        let mut lim = s.limits.clone();
        if arm == "linear" {
            lim.conditions = 1
        }
        for &end in &s.expose {
            let n = if matches!(arm.as_str(), "joint" | "noise") {
                data.len()
            } else {
                end
            };
            log.push(revise(
                &rows[..n],
                &mut code,
                &lim,
                !matches!(arm.as_str(), "fixed" | "linear"),
            ));
        }
        models.push(Series {
            arm: arm.clone(),
            log,
            code,
        })
    }
    Model { s, lex, models }
}
fn eval(rows: &[Case], code: &Code) -> serde_json::Value {
    let mut b = Batch::new(rows.iter().map(|x| &x.obs));
    let t = Instant::now();
    let y = execute(&mut b, code, &[]);
    let picks =
        b.q.iter()
            .enumerate()
            .map(|(i, &x)| b.local(i, y.root[x]))
            .collect::<Map>();
    let refs = picks
        .iter()
        .zip(rows)
        .filter(|(j, r)| **j == r.target)
        .count();
    json!({"hits":rows.len()-b.loss(&y.root),"refs":refs,"picks":picks,"nodes":y.nodes,"edges":y.edges,"us":t.elapsed().as_micros()})
}
pub fn test(m: Model) -> serde_json::Value {
    let s = &m.s.course;
    let mut lex = m.lex;
    let mut scores = vec![];
    let names = if s.style == "synthetic" {
        vec!["fresh", "functions"]
    } else {
        vec![
            "forward",
            "two_voices",
            "fresh",
            "wide",
            "more",
            "padding",
            "combined",
            "separator",
            "negative",
            "cross",
            "verb_long",
            "cipher",
            "switch",
            "sham",
            "payload",
        ]
    };
    for name in names {
        let rows = tests(s, &mut lex, name);
        let mut panels = vec![];
        for series in &m.models {
            let mut revisions = vec![];
            let mut code = vec![];
            for entry in &series.log {
                if let Some(h) = &entry.proposed {
                    enact(&mut code, h)
                }
                revisions.push(eval(&rows, &code))
            }
            assert_eq!(
                serde_json::to_value(code).unwrap(),
                serde_json::to_value(&series.code).unwrap()
            );
            panels.push(revisions)
        }
        let text = if s.style == "synthetic" {
            String::new()
        } else {
            lex.render(&rows[0].obs.graph.values)
        };
        scores.push(json!({"name":name,"panels":panels,"target":rows.iter().map(|x|x.target).collect::<Map>(),"text":text}))
    }
    json!({"scores":scores})
}
