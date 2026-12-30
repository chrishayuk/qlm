use crate::{
    graph::*,
    hinge::{discover, Fit, Limits},
    readout::extended,
    rewrite::*,
    stories::{traced, Spec},
    stream::Lex,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeMap;
#[derive(Serialize, Deserialize)]
pub struct Config {
    course: Spec,
    bounds: Limits,
    pol: Policy,
    feedback: usize,
}
#[derive(Serialize, Deserialize)]
struct Step {
    program: Program,
    stats: Log,
    checked: usize,
}
#[derive(Serialize, Deserialize)]
pub struct Model {
    s: Config,
    source: Fit,
    lex: Lex,
    runs: BTreeMap<String, Vec<Step>>,
}
fn populate(s: &Config, lex: &mut Lex, sets: &[&str]) -> (Vec<Case>, Vec<[u32; 3]>) {
    let mut rows = vec![];
    let mut ys = vec![];
    for &name in sets {
        let (mut x, mut y) = traced(&s.course, lex, name);
        if matches!(name, "age" | "phrase") {
            x.truncate(s.feedback);
            y.truncate(s.feedback)
        }
        rows.extend(x);
        ys.extend(y)
    }
    (rows, ys)
}
fn verify(rows: &[Case], ys: &[[u32; 3]], p: &Program, score: usize) {
    let audit = extended(rows, ys, &p.body, &p.acquired);
    assert_eq!(audit["hits"], score);
    let mut b = Batch::new(rows.iter().map(|c| &c.obs));
    crate::orbit::extend(&mut b, &p.acquired);
    for i in 0..rows.len() {
        assert_eq!(
            audit["endpoint"][i],
            b.local(i, read(&b, &p.body, i) as u32)
        )
    }
}
pub fn train(s: Config) -> Model {
    let mut lex = Lex::default();
    let (old, y) = populate(&s, &mut lex, &["train"]);
    let b = Batch::new(old.iter().map(|x| &x.obs));
    let source = discover(&b, s.bounds);
    let mut runs = BTreeMap::new();
    if let Some(ref body) = source.first {
        let initial = Program {
            body: body.clone(),
            acquired: vec![],
        };
        verify(&old, &y, &initial, old.len());
        for name in ["progress", "reverse", "joint", "finite"] {
            let mut p = initial.clone();
            let mut history = vec![];
            for i in 0..2 {
                let sets = match (name, i) {
                    ("reverse", 0) => vec!["train", "phrase"],
                    ("progress" | "finite", 0) => vec!["train", "age"],
                    _ => vec!["train", "age", "phrase"],
                };
                let (rows, truth) = populate(&s, &mut lex, &sets);
                let r = update(&rows, &p, &s.pol, name != "finite");
                let (new, checked) = if name == "finite" {
                    (r.finite, r.finite_hits)
                } else {
                    (r.elastic, r.stats.after)
                };
                verify(&rows, &truth, &new, checked);
                p = new.clone();
                history.push(Step {
                    program: new,
                    checked,
                    stats: r.stats,
                })
            }
            runs.insert(name.into(), history);
        }
    }
    Model {
        s,
        source,
        lex,
        runs,
    }
}
pub fn test(m: Model) -> serde_json::Value {
    let mut lex = m.lex;
    let mut regimes = vec![];
    for name in [
        "fresh",
        "third",
        "more",
        "padding",
        "combined",
        "cross",
        "noise",
        "verb_long",
        "cipher",
        "separator",
    ] {
        let (rows, truth) = populate(&m.s, &mut lex, &[name]);
        let mut scores = BTreeMap::<String, _>::new();
        if let Some(ref p) = m.source.first {
            scores.insert("initial".into(), extended(&rows, &truth, p, &[]));
            for (arm, steps) in &m.runs {
                for (i, f) in steps.iter().enumerate() {
                    let p = &f.program;
                    scores.insert(
                        format!("{arm}{i}"),
                        extended(&rows, &truth, &p.body, &p.acquired),
                    );
                }
            }
        }
        regimes.push(json!({"name":name,"scores":scores,"truth":truth,"answers":rows.iter().map(|c|c.target).collect::<Map>(),"example":lex.render(&rows[0].obs.graph.values)}))
    }
    json!({"regimes":regimes})
}
