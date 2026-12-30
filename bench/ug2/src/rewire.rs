use crate::{invent, ports::*, ports_data::*, program::*};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeMap;
#[derive(Clone, Serialize, Deserialize)]
pub struct Study {
    seed: u64,
    law: String,
    prior: usize,
    prefixes: Vec<usize>,
    horizon: usize,
    chunk: usize,
    depth: usize,
    budget: usize,
    test: usize,
    regimes: Vec<String>,
    source: String,
}
#[derive(Serialize, Deserialize)]
pub struct Model {
    spec: Study,
    ops: Vec<Code>,
    initial: Search,
    arms: Vec<BTreeMap<String, Search>>,
    verified: usize,
    compile_us: u128,
    nodes: u64,
    cells: usize,
}
pub fn train(s: Study) -> Model {
    let source = std::fs::read_to_string(&s.source).unwrap();
    let prior: invent::ResultSet = serde_json::from_str(source.lines().next().unwrap()).unwrap();
    let ops = prior.library["library"]
        .iter()
        .map(|&i| prior.ops[i].clone())
        .collect::<Vec<_>>();
    let mut xs = make(s.seed, &s.law, s.prior, "prior", 1100);
    xs.extend(make(
        s.seed,
        &s.law,
        *s.prefixes.last().unwrap(),
        "train",
        1101,
    ));
    let examples = xs.into_iter().map(|x| x.trial).collect::<Vec<_>>();
    let b = Tables::compile(&examples, &ops, s.horizon, s.chunk);
    fit(s, ops, &examples, b)
}
fn fit(s: Study, ops: Vec<Code>, examples: &[crate::data::Trial], b: Tables) -> Model {
    let initial = search(&b, &ops, "tied", s.prior, s.depth, s.budget);
    let mut arms = vec![];
    let mut checked = BTreeMap::new();
    for &count in &s.prefixes {
        let n = s.prior + count;
        let mut modes = BTreeMap::new();
        modes.insert("frozen".to_string(), initial.clone());
        for name in ["tied", "shifts", "single", "free"] {
            let fit = search(&b, &ops, name, n, s.depth, s.budget);
            modes.insert(name.to_string(), fit);
        }
        let incremental = if modes["tied"].term.is_some() {
            "tied"
        } else {
            "free"
        };
        modes.insert("revise".into(), modes[incremental].clone());
        for (arm, model) in &modes {
            if let Some(t) = &model.term {
                let result = checked
                    .entry(t.clone())
                    .or_insert_with(|| run(examples, &ops, Some(t), s.horizon, false));
                let end = if arm == "frozen" { s.prior } else { n };
                for (q, &j) in examples[..end].iter().zip(&result.predictions) {
                    assert!(j > 0 && q.text[j - 1] == q.goal)
                }
            }
        }
        arms.push(modes)
    }
    Model {
        spec: s,
        ops,
        initial,
        arms,
        verified: checked.len(),
        compile_us: b.us,
        nodes: b.nodes,
        cells: b.cells,
    }
}
pub fn test(m: Model) -> serde_json::Value {
    let s = &m.spec;
    let mut results = vec![];
    for kind in &s.regimes {
        let v = make(
            s.seed,
            &s.law,
            s.test,
            kind,
            if kind == "long" { 1103 } else { 1102 },
        );
        let mut xs = v.iter().map(|x| x.trial.clone()).collect::<Vec<_>>();
        let edit = kind == "remove";
        if edit {
            for (x, y) in xs.iter_mut().zip(&v) {
                x.text[y.pivot] = u32::MAX;
            }
        }
        let mut cache = BTreeMap::new();
        let mut scores = vec![];
        let mut entries = vec![];
        for (&count, stage) in s.prefixes.iter().zip(&m.arms) {
            for (name, model) in stage {
                let k = cache.entry(model.term.clone()).or_insert_with(|| {
                    let z = run(&xs, &m.ops, model.term.as_ref(), s.horizon, kind == "long");
                    let valid = v.iter().filter(|x| x.replacement.is_some()).count();
                    let post = z
                        .predictions
                        .iter()
                        .zip(&v)
                        .filter(|(j, x)| **j == x.replacement.map_or(0, |i| i + 1))
                        .count();
                    let good = z
                        .predictions
                        .iter()
                        .zip(&v)
                        .filter(|(j, x)| x.replacement.is_some_and(|i| **j == i + 1))
                        .count();
                    let i = scores.len();
                    scores
                        .push(json!({"grade":z,"eligible":valid,"post":post,"post_nonnull":good}));
                    i
                });
                entries.push((count, name, *k))
            }
        }
        results.push(json!({"test":kind,"scores":scores,"entries":entries}))
    }
    json!({"seed":s.seed,"law":s.law,"results":results})
}

// Score-only parity against a frozen search trace.
pub fn paired(m: Model) -> serde_json::Value {
    let s = &m.spec;
    let mut xs = make(s.seed, &s.law, s.prior, "prior", 1100);
    xs.extend(make(
        s.seed,
        &s.law,
        *s.prefixes.last().unwrap(),
        "train",
        1101,
    ));
    let samples = xs.into_iter().map(|x| x.trial).collect::<Vec<_>>();
    let fast_first = crate::data::Rng(s.seed ^ (278 << 40)).pick(2) == 1;
    let build = |fast| Tables::build(&samples, &m.ops, s.horizon, s.chunk, fast);
    let a = build(fast_first);
    let b = build(!fast_first);
    let (base, fast) = if fast_first { (b, a) } else { (a, b) };
    let cells = base.parity(&fast);
    let mut row = json!({"seed":s.seed,"law":s.law,"fast_first":fast_first,"cells":cells,"pairs":base.cells,
        "base_nodes":base.nodes,"short_nodes":fast.nodes,"base_us":base.us,"power_us":fast.us});
    let fitted = fit(s.clone(), m.ops.clone(), &samples, fast);
    assert_eq!(fitted.cells, m.cells);
    assert_eq!(fitted.verified, m.verified);
    let mut checks = 0;
    for (left, right) in m.arms.iter().zip(&fitted.arms) {
        for (name, w) in left {
            let mut v = right[name].clone();
            v.us = w.us;
            assert_eq!(
                serde_json::to_value(w).unwrap(),
                serde_json::to_value(&v).unwrap()
            );
            checks += 1
        }
    }
    row["decisions"] = json!(checks);
    row
}
