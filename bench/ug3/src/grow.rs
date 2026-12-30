use crate::{course::*, graph::*, join::*, Rng};
use serde::{Deserialize, Serialize};
use serde_json::json;
#[derive(Serialize, Deserialize)]
struct Exam {
    stage: usize,
    kind: String,
    item: usize,
    examples: usize,
    pool: String,
    fit: Fit,
}
#[derive(Serialize, Deserialize)]
pub struct Model {
    s: Spec,
    real: Bank,
    shadow: Bank,
    exams: Vec<Exam>,
}
fn objective(s: &Spec, stages: &[Vec<Word>], stage: usize, item: usize, kind: &str) -> (Word, u64) {
    let mut w = stages[stage][item].clone();
    let mut r = Rng(s.seed ^ 0x742aa955 ^ item as u64);
    let key = item + stage * s.width;
    let code = match kind {
        "course" => 0,
        "mutate" => {
            let i = r.pick(w.len());
            w[i] = (w[i] + 1 + r.pick(s.k - 1)) % s.k;
            1
        }
        "novel" => {
            w = (0..8).map(|_| r.pick(s.k)).collect();
            2
        }
        "flank" => {
            w.insert(0, r.pick(s.k));
            w.push(r.pick(s.k));
            3
        }
        _ => unreachable!(),
    };
    (w, (key + 100 * code) as u64)
}
fn pool(s: &Spec, b: &Bank, z: &Bank, stage: usize, arm: &str, key: u64) -> Vec<E> {
    let all: Vec<_> = (0..stage).collect();
    match arm {
        "history" => b.pool(s, &all, key),
        "scratch" => b.pool(s, &[], key),
        "shadow" => z.pool(s, &all, key),
        "oldest" => b.pool(s, &[0], key),
        "recent" => b.pool(s, &[stage - 1], key),
        "stale" => b.pool(s, &all[..stage - 1], key),
        "permuted" => b.pool(s, &all, key + 575700),
        _ => unreachable!(),
    }
}
pub fn train(s: Spec) -> Model {
    let layers = sequence(&s);
    let mut real = Bank::new();
    let mut shadow = Bank::new();
    let mut exams = vec![];
    for (stage, words) in layers.iter().enumerate() {
        if stage > 0 {
            for kind in ["course", "mutate", "novel", "flank"] {
                if stage != 3 && kind != "course" {
                    continue;
                }
                for item in 0..s.width {
                    let (word, key) = objective(&s, &layers, stage, item, kind);
                    let cases = make(&s, &word, key, false);
                    for arm in [
                        "history", "scratch", "shadow", "oldest", "recent", "stale", "permuted",
                    ] {
                        if stage == 1 && matches!(arm, "oldest" | "recent" | "stale") {
                            continue;
                        }
                        if kind != "course"
                            && !matches!(arm, "history" | "scratch" | "shadow" | "recent")
                        {
                            continue;
                        }
                        let ops = pool(&s, &real, &shadow, stage, arm, key);
                        for &examples in &s.labels {
                            if (kind != "course" || matches!(arm, "stale" | "oldest" | "recent"))
                                && examples != cases.len()
                            {
                                continue;
                            }
                            let f = fit(&cases[..examples], &ops, s.budget);
                            exams.push(Exam {
                                stage,
                                item,
                                examples,
                                kind: kind.into(),
                                pool: arm.into(),
                                fit: f,
                            })
                        }
                    }
                }
            }
        }
        real.add(&s, words, false);
        shadow.add(&s, words, true);
    }
    Model {
        s,
        real,
        shadow,
        exams,
    }
}
fn assess(s: &Spec, w: &Word, key: u64, f: &Fit, examples: usize, ops: &[E]) -> serde_json::Value {
    let mut tr = None;
    let mut te = None;
    let mut calls = 0;
    let mut code = vec![];
    if let Some(e) = &f.solution {
        assert_eq!(chain(ops, &f.first), *e);
        code = flat(e);
        calls = f.first.iter().filter(|&&j| ops[j].cost() > 1).count();
        let g = evaluate(&make(s, w, key, false)[..examples], e);
        assert_eq!(g.hits, examples);
        tr = Some(g);
        te = Some(evaluate(&make(s, w, key, true), e));
    }
    json!({"same":code==*w,"code":code,"calls":calls,"actions":ops.len(),"learn":tr,"score":te,"truth":w})
}
pub fn test(m: Model) -> serde_json::Value {
    let s = &m.s;
    let layers = sequence(s);
    let n = *s.labels.last().unwrap();
    let results = m
        .exams
        .iter()
        .map(|x| {
            let (w, key) = objective(s, &layers, x.stage, x.item, &x.kind);
            let ops = pool(s, &m.real, &m.shadow, x.stage, &x.pool, key);
            if x.kind == "course" && x.examples == n && x.pool == "history" {
                let stored = &m.real.past[x.stage][x.item];
                assert_eq!(x.fit.solution, stored.solution);
                assert_eq!(x.fit.first, stored.first)
            }
            assess(s, &w, key, &x.fit, x.examples, &ops)
        })
        .collect::<Vec<_>>();
    let mut retention = vec![];
    for (shadow, bank) in [(false, &m.real), (true, &m.shadow)] {
        for (stage, layer) in bank.past.iter().enumerate() {
            for (i, f) in layer.iter().enumerate() {
                let (mut w, key) = objective(s, &layers, stage, i, "course");
                if shadow {
                    for x in &mut w {
                        *x = (*x + 1) % s.k
                    }
                }
                let ops = bank.pool(s, &(0..stage).collect::<Vec<_>>(), key);
                retention.push(
                    json!({"shadow":shadow,"stage":stage,"i":i,"audit":assess(s,&w,key,f,n,&ops)}),
                )
            }
        }
    }
    json!({"results":results,"retention":retention})
}
