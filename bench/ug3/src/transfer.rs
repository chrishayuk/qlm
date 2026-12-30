use crate::{
    course::{fit, flat, Word},
    fault::{project, scene},
    graph::*,
    join::*,
    scale::alphabet,
    Rng,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
#[derive(Serialize, Deserialize)]
pub struct Spec {
    seed: u64,
    k: usize,
    length: usize,
    source: usize,
    alias: usize,
    extra: Vec<usize>,
    tests: usize,
    limit: Limit,
}
fn latent(s: &Spec) -> Vec<Word> {
    let mut r = Rng(s.seed);
    let a = (0..s.length).map(|_| r.pick(s.k)).collect::<Word>();
    let b = a.iter().map(|i| (i + s.k / 2) % s.k).collect::<Word>();
    let mut all = vec![a, b];
    for i in 0..2 {
        let mut t = all[i].clone();
        let j = r.pick(s.length);
        t[j] = (t[j] + s.k / 2) % s.k;
        all.push(t)
    }
    for _ in 0..5 {
        all.push((0..s.length).map(|_| r.pick(s.k)).collect())
    }
    for i in 0..4 {
        let mut w = all[i].clone();
        let j = r.pick(s.length);
        w[j] = (w[j] + 1) % s.k;
        all.push(w)
    }
    all
}
fn problem(s: &Spec, side: usize, flank: bool) -> Word {
    let mut a = latent(s)[side].clone();
    if flank {
        let mut r = Rng(s.seed ^ 0xa175);
        a.insert(0, r.pick(s.k));
        a.push(r.pick(s.k))
    }
    a
}
fn worlds(s: &Spec, word: &Word, id: Option<usize>, test: bool) -> Vec<Case> {
    let mut r = Rng(s.seed
        ^ 0xfaab882
        ^ ((id.unwrap_or(14) + 1) as u64 * 724453)
        ^ if test { 0xc0155a8 } else { 0 });
    let p = chain(&alphabet(s.k), word);
    let n = if test {
        s.tests
    } else if id.is_some() {
        s.source
    } else {
        s.alias + s.extra.last().unwrap()
    };
    (0..n)
        .map(|i| {
            let target = id.is_none() && !test;
            let size = if test { 29 + r.pick(11) } else { 13 };
            let mut g = scene(
                &mut r,
                s.k,
                size,
                if target && i >= s.alias { 4 } else { 0 },
                0,
            );
            if target && i < s.alias {
                for j in s.k / 2..s.k {
                    g.arcs[j] = g.arcs[j - s.k / 2].clone()
                }
            }
            project(g, &p)
        })
        .collect()
}
fn library(s: &Spec, bank: &[Fit], side: usize, arm: &str) -> Vec<E> {
    let mut ids = match arm {
        "mixed" | "reverse" => (0..8).collect::<Vec<_>>(),
        "matched" | "swapped" => vec![side ^ usize::from(arm == "swapped"), 4, 5, 6, 7, 8],
        "corrupt" => vec![9, 10, 11, 12, 4, 5, 6, 7],
        "absent" => vec![],
        _ => unreachable!(),
    };
    Rng(s.seed ^ 0x87fbee).perm(&mut ids);
    if arm == "reverse" {
        ids.reverse()
    }
    let mut ops = alphabet(s.k);
    ops.extend(ids.into_iter().filter_map(|i| bank[i].solution.clone()));
    ops
}
#[derive(Serialize, Deserialize)]
struct Trial {
    flank: bool,
    arm: String,
    extra: usize,
    models: [Fit; 2],
}
#[derive(Serialize, Deserialize)]
pub struct Model {
    s: Spec,
    bank: Vec<Fit>,
    trials: Vec<Trial>,
}
pub fn train(s: Spec) -> Model {
    let bank = latent(&s)
        .iter()
        .enumerate()
        .map(|(i, w)| fit(&worlds(&s, w, Some(i), false), &alphabet(s.k), s.limit))
        .collect::<Vec<_>>();
    let mut trials = vec![];
    for flank in [false, true] {
        let rows: [_; 2] = std::array::from_fn(|i| worlds(&s, &problem(&s, i, flank), None, false));
        for arm in [
            "mixed", "reverse", "corrupt", "absent", "matched", "swapped",
        ] {
            for &extra in &s.extra {
                let models = std::array::from_fn(|i| {
                    fit(
                        &rows[i][..s.alias + extra],
                        &library(&s, &bank, i, arm),
                        s.limit,
                    )
                });
                trials.push(Trial {
                    flank,
                    arm: arm.into(),
                    extra,
                    models,
                })
            }
        }
    }
    Model { s, bank, trials }
}
pub fn test(m: Model) -> serde_json::Value {
    let s = &m.s;
    let all = latent(s);
    let sources = all
        .iter()
        .zip(&m.bank)
        .enumerate()
        .map(|(i, (w, f))| {
            f.solution.as_ref().map(|e|{
   let tr=evaluate(&worlds(s,w,Some(i),false),e);assert_eq!(tr.hits,s.source);
   json!({"truth":w,"same":flat(e)==*w,"train":tr,"test":evaluate(&worlds(s,w,Some(i),true),e)})
  })
        })
        .collect::<Vec<_>>();
    let mut results = vec![];
    for x in &m.trials {
        let n = s.alias + x.extra;
        let train: [_; 2] =
            std::array::from_fn(|i| worlds(s, &problem(s, i, x.flank), None, false));
        let test: [_; 2] = std::array::from_fn(|i| worlds(s, &problem(s, i, x.flank), None, true));
        for (a, b) in train[0]
            .iter()
            .chain(&test[0])
            .zip(train[1].iter().chain(&test[1]))
        {
            assert_eq!(a.obs.graph, b.obs.graph)
        }
        let tied = train[0][..n]
            .iter()
            .zip(&train[1])
            .all(|(a, b)| a.obs.answer == b.obs.answer);
        let different = test[0]
            .iter()
            .zip(&test[1])
            .map(|(a, b)| a.target != b.target)
            .collect::<Vec<_>>();
        if x.extra == 0 {
            assert!(tied)
        }
        let mut pair = vec![];
        let mut predictions = vec![];
        for side in 0..2 {
            let ops = library(s, &m.bank, side, &x.arm);
            let f = &x.models[side];
            let mut guess = vec![0; s.tests];
            let mut metrics = serde_json::Value::Null;
            if let Some(e) = &f.solution {
                assert_eq!(chain(&ops, &f.first), *e);
                let tr = evaluate(&train[side][..n], e);
                assert_eq!(tr.hits, n);
                let te = evaluate(&test[side], e);
                guess = te.picks.clone();
                let correct = guess
                    .iter()
                    .enumerate()
                    .filter(|(j, a)| different[*j] && **a == test[side][*j].target)
                    .count();
                let uses = f.first.iter().map(|&j| flat(&ops[j])).collect::<Vec<_>>();
                metrics = json!({"same":flat(e)==problem(s,side,x.flank),"right":uses.contains(&all[side]),"wrong":uses.contains(&all[1-side]),"train":tr,"test":te,"correct":correct})
            }
            pair.push(metrics);
            predictions.push(guess)
        }
        if tied && !matches!(x.arm.as_str(), "matched" | "swapped") {
            assert_eq!(x.models[0].solution, x.models[1].solution);
            assert_eq!(predictions[0], predictions[1])
        }
        results.push(json!({"tied":tied,"discord":different.iter().filter(|&&x|x).count(),"pair":pair,"predictions":predictions}))
    }
    json!({"sources":sources,"results":results})
}
