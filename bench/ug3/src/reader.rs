//! Cross-check the very same empty-start editor against consecutive words.
use crate::{
    egraph::{execute, size, Code},
    frontier::{revise_with, Limit, Log},
    graph::*,
    prose::{book, Slice},
    stream::{Base, Lex},
    Rng,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::time::Instant;
#[derive(Serialize, Deserialize)]
pub struct Plan {
    sample: Slice,
    validate: Slice,
    panels: Vec<Slice>,
    seed: u64,
    width: usize,
    limit: Limit,
    arms: Vec<String>,
    rounds: usize,
    packet: usize,
    batch: usize,
}
#[derive(Default, Serialize, Deserialize)]
struct Grade {
    us: u128,
    hits: usize,
    placed: usize,
    new: usize,
    new_hits: usize,
    new_possible: usize,
    indices: Map,
}
fn evaluate(rows: &[Case], code: &Code, batch: usize, bound: usize) -> Grade {
    let t = Instant::now();
    let mut g = Grade::default();
    for chunk in rows.chunks(batch) {
        let mut b = Batch::new(chunk.iter().map(|x| &x.obs));
        let effect = execute(&mut b, code, &[]);
        for (i, c) in chunk.iter().enumerate() {
            let a = effect.root[b.q[i]];
            let hit = b.values[a as usize] == b.y[i];
            g.placed += usize::from(a != 0);
            g.hits += usize::from(hit);
            if b.y[i] as usize > bound {
                g.new += 1;
                g.new_hits += usize::from(hit);
                g.new_possible += usize::from(c.obs.graph.values.contains(&b.y[i]));
            }
            g.indices.push(b.local(i, a))
        }
    }
    g.us = t.elapsed().as_micros();
    g
}
#[derive(Serialize, Deserialize)]
struct Frame {
    code: Code,
    log: Vec<Log>,
    calibration: usize,
    calibration_us: u128,
}
#[derive(Serialize, Deserialize)]
struct Path {
    arm: String,
    chosen: usize,
    frames: Vec<Frame>,
    us: u128,
}
#[derive(Serialize, Deserialize)]
pub struct Model {
    p: Plan,
    paths: Vec<Path>,
    lex: Lex,
}
pub fn train(p: Plan) -> Model {
    let mut lex = Lex::default();
    let train = book(&p.sample, p.width, &mut lex);
    let calibration = book(&p.validate, p.width, &mut lex);
    assert!(train.len().is_multiple_of(p.packet) && p.packet <= 128);
    let mut paths = vec![];
    for arm in &p.arms {
        let t = Instant::now();
        let mut frames = vec![];
        let mut data = train.clone();
        if arm == "noise" {
            let mut y = data.iter().map(|c| c.obs.answer).collect::<Map>();
            Rng(p.seed).perm(&mut y);
            for (c, w) in data.iter_mut().zip(y) {
                c.obs.answer = w
            }
        }
        let mut history = vec![];
        for rows in data.chunks(p.packet) {
            let mut code = vec![];
            let mut log = vec![];
            for _ in 0..p.rounds {
                let h = revise_with(rows, &mut code, &p.limit, true, &history);
                let done = h.after == rows.len() || h.proposed.is_none();
                log.push(h);
                if done {
                    break;
                }
            }
            if arm == "prior" {
                history.push(code.clone())
            }
            let cal = evaluate(&calibration, &code, p.batch, lex.words.len());
            frames.push(Frame {
                code,
                log,
                calibration: cal.hits,
                calibration_us: cal.us,
            });
        }
        let chosen = (0..frames.len())
            .min_by_key(|&i| {
                (
                    p.validate.n - frames[i].calibration,
                    size(&frames[i].code),
                    i,
                )
            })
            .unwrap();
        paths.push(Path {
            arm: arm.clone(),
            chosen,
            frames,
            us: t.elapsed().as_micros(),
        })
    }
    Model { p, paths, lex }
}
pub fn test(m: Model) -> serde_json::Value {
    let p = &m.p;
    let mut lex = Lex::default();
    let mut train = book(&p.sample, p.width, &mut lex);
    train.extend(book(&p.validate, p.width, &mut lex));
    assert_eq!(lex.words, m.lex.words);
    let base = Base::fit(&train, 4, false);
    let mut panels = vec![];
    for src in &p.panels {
        let mut dict = lex.clone();
        let rows = book(src, p.width, &mut dict);
        let mut cut = rows.clone();
        let mut changed = rows.clone();
        for c in &mut cut {
            for a in &mut c.obs.graph.arcs[2..] {
                a.fill(0)
            }
        }
        for c in &mut changed {
            for w in &mut c.obs.graph.values {
                *w += 1_000_000
            }
            c.obs.answer += 1_000_000;
        }
        let mut scores = vec![];
        for path in &m.paths {
            let mut all = vec![];
            for s in &path.frames {
                let grade = evaluate(&rows, &s.code, p.batch, lex.words.len());
                all.push(grade.hits)
            }
            let c = &path.frames[path.chosen].code;
            let full = evaluate(&rows, c, p.batch, lex.words.len());
            assert_eq!(full.hits, all[path.chosen]);
            let erased = evaluate(&cut, c, p.batch, lex.words.len());
            let shifted = evaluate(&changed, c, p.batch, lex.words.len() + 1_000_000);
            scores.push(json!({"full":full,"cut":erased,"renamed":shifted,"all":all}))
        }
        panels.push(json!({"name":src.book,"n":rows.len(),"scores":scores,"base":base.scores(&rows),"gold":rows.iter().map(|x|x.obs.answer).collect::<Map>()}))
    }
    json!(panels)
}
