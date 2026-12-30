//! Frozen runner. The evidence ledger is written separately from model tickets.
//! Evaluation reads no fitting examples or source solutions.
use crate::{graph::*, join, library::*, loops, repair, search::*, world::*};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs::OpenOptions,
    io::{self, BufRead, Write},
    time::Instant,
};
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Spec {
    pub family: String,
    pub seed: usize,
    pub hops: usize,
    pub n: usize,
    pub width: usize,
    pub depth: usize,
    pub bound: usize,
    pub extra: usize,
    pub versions: usize,
    pub test: usize,
    pub modes: Vec<String>,
}
#[derive(Serialize, Deserialize, Debug, Clone)]
struct Model {
    program: String,
    library: Bank,
}
#[derive(Serialize, Deserialize, Debug)]
struct Ticket {
    spec: Spec,
    mode: String,
    model: Model,
}
impl Spec {
    fn steps(&self) -> Vec<i32> {
        let mut g = Rng(self.seed as u64 ^ 0x14783);
        (0..self.hops).map(|_| [-2, -1, 1, 2][g.pick(4)]).collect()
    }
    fn limit(&self) -> Limits {
        Limits {
            width: self.width,
            depth: self.depth,
            repeat: self.bound,
        }
    }
    fn shape(&self) -> loops::Shape {
        loops::Shape {
            delta: if self.seed.is_multiple_of(2) { -2 } else { 2 },
            earlier: self.seed % 4 < 2,
            variable: false,
            collision: true,
            distract: self.extra,
            versions: self.versions,
        }
    }
    fn rows(&self, split: &str, n: usize) -> Vec<Case> {
        let mut g = Rng(self.seed as u64
            ^ match split {
                "train" => 0xaf20c,
                "more" => 0x9128e,
                "test" => 0xf38165f,
                "flip" => 0x44e62c,
                "sparse" => 0x61390a2,
                _ => panic!(),
            });
        let target = matches!(split, "test" | "flip" | "sparse");
        let steps = self.steps();
        let v = self.versions + usize::from(split != "train");
        (0..n)
            .map(|i| {
                if self.family == "loop" {
                    assert_eq!(split, "train");
                    loops::fork(
                        &mut g,
                        1 + i % 3,
                        loops::Shape {
                            collision: i % 4 != 0,
                            ..self.shape()
                        },
                    )
                    .case
                } else if self.family == "dense" && split != "sparse" {
                    lattice(
                        &mut g,
                        &steps,
                        self.extra + 2 * usize::from(target),
                        v,
                        split == "flip",
                    )
                } else {
                    let c = chain(
                        &mut g,
                        &steps,
                        self.extra * (1 + usize::from(target)),
                        v,
                        false,
                    );
                    if split == "flip" {
                        reverse_case(c)
                    } else {
                        c
                    }
                }
            })
            .collect()
    }
}
fn learn(s: &Spec) -> Vec<(String, Model, Value)> {
    let seed = s.seed as u64;
    let lim = s.limit();
    let train = s.rows("train", s.n);
    let mut out = vec![];
    if s.family == "loop" {
        let fit = loops::acquire(&train, lim);
        for (name, v) in [
            ("fixed", &fit.fixed),
            ("repeat", &fit.raw),
            ("guard", &fit.guarded),
        ] {
            out.push((
                name.into(),
                Model {
                    program: v.clone(),
                    library: Bank::default(),
                },
                json!(fit),
            ));
        }
        return out;
    }
    if s.family == "adapt" {
        let more = s.rows("more", 8);
        let initial = fit(&train, lim, "pair_retain", seed, &Bank::default());
        for mode in &s.modes {
            let (program, e) = match mode.as_str() {
                "frozen" => (initial.winner.clone(), json!(initial)),
                "refit" => {
                    let mut combined = train.clone();
                    combined.extend_from_slice(&more);
                    let f = fit(&combined, lim, "pair_retain", seed, &Bank::default());
                    (f.winner.clone(), json!(f))
                }
                _ => {
                    let (name, b) = mode.split_once('_').unwrap();
                    let total = b.parse().unwrap();
                    let r = repair::repair(
                        &train,
                        &more,
                        &initial.winner,
                        repair::Policy {
                            mode: name,
                            rounds: 8,
                            budget: 180,
                            repeat: s.bound,
                            seed,
                            parity: if name == "guided" { 4 } else { 0 },
                            total,
                        },
                    );
                    (r.winner.clone(), json!(r))
                }
            };
            out.push((
                mode.clone(),
                Model {
                    program,
                    library: Bank::default(),
                },
                e,
            ));
        }
        return out;
    }
    let start = Instant::now();
    let one = if s.modes.iter().any(|m| m.starts_with("atom")) {
        sources(s.seed, lim, 12, false)
    } else {
        vec![]
    };
    let au = start.elapsed().as_micros();
    let start = Instant::now();
    let multi = if s
        .modes
        .iter()
        .any(|m| m.starts_with("mdl") || m == "frequency")
    {
        sources(s.seed, lim, 12, true)
    } else {
        vec![]
    };
    let mu = start.elapsed().as_micros();
    let start = Instant::now();
    let dict = compress(&multi, 8, 20);
    let du = start.elapsed().as_micros();
    for mode in &s.modes {
        let mut b = Bank::default();
        let mut how = "pair_retain";
        if mode.starts_with("atom") {
            b = bank(&one, "bank_only", s.seed)
        }
        if mode.starts_with("mdl") {
            b.pieces = dict.clone();
            b.exclusive = !b.pieces.is_empty();
        }
        if mode == "frequency" {
            b = bank(&multi, "mine_only", s.seed)
        }
        if mode.ends_with("_mix") {
            b.exclusive = false
        }
        if mode.ends_with("_wrong") {
            let mut rng = Rng(seed ^ 0xda823);
            for x in &mut b.pieces {
                let mut a = x.as_bytes().to_vec();
                rng.shuffle(&mut a);
                *x = String::from_utf8(a).unwrap()
            }
        }
        if mode.ends_with("_maps") {
            how = "pair_maps"
        }
        if mode.ends_with("_forward") {
            how = "forward"
        }
        if mode == "primitive" || mode == "wide" {
            how = "pair_retain"
        }
        if [
            "pair_bad",
            "forward",
            "independent",
            "sham",
            "random",
            "single",
            "blind",
            "live",
            "branch",
            "multiplicity",
        ]
        .contains(&mode.as_str())
        {
            how = mode
        }
        let budget = Limits {
            width: lim.width * if mode == "wide" { 2 } else { 1 },
            ..lim
        };
        let f = if mode.ends_with("_join") {
            join::join(&train, budget, &b, 512, 350000)
        } else {
            fit(
                if how == "single" { &train[..1] } else { &train },
                budget,
                how,
                seed,
                &b,
            )
        };
        assert!(!f.winner.is_empty());
        let meta = if out.is_empty() {
            json!({"one":one,"multi":multi,"dict":dict,"one_us":au,"multi_us":mu,"compress_us":du})
        } else {
            Value::Null
        };
        out.push((
            mode.clone(),
            Model {
                program: f.winner.clone(),
                library: b,
            },
            json!({"fit":f,"sources":meta}),
        ))
    }
    out
}
fn ticket_hash(m: &Model) -> String {
    let bytes = serde_json::to_vec(m).unwrap();
    knotrail::snapshot::pin(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
pub fn train(path: &str) {
    let mut log = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .unwrap();
    for line in io::stdin().lock().lines() {
        let spec: Spec = serde_json::from_str(&line.unwrap()).unwrap();
        for (mode, model, evidence) in learn(&spec) {
            let id = ticket_hash(&model);
            writeln!(log,"{}",json!({"spec":spec,"mode":mode,"id":id,"bytes":serde_json::to_vec(&model).unwrap().len(),"evidence":evidence})).unwrap();
            println!(
                "{}",
                serde_json::to_string(&Ticket {
                    spec: spec.clone(),
                    mode,
                    model
                })
                .unwrap()
            );
        }
    }
}
fn assess(t: &Ticket, part: &str, rows: &[Case], audit: Value) {
    let s = &t.spec;
    let m = &t.model;
    let measured = score_lib(rows, &m.program, s.bound, &m.library);
    let mut p = Plan::default();
    m.library.register(&mut p);
    let last = p.path(&m.program);
    let (input, qa) = pack(rows);
    let start = Instant::now();
    let data_id = knotrail::snapshot::pin(&serde_json::to_vec(input.data()).unwrap());
    let (y, why) = p.run(input, s.bound, |_, sess| {
        let map = sess.value(0, last).unwrap().map();
        let pred = qa
            .iter()
            .map(|&(q, _)| {
                let k = map[q] as usize;
                if k == 0 {
                    None
                } else {
                    Some(k - q)
                }
            })
            .collect::<Vec<_>>();
        (pred, sess.provenance(0, last).unwrap())
    });
    let us = start.elapsed().as_micros();
    let hits = y
        .iter()
        .zip(rows)
        .filter(|(a, b)| **a == Some(b.gold))
        .count();
    assert_eq!(hits, measured.refs);
    let base = if ["primitive", "frozen"].contains(&t.mode.as_str()) {
        Some(retrieve(&s.rows("train", s.n), rows))
    } else {
        None
    };
    println!(
        "{}",
        json!({"seed":s.seed,"mode":t.mode,"id":ticket_hash(m),"part":part,"score":measured,"inputs":data_id,"pred":y,"why":why,
    "base":base,"audit":audit,"exec_us":us,"nodes":p.n,"edges":p.edges})
    );
}
pub fn evaluate() {
    for line in io::stdin().lock().lines() {
        let t: Ticket = serde_json::from_str(&line.unwrap()).unwrap();
        let s = &t.spec;
        if s.family == "loop" {
            let sh = s.shape();
            let mut rng = Rng(s.seed as u64 ^ 0x7938abcd);
            for (part, shape, h) in [
                (
                    "clean",
                    loops::Shape {
                        collision: false,
                        ..sh
                    },
                    s.hops,
                ),
                ("alias", sh, s.hops),
                (
                    "gap",
                    loops::Shape {
                        delta: sh.delta * 2,
                        ..sh
                    },
                    s.hops,
                ),
                (
                    "pad",
                    loops::Shape {
                        variable: true,
                        ..sh
                    },
                    s.hops,
                ),
                (
                    "flip",
                    loops::Shape {
                        earlier: !sh.earlier,
                        ..sh
                    },
                    s.hops,
                ),
                ("long", sh, s.bound),
                ("cut", sh, s.bound + 1),
            ] {
                let fs = (0..s.test)
                    .map(|_| loops::fork(&mut rng, h, shape))
                    .collect::<Vec<_>>();
                let audit = if part == "alias" && t.mode == "guard" {
                    json!(loops::audit(&fs, &t.model.program, s.bound))
                } else {
                    Value::Null
                };
                let rows = fs.into_iter().map(|f| f.case).collect::<Vec<_>>();
                assess(&t, part, &rows, audit)
            }
        } else {
            for part in ["test", "flip", "sparse"] {
                if part == "sparse" && s.family != "dense" {
                    continue;
                }
                assess(&t, part, &s.rows(part, s.test), Value::Null);
            }
        }
    }
}
