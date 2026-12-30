//! Can acquired programs travel under hidden coordinate permutations?
use crate::{
    egraph::*,
    evolve::evidence,
    frontier::{revise, Limit, Log},
    graph::*,
    latent::synthetic,
    remap::*,
    stories::{traced, Spec},
    stream::Lex,
    Rng,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::time::Instant;
#[derive(Serialize, Deserialize)]
pub struct Config {
    pub course: Spec,
    pub limits: Limit,
    pub prefix: Vec<usize>,
    pub epochs: Vec<usize>,
    pub cap: usize,
}
#[derive(Serialize, Deserialize)]
pub struct School {
    pub bank: Vec<Code>,
    log: Vec<Log>,
    lex: Lex,
}
#[derive(Serialize, Deserialize)]
struct Trial {
    kind: String,
    n: usize,
    arm: String,
    fit: Fit,
}
#[derive(Serialize, Deserialize)]
struct Cold {
    kind: String,
    code: Code,
    log: Vec<Log>,
}
#[derive(Serialize, Deserialize)]
pub struct Model {
    cfg: Config,
    school: School,
    trials: Vec<Trial>,
    cold: Vec<Cold>,
    us: u128,
}
pub fn acquire(cfg: &Config) -> School {
    let mut bank = vec![];
    let mut log = vec![];
    let mut lex = Lex::default();
    for name in ["time", "synthetic"] {
        let mut s = cfg.course.clone();
        s.style = name.into();
        let rows = evidence(&s, &mut lex);
        let mut program = vec![];
        for (i, &n) in cfg.epochs.iter().enumerate() {
            log.push(revise(&rows[..n], &mut program, &cfg.limits, true));
            if i == cfg.epochs.len() / 2 - 1 || i + 1 == cfg.epochs.len() {
                bank.push(program.clone())
            }
        }
    }
    School { bank, log, lex }
}
fn scramble(rows: &mut [Case], seed: u64) -> Vec<usize> {
    let mut r = Rng(seed ^ 0xe30c752a);
    let mut axes = vec![0, 1, 2, 3];
    r.perm(&mut axes);
    let mut alphabet = (3001..=7096).collect::<Vec<u32>>();
    r.perm(&mut alphabet);
    for c in rows {
        let g = &c.obs.graph;
        let n = g.values.len();
        let mut pos = (0..n).collect::<Vec<_>>();
        r.perm(&mut pos);
        let mut arcs = vec![vec![0; n]; 4];
        let mut values = vec![0; n];
        for i in 0..n {
            values[pos[i]] = alphabet[g.values[i] as usize];
            for (j, &k) in axes.iter().enumerate() {
                let v = g.arcs[j][i];
                if v != 0 {
                    arcs[k][pos[i]] = pos[v as usize - 1] as u32 + 1
                }
            }
        }
        c.target = pos[c.target as usize - 1] as u32 + 1;
        c.obs.answer = alphabet[c.obs.answer as usize];
        assert_eq!(values[c.target as usize - 1], c.obs.answer);
        c.obs.graph = Scene {
            values,
            arcs,
            root: pos[g.root],
        }
    }
    axes
}
pub fn target(cfg: &Config, kind: &str, held: bool) -> (Vec<Case>, Vec<usize>) {
    let mut s = cfg.course.clone();
    let n = *cfg.prefix.last().unwrap();
    let mut lex = Lex::default();
    s.tests = n + if held { cfg.course.tests } else { 0 };
    let mut rows = if matches!(kind, "symbolic" | "drift") {
        synthetic(&s, if kind == "drift" { "drift" } else { "fresh" }).0
    } else {
        s.seed ^= 0x7ef40;
        traced(
            &s,
            &mut lex,
            match kind {
                "long" => "combined",
                "simple" => "fresh",
                _ => kind,
            },
        )
        .0
    };
    let axes = scramble(&mut rows, cfg.course.seed);
    if held {
        rows.drain(..n);
    }
    (rows, axes)
}
pub fn train(cfg: Config) -> Model {
    let t = Instant::now();
    let school = acquire(&cfg);
    let mut trials = vec![];
    let mut cold = vec![];
    for kind in ["simple", "long", "symbolic"] {
        let (rows, _) = target(&cfg, kind, false);
        let mut code = vec![];
        let mut log = vec![];
        for _ in &cfg.epochs {
            let edit = revise(&rows, &mut code, &cfg.limits, true);
            let done = edit.after == rows.len() || edit.proposed.is_none();
            log.push(edit);
            if done {
                break;
            }
        }
        cold.push(Cold {
            kind: kind.into(),
            code,
            log,
        });
        for &n in &cfg.prefix {
            let b = Batch::new(rows[..n].iter().map(|r| &r.obs));
            for arm in [
                "blind",
                "order",
                "random",
                "frequency",
                "rigid",
                "literal",
                "missing",
            ] {
                if n < *cfg.prefix.last().unwrap() && !matches!(arm, "blind" | "order" | "random") {
                    continue;
                }
                let mut bank = school.bank.clone();
                if arm == "missing" {
                    let start = if kind == "symbolic" { 2 } else { 0 };
                    bank[start].clear();
                    bank[start + 1].clear()
                }
                let fit = solve(
                    &b,
                    &bank,
                    arm,
                    cfg.course.seed ^ if arm == "order" { 0x7bda9b4 } else { 0x84fa771 },
                    cfg.cap,
                );
                trials.push(Trial {
                    kind: kind.into(),
                    n,
                    arm: arm.into(),
                    fit,
                })
            }
        }
    }
    Model {
        cfg,
        school,
        trials,
        cold,
        us: t.elapsed().as_micros(),
    }
}
pub fn assess(
    rows: &[Case],
    program: &Code,
    matched: Option<(&Binding, &Code)>,
) -> serde_json::Value {
    let mut b = Batch::new(rows.iter().map(|c| &c.obs));
    let t = Instant::now();
    let result = execute(&mut b, program, &[]);
    let us = t.elapsed().as_micros();
    let picks =
        b.q.iter()
            .enumerate()
            .map(|(i, &q)| {
                if let Some((assignment, template)) = matched {
                    let (a, _, _) = scalar(&b, i, assignment, template);
                    assert_eq!(a, result.root[q])
                }
                b.local(i, result.root[q])
            })
            .collect::<Map>();
    let refs = picks
        .iter()
        .zip(rows)
        .filter(|(a, c)| **a == c.target)
        .count();
    json!({"hits":rows.len()-b.loss(&result.root),"refs":refs,"nodes":result.nodes,"picks":picks,"us":us})
}
pub fn test(m: Model) -> serde_json::Value {
    let mut results = vec![];
    for trial in &m.trials {
        let (rows, axes) = target(&m.cfg, &trial.kind, true);
        let score=trial.fit.winner.as_ref().map(|v|{
   let template=&m.school.bank[v.source];let expr=v.apply(template);
   let fit=assess(&target(&m.cfg,&trial.kind,false).0[..trial.n],&expr,Some((v,template)));
   assert_eq!(fit["hits"],trial.n);
   let eval=assess(&rows,&expr,Some((v,template)));
   let mut broken=v.clone();broken.words.clear();let unbound=assess(&rows,&broken.apply(template),Some((&broken,template)));
   broken=v.clone();broken.axes=(0..4).collect();let unrotated=assess(&rows,&broken.apply(template),Some((&broken,template)));
   json!({"axes":axes,"recovered":axes==v.axes,"fit":fit,"eval":eval,"unbound":unbound,"unrotated":unrotated})
  });
        results.push(score)
    }
    let cold = m
        .cold
        .iter()
        .map(|x| assess(&target(&m.cfg, &x.kind, true).0, &x.code, None))
        .collect::<Vec<_>>();
    json!({"results":results,"cold":cold})
}

// Same held scenes under the old surface convention, keeping the target dictionary.
pub fn original(cfg: &Config, kind: &str) -> Vec<Case> {
    let mut s = cfg.course.clone();
    let n = *cfg.prefix.last().unwrap();
    s.tests += n;
    let mut lex = Lex::default();
    s.seed ^= 0x7ef40;
    traced(&s, &mut lex, kind);
    let mut rows = traced(&s, &mut lex, "combined").0;
    scramble(&mut rows, cfg.course.seed);
    rows.drain(..n);
    rows
}
