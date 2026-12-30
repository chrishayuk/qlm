//! One task-agnostic code graph for a shuffled heterogeneous population.
use crate::{
    adapt::{align, Guess, Plan},
    egraph::{execute, Code, Op},
    frontier::{revise_with, Log},
    graph::*,
    relay::{acquire, assess, target, School},
    Rng,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::time::Instant;
#[derive(Serialize, Deserialize)]
pub struct Config {
    pub setup: Plan,
    max_imports: usize,
    pub arms: Vec<String>,
}
#[derive(Serialize, Deserialize)]
struct Import {
    alignment: Guess,
    code: Code,
    solved: Vec<usize>,
    exposure: usize,
}
#[derive(Serialize, Deserialize)]
pub struct Round {
    pub arm: String,
    pub code: Code,
    log: Vec<Log>,
    imports: Vec<Import>,
    us: u128,
}
#[derive(Serialize, Deserialize)]
pub struct Model {
    cfg: Config,
    school: School,
    rounds: Vec<Round>,
    us: u128,
}
fn cover(c: &Config, rows: &[Case], bank: &[Code], shuffle: bool) -> Vec<Import> {
    let mut pending = (0..rows.len()).collect::<Vec<_>>();
    let mut out = vec![];
    for j in 0..c.max_imports {
        if pending.is_empty() {
            break;
        }
        let mut b = Batch::new(pending.iter().map(|&i| &rows[i].obs));
        let v = align(
            &b,
            bank,
            &c.setup,
            c.setup.cfg.course.seed ^ 0x338a5212 ^ j as u64,
            shuffle,
        );
        let code = v.chosen.apply(&bank[v.chosen.source]);
        let effect = execute(&mut b, &code, &[]);
        let mut solved = vec![];
        let mut rest = vec![];
        for (i, &k) in pending.iter().enumerate() {
            if b.values[effect.root[b.q[i]] as usize] == b.y[i] {
                solved.push(k)
            } else {
                rest.push(k)
            }
        }
        assert_eq!(v.hits, solved.len());
        let empty = solved.is_empty();
        out.push(Import {
            alignment: v,
            code,
            solved,
            exposure: pending.len(),
        });
        if empty {
            break;
        }
        pending = rest;
    }
    out
}
pub fn fit(c: &Config, rows: &[Case], bank: &[Code], arm: &str) -> Round {
    let t = Instant::now();
    let imports = if arm == "empty" {
        vec![]
    } else {
        cover(c, rows, bank, arm == "shuffle")
    };
    let extra = imports
        .iter()
        .filter(|x| !x.solved.is_empty())
        .map(|x| x.code.clone())
        .collect::<Vec<_>>();
    let mut log = vec![];
    let mut code = vec![];
    for _ in 0..c.setup.rounds {
        let change = revise_with(rows, &mut code, &c.setup.cfg.limits, true, &extra);
        let done = change.after == rows.len() || change.proposed.is_none();
        log.push(change);
        if done {
            break;
        }
    }
    Round {
        arm: arm.into(),
        code,
        log,
        imports,
        us: t.elapsed().as_micros(),
    }
}
pub fn train(cfg: Config) -> Model {
    let t = Instant::now();
    let setup = &cfg.setup;
    let school = acquire(&setup.cfg);
    let mut rows = vec![];
    for kind in &setup.kinds {
        rows.extend(target(&setup.cfg, kind, false).0)
    }
    Rng(setup.cfg.course.seed ^ 0xec23b5).perm(&mut rows);
    let rounds = cfg
        .arms
        .iter()
        .map(|arm| fit(&cfg, &rows, &school.bank, arm))
        .collect();
    Model {
        cfg,
        school,
        rounds,
        us: t.elapsed().as_micros(),
    }
}
fn erase(body: &mut Code, needle: &Code) -> usize {
    if needle.is_empty() {
        return 0;
    }
    let mut n = 0;
    let mut i = 0;
    while i < body.len() {
        if body[i..].len() >= needle.len() && json!(body[i..i + needle.len()]) == json!(needle) {
            body.drain(i..i + needle.len());
            n += 1;
        } else {
            if let Op::Cond(_, u, v) = &mut body[i] {
                n += erase(u, needle) + erase(v, needle)
            }
            i += 1;
        }
    }
    n
}
fn append(rows: &mut [Case], right: usize, left: usize, connect: bool) {
    for c in rows {
        let g = &mut c.obs.graph;
        let n = g.values.len();
        g.values.push(9999);
        for a in &mut g.arcs {
            a.push(0)
        }
        assert_eq!(g.arcs[right][g.root], 0);
        if connect {
            g.arcs[right][g.root] = n as u32 + 1;
            g.arcs[left][n] = g.root as u32 + 1;
        }
    }
}
pub fn test(m: Model) -> serde_json::Value {
    let mut results = vec![];
    for kind in &m.cfg.setup.kinds {
        let (rows, axes) = target(&m.cfg.setup.cfg, kind, true);
        for name in if kind == "long" {
            vec!["long", "extra", "sham"]
        } else {
            vec![kind.as_str()]
        } {
            let mut panel = rows.clone();
            if name == "extra" || name == "sham" {
                append(&mut panel, axes[1], axes[0], name == "extra")
            }
            let eval = |c: &Code| assess(&panel, c, None);
            let trials =
                m.rounds
                    .iter()
                    .map(|run| {
                        let final_score = eval(&run.code);
                        let cuts=run.imports.iter().map(|item|{
         let mut program=run.code.clone();let removed=erase(&mut program,&item.code);
         json!({"removed":removed,"cut":eval(&program),"alone":eval(&item.code)})
     }).collect::<Vec<_>>();
                        json!({"full":final_score,"cuts":cuts})
                    })
                    .collect::<Vec<_>>();
            results.push(json!({"regime":name,"trials":trials,"target":panel.iter().map(|x|x.target).collect::<Map>()}))
        }
    }
    json!(results)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::cover::Test;
    #[test]
    fn erase_only_complete_matches() {
        let c = vec![Op::Move(1), Op::Move(2)];
        let mut x = vec![Op::Cond(Test::Always, c.clone(), vec![Op::Move(1)])];
        x.extend(c.clone());
        x.extend(c.clone());
        assert_eq!(erase(&mut x, &c), 3);
        assert_eq!(erase(&mut x, &c), 0);
        assert_eq!(json!(x), json!([{"Cond":["Always",[],[{"Move":1}]]}]));
    }
}
