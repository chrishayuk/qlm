use crate::{
    course::*,
    graph::*,
    join::{chain, Fit},
    scale::alphabet,
    splice::*,
    Rng,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::time::Instant;
#[derive(Serialize, Deserialize)]
pub struct Config {
    pub s: Spec,
    pub cap: usize,
    pub depth: usize,
    pub width: usize,
    pub sample: usize,
}
#[derive(Serialize, Deserialize)]
struct Trial {
    kind: String,
    i: usize,
    arm: String,
    outcome: Outcome,
    ordinary: Option<Fit>,
    random: Option<Rewrite>,
    draws: usize,
    random_us: u128,
}
#[derive(Serialize, Deserialize)]
pub struct Model {
    cfg: Config,
    bank: Bank,
    shadow: Bank,
    trials: Vec<Trial>,
}
fn target(s: &Spec, base: &Word, i: usize, kind: &str) -> (Word, usize, usize, u64) {
    let mut r = Rng(s.seed ^ 0xdb3401 ^ ((i + 1) as u64 * 3777));
    let n = base.len();
    let j = r.pick(n);
    let change = |r: &mut Rng, x: usize| (x + 1 + r.pick(s.k - 1)) % s.k;
    let mut w = base.clone();
    let (l, h, key) = match kind {
        "unchanged" => (0, 0, 0),
        "single" => {
            w[j] = change(&mut r, w[j]);
            (j, j + 1, 1)
        }
        "double" => {
            w[j] = change(&mut r, w[j]);
            let k = (j + n / 2) % n;
            w[k] = change(&mut r, w[k]);
            (j.min(k), j.max(k) + 1, 2)
        }
        "insert" => {
            w.insert(j, r.pick(s.k));
            (j, j, 3)
        }
        "remove" => {
            w.remove(j);
            (j, j + 1, 4)
        }
        "span" => {
            let j = r.pick(n - 3);
            w.splice(j..j + 3, [r.pick(s.k)]);
            (j, j + 3, 5)
        }
        "unrelated" => {
            w = (0..8).map(|_| r.pick(s.k)).collect();
            (0, n, 6)
        }
        _ => unreachable!(),
    };
    (w, l, h, 5462 + key * 300 + i as u64)
}
fn dictionary(s: &Spec, a: &Bank, b: &Bank, arm: &str, key: u64) -> Vec<E> {
    match arm {
        "all" => a.pool(s, &[0, 1, 2], key),
        "recent" => a.pool(s, &[2], key),
        "wrong" => b.pool(s, &[0, 1, 2], key),
        _ => unreachable!(),
    }
}
fn sample(b: &Batch, ops: &[E], d: usize, limit: usize, key: u64) -> (Option<Rewrite>, usize) {
    let mut r = Rng(key ^ 0xa1ffa9c);
    let k = ops.len();
    let size = ops.iter().map(|e| flat(e).len()).collect::<Vec<_>>();
    for j in 0..limit {
        let width = 1 + r.pick(d);
        let slot = r.pick(width);
        let name = r.pick(k);
        let x = r.pick(size[name] + 1);
        let y = r.pick(size[name] + 1);
        let p = Rewrite {
            left: (0..slot).map(|_| r.pick(k)).collect(),
            name,
            start: x.min(y),
            stop: x.max(y),
            fill: r.pick(k + 1),
            right: (slot + 1..width).map(|_| r.pick(k)).collect(),
        };
        let w = p.code(ops, true);
        if b.q
            .iter()
            .zip(&b.y)
            .all(|(&a, &v)| b.values[w.iter().fold(a, |x, &l| b.maps[l][x] as usize)] == v)
        {
            return (Some(p), j + 1);
        }
    }
    (None, limit)
}
pub fn train(cfg: Config) -> Model {
    let s = &cfg.s;
    let course = sequence(s);
    let mut bank = Bank::new();
    let mut shadow = Bank::new();
    for layer in &course[..3] {
        bank.add(s, layer, false);
        shadow.add(s, layer, true)
    }
    let mut trials = vec![];
    for (i, base) in course[3].iter().enumerate() {
        for kind in [
            "single",
            "unchanged",
            "insert",
            "remove",
            "span",
            "double",
            "unrelated",
        ] {
            let (w, _, _, key) = target(s, base, i, kind);
            let rows = make(s, &w, key, false);
            let b = Batch::new(rows.iter().map(|x| &x.obs));
            for arm in ["all", "recent", "wrong"] {
                if arm != "all" && kind != "single" {
                    continue;
                }
                let ops = dictionary(s, &bank, &shadow, arm, key);
                let outcome = search(&b, &ops, cfg.depth, cfg.cap, cfg.width);
                let ordinary = (arm == "all").then(|| fit(&rows, &ops, s.budget));
                let t = Instant::now();
                let (random, draws) = if arm == "all" {
                    sample(
                        &b,
                        &ops,
                        outcome.depth,
                        (outcome.query + outcome.inserts).min(cfg.sample),
                        s.seed ^ key,
                    )
                } else {
                    (None, 0)
                };
                trials.push(Trial {
                    kind: kind.into(),
                    i,
                    arm: arm.into(),
                    outcome,
                    ordinary,
                    random,
                    draws,
                    random_us: t.elapsed().as_micros(),
                })
            }
        }
    }
    Model {
        cfg,
        bank,
        shadow,
        trials,
    }
}
fn grade(rows: &[Case], w: &Word) -> Grade {
    let k = rows[0].obs.graph.arcs.len();
    if w.is_empty() {
        let mut extended = rows.to_vec();
        for x in &mut extended {
            let n = x.obs.graph.values.len();
            x.obs.graph.arcs.push((1..=n as u32).collect())
        }
        evaluate(&extended, &E::At(k))
    } else {
        evaluate(rows, &chain(&alphabet(k), w))
    }
}
pub fn test(m: Model) -> serde_json::Value {
    let s = &m.cfg.s;
    let course = sequence(s);
    let mut results = vec![];
    for x in &m.trials {
        let base = &course[3][x.i];
        let (w, l, h, key) = target(s, base, x.i, &x.kind);
        let ops = dictionary(s, &m.bank, &m.shadow, &x.arm, key);
        let train = make(s, &w, key, false);
        let test = make(s, &w, key, true);
        let check = |code: &Word| {
            let tr = grade(&train, code);
            assert_eq!(tr.hits, train.len());
            json!({"train":tr,"test":grade(&test,code),"code":code,"recovered":*code==w})
        };
        let edited=x.outcome.program.as_ref().map(|p|{
   let code=p.code(&ops,true);let before=p.code(&ops,false);
   let offset:usize=p.left.iter().map(|&id|flat(&ops[id]).len()).sum();
   let site=offset+p.start==l&&offset+p.stop==h;
   json!({"before":before,"old":grade(&test,&before),"chosen":check(&code),"base":before==*base,"site":site,"located":before==*base&&site,"minimal":p.stop-p.start})
  });
        let ordinary = x
            .ordinary
            .as_ref()
            .and_then(|a| a.solution.as_ref())
            .map(|e| check(&flat(e)));
        let random = x.random.as_ref().map(|e| check(&e.code(&ops, true)));
        results.push(json!({"base":base,"truth":w,"range":[l,h],"edit":edited,"ordinary":ordinary,"random":random}))
    }
    json!({"results":results})
}
