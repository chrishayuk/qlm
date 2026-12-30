mod check;
mod data;
pub(crate) mod joint;
mod language;
use crate::{graph::*, world::*};
use data::*;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{self, BufRead},
    time::Instant,
};

#[derive(Serialize, Deserialize, Clone)]
struct Config {
    seed: u64,
    family: String,
    n: usize,
    events: usize,
    positions: usize,
    depth: usize,
    width: usize,
    batch: usize,
    bound: usize,
    test: usize,
    length: usize,
    modes: Vec<String>,
}
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Rule {
    back: bool,
    otherwise: usize,
    arms: Vec<[usize; 3]>,
}
fn timeline(h: usize, back: bool) -> Vec<usize> {
    let mut t = (0..h).collect::<Vec<_>>();
    if back {
        t.reverse()
    }
    t
}
fn compose(p: &mut Plan, items: &[u64], balanced: bool) -> u64 {
    if items.len() == 1 {
        return items[0];
    }
    let cut = if balanced {
        items.len() / 2
    } else {
        items.len() - 1
    };
    let l = compose(p, &items[..cut], balanced);
    let r = compose(p, &items[cut..], balanced);
    p.add("compose", 0, &[l, r])
}
struct Frame {
    p: Plan,
    fields: Vec<[u64; 6]>,
    ends: Vec<u64>,
    history: Vec<u64>,
}
fn compile(h: usize, rules: &[Rule], balanced: bool, trace: bool) -> Frame {
    compile_with(h, rules, balanced, trace, None)
}
fn compile_with(
    h: usize,
    rules: &[Rule],
    balanced: bool,
    trace: bool,
    edit: Option<(usize, usize, usize)>,
) -> Frame {
    assert!((1..=50).contains(&h));
    let mut p = Plan::default();
    let i = p.path("I");
    let fields = (0..h)
        .map(|t| {
            std::array::from_fn(|k| {
                if k == 0 {
                    i
                } else {
                    p.add("field", (t * 5 + k) as u8, &[INPUT])
                }
            })
        })
        .collect::<Vec<[u64; 6]>>();
    let mut shared = BTreeMap::new();
    let mut ends = vec![];
    let mut history = vec![];
    for r in rules {
        let mut timeline_maps = vec![];
        for t in timeline(h, r.back) {
            let mut args = fields[t];
            if let Some((time, from, to)) = edit {
                if time == t {
                    args[from + 1] = args[to + 1]
                }
            }
            let tail = lower(&mut p, &mut shared, r, args);
            timeline_maps.push(tail);
        }
        if trace {
            let mut state = i;
            for &m in &timeline_maps {
                state = p.add("compose", 0, &[state, m]);
                history.push(state)
            }
        }
        ends.push(compose(&mut p, &timeline_maps, balanced))
    }
    Frame {
        p,
        fields,
        ends,
        history,
    }
}
#[derive(Default, Serialize, Deserialize)]
struct Fit {
    best: Option<Rule>,
    hits: usize,
    examined: usize,
    nodes: u64,
    edges: u64,
    gens: Vec<(usize, usize, usize)>,
    us: u128,
    tied: usize,
}
fn input(xs: &[Trial]) -> (V, Vec<(usize, usize)>) {
    pack(&xs.iter().map(|x| x.input.clone()).collect::<Vec<_>>())
}
fn fit(cfg: &Config, train: &[Trial], mode: &str, parent: Option<&Rule>) -> Fit {
    let mut rng = Rng(cfg.seed ^ 0x827517);
    let now = Instant::now();
    let (obs, qa) = input(train);
    let mut result = Fit::default();
    let mut pop = vec![];
    let mut arms = vec![];
    for a in 0..6 {
        for b in a + 1..6 {
            for y in 0..6 {
                arms.push([a, b, y]);
            }
        }
        for back in [false, true] {
            pop.push(Rule {
                back,
                otherwise: a,
                arms: vec![],
            })
        }
    }
    if let Some(p) = parent {
        pop = vec![p.clone()]
    }
    let width = if mode == "greedy" { 1 } else { cfg.width };
    for depth in 0..=cfg.depth {
        let mut rank = vec![];
        for chunk in pop.chunks(cfg.batch) {
            let f = compile(train[0].slots.len(), chunk, true, false);
            result.nodes += f.p.n;
            result.edges += f.p.edges;
            f.p.run(obs.clone(), cfg.bound, |_, sess| {
                let data = sess.value(0, INPUT).unwrap().data();
                for (r, id) in chunk.iter().zip(f.ends) {
                    let m = sess.value(0, id).unwrap().map();
                    let state = qa.iter().map(|&(q, _)| m[q] as usize).collect::<Vec<_>>();
                    let err = qa
                        .iter()
                        .zip(&state)
                        .filter(|&(&(_, y), &j)| j == 0 || data[y][2] != data[j][2])
                        .count();
                    rank.push((err, rng.pick(usize::MAX), r.clone(), state))
                }
            });
        }
        rank.sort();
        result.examined += rank.len();
        let err = rank[0].0;
        let tied = rank.iter().take_while(|x| x.0 == err).count();
        result.gens.push((err, tied, pop.len()));
        if result.best.is_none() || result.hits < qa.len() - err {
            result.hits = qa.len() - err;
            result.tied = tied;
            result.best = Some(rank[0].2.clone());
        }
        if err == 0 || depth == cfg.depth || mode == "constant" || parent.is_some() && depth == 1 {
            break;
        }
        if mode == "random" {
            rng.shuffle(&mut rank)
        }
        pop.clear();
        let mut seen = BTreeSet::new();
        let mut parents = 0;
        for (_, _, r, state) in rank {
            if mode == "distinct" && !seen.insert(state) {
                continue;
            }
            for &arm in &arms {
                let (lo, hi) = match mode {
                    "append" => (r.arms.len(), r.arms.len()),
                    "insert" => (0, r.arms.len()),
                    "vary" => {
                        let i = rng.pick(r.arms.len() + 1);
                        (i, i)
                    }
                    _ => (0, 0),
                };
                for place in lo..=hi {
                    let mut child = r.clone();
                    child.arms.insert(place, arm);
                    pop.push(child)
                }
            }
            parents += 1;
            if parents == width {
                break;
            }
        }
    }
    result.us = now.elapsed().as_micros();
    result
}
#[derive(Default, Serialize)]
struct Grade {
    n: usize,
    right: usize,
    refs: usize,
    history: usize,
    stationary: usize,
    changed: usize,
    change_hits: usize,
    nodes: u64,
    edges: u64,
    us: u128,
}
fn assess(xs: &[Trial], r: &Rule, bound: usize) -> Grade {
    let now = Instant::now();
    let mut z = Grade {
        n: xs.len(),
        ..Default::default()
    };
    let (obs, qa) = input(xs);
    let f = compile(xs[0].slots.len(), std::slice::from_ref(r), true, true);
    z.nodes = f.p.n;
    z.edges = f.p.edges;
    f.p.run(obs, bound, |_, sess| {
        let data = sess.value(0, INPUT).unwrap().data();
        let output = sess.value(0, f.ends[0]).unwrap();
        assert_eq!(output, sess.value(0, *f.history.last().unwrap()).unwrap());
        for (x, &(q, y)) in xs.iter().zip(&qa) {
            let k = output.map()[q] as usize;
            z.right += usize::from(data[k][2] == data[y][2]);
            z.refs += usize::from(k == y);
            z.stationary += usize::from(data[q][2] == data[y][2]);
            z.changed += usize::from(data[q][2] != data[y][2]);
            z.change_hits += usize::from(data[q][2] != data[y][2] && data[k][2] == data[y][2]);
            let hist = f
                .history
                .iter()
                .map(|&j| sess.value(0, j).unwrap().map()[q] as usize);
            z.history += usize::from(
                timeline(x.slots.len(), r.back) == x.slots
                    && hist.eq(x.states.iter().skip(1).map(|s| s + q)),
            );
        }
    });
    z.us = now.elapsed().as_micros();
    z
}
pub fn text(train: bool) {
    language::run(train)
}
pub fn run(train: bool) {
    for line in io::stdin().lock().lines() {
        let s = line.unwrap();
        if train {
            let cfg: Config = serde_json::from_str(&s).unwrap();
            let xs = make(&cfg, cfg.n, cfg.events, cfg.positions, 0x185395);
            let brief = make(&cfg, cfg.n, 2, cfg.positions, 0x462117);
            let mut prior = BTreeMap::new();
            let mut models = BTreeMap::new();
            for m in &cfg.modes {
                let fit_result = match m.as_str() {
                    "reuse" | "misaligned" => {
                        let mut spec = cfg.clone();
                        spec.family = "exchange".into();
                        if m == "misaligned" {
                            spec.seed ^= 0x77ac24
                        }
                        let old = make(&spec, cfg.n, 2, cfg.positions, 0xcab09a);
                        let src = fit(&spec, &old, "beam", None);
                        let result = fit(&cfg, &xs, m, src.best.as_ref());
                        prior.insert(m, src);
                        result
                    }
                    "short" => fit(&cfg, &brief, "beam", None),
                    "short_insert" => fit(&cfg, &brief, "insert", None),
                    _ => fit(&cfg, &xs, m, None),
                };
                models.insert(m, fit_result);
            }
            println!("{}", json!({"cfg":cfg,"models":models,"prior":prior}))
        } else {
            let raw: serde_json::Value = serde_json::from_str(&s).unwrap();
            let cfg: Config = serde_json::from_value(raw["cfg"].clone()).unwrap();
            let models: BTreeMap<String, Fit> =
                serde_json::from_value(raw["models"].clone()).unwrap();
            for (mode, f) in models {
                let r = f.best.unwrap();
                let mut retention = None;
                if let Some(src) = raw["prior"].get(&mode) {
                    let mut spec = cfg.clone();
                    spec.family = "exchange".into();
                    if mode == "misaligned" {
                        spec.seed ^= 0x77ac24
                    }
                    let original: Fit = serde_json::from_value(src.clone()).unwrap();
                    let old = make(&spec, cfg.test, cfg.length, cfg.positions + 3, 0x961aba);
                    retention = Some([
                        assess(&old, &original.best.unwrap(), cfg.bound),
                        assess(&old, &r, cfg.bound),
                    ]);
                }
                for (part, h, w, salt) in [
                    ("same", cfg.events, cfg.positions, 0x503382),
                    ("long", cfg.length, cfg.positions + 3, 0x192307),
                ] {
                    let xs = make(&cfg, cfg.test, h, w, salt);
                    let grade = assess(&xs, &r, cfg.bound);
                    let audit = if matches!(mode.as_str(), "beam" | "reuse" | "short_insert")
                        && part == "long"
                    {
                        Some(check::audit(&xs, &r, &cfg))
                    } else {
                        None
                    };
                    println!(
                        "{}",
                        json!({"seed":cfg.seed,"mode":mode,"part":part,"family":cfg.family,"grade":grade,"audit":audit,"retention":retention})
                    )
                }
            }
        }
    }
}

fn lower(p: &mut Plan, shared: &mut BTreeMap<[u64; 5], u64>, r: &Rule, args: [u64; 6]) -> u64 {
    let mut tail = args[r.otherwise];
    for &[a, b, y] in r.arms.iter().rev() {
        let inputs = [INPUT, args[a], args[b], args[y], tail];
        tail = *shared
            .entry(inputs)
            .or_insert_with(|| p.add("if_equal", 0, &inputs))
    }
    tail
}
