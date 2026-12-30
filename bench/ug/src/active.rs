use crate::{arena::*, graph::*, join, library::*, search::*, world::*};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{self, BufRead},
    time::Instant,
};
#[derive(Serialize, Deserialize, Clone)]
pub struct Setting {
    pub seed: u64,
    pub hops: usize,
    pub n: usize,
    pub width: usize,
    pub menu: usize,
    pub labels: usize,
    pub test: usize,
    pub bank: String,
    pub max_maps: usize,
    pub max_pairs: usize,
    pub chunk: usize,
    pub repeat: usize,
    pub source_depth: usize,
    pub source_width: usize,
}
#[derive(Serialize, Deserialize)]
struct Ask {
    chosen: usize,
    buckets: usize,
    collision: u64,
    kept: usize,
    changed: bool,
    nodes: u64,
    edges: u64,
    compared: usize,
    elapsed_us: u128,
    proposal: String,
}
#[derive(Serialize, Deserialize)]
struct Ledger {
    setting: Setting,
    bank: Bank,
    name: String,
    initial: Vec<String>,
    steps: Vec<Ask>,
    menu_hash: String,
}
fn predictions(
    init: &[String],
    idx: &[usize],
    bank: &Bank,
    obs: &V,
    anchors: &[usize],
    cfg: &Setting,
) -> (Vec<Vec<u32>>, u64, u64) {
    let mut pred = vec![];
    let mut nodes = 0;
    let mut edges = 0;
    for ids in idx.chunks(cfg.chunk) {
        let mut p = Plan::default();
        bank.register(&mut p);
        let programs = ids.iter().map(|&k| p.path(&init[k])).collect::<Vec<_>>();
        p.run(obs.clone(), cfg.repeat, |_, sess| {
            let t = sess.value(0, INPUT).unwrap().data();
            for id in programs {
                let map = sess.value(0, id).unwrap().map();
                pred.push(
                    anchors
                        .iter()
                        .map(|&q| t[map[q] as usize][2])
                        .collect::<Vec<_>>(),
                );
            }
        });
        nodes += p.n;
        edges += p.edges;
    }
    (pred, nodes, edges)
}
fn candidate_loss(pred: &[Vec<u32>], j: usize) -> (u64, usize) {
    let mut hist = BTreeMap::new();
    for x in pred {
        *hist.entry(x[j]).or_insert(0u64) += 1
    }
    (hist.values().map(|v| v * v).sum(), hist.len())
}
fn query(
    cfg: &Setting,
    init: &[String],
    bank: &Bank,
    train: &[Machine],
    kind: &str,
    active: bool,
) -> Ledger {
    let word = word(cfg.seed, cfg.hops);
    let mut g = Rng(cfg.seed ^ 0x77aa10);
    let mut live = (0..init.len()).collect::<Vec<_>>();
    let mut steps = vec![];
    let mut records = vec![];
    for _ in 0..cfg.labels {
        if live.len() <= 1 {
            break;
        }
        let mut panel = vec![];
        let mut old = vec![];
        for _ in 0..cfg.menu {
            let base = &train[g.pick(train.len())];
            let before = base.present(&word);
            let mut machine = base.clone();
            match kind {
                "edit" | "sham" => machine.intervene(&mut g, kind == "sham"),
                "wide" | "fresh" => {
                    machine = Machine::new(
                        &mut g,
                        cfg.hops,
                        if kind == "wide" {
                            2 * cfg.width
                        } else {
                            cfg.width
                        },
                    )
                }
                _ => panic!(),
            }
            panel.push(machine.present(&word));
            old.push(before);
        }
        // Construct the whole menu in both arms. Random uses the first item only.
        // Label access is confined to eligibility update after the choice.
        let (batch, positions) = pack(&panel);
        let (visible, q) = if active {
            (batch.clone(), positions)
        } else {
            pack(&panel[..1])
        };
        records.push(knotrail::snapshot::pin(
            &serde_json::to_vec(batch.data()).unwrap(),
        ));
        let anchors = q.iter().map(|v| v.0).collect::<Vec<_>>();
        let now = Instant::now();
        let (pred, nodes, edges) = predictions(init, &live, bank, &visible, &anchors, cfg);
        let (collision, chosen, buckets) = (0..anchors.len())
            .map(|j| {
                let (c, b) = candidate_loss(&pred, j);
                (c, j, b)
            })
            .min()
            .unwrap();
        let target = |c: &Case| *c.rows.iter().flatten().nth(c.gold).unwrap();
        let label = target(&panel[chosen]);
        let changed = target(&old[chosen]) != label;
        if kind == "sham" {
            assert!(!changed)
        }
        let compared = pred.len() * anchors.len();
        live = live
            .into_iter()
            .zip(pred)
            .filter_map(|(k, p)| (p[chosen] == label).then_some(k))
            .collect();
        steps.push(Ask {
            chosen,
            buckets,
            collision,
            kept: live.len(),
            changed,
            nodes,
            edges,
            compared,
            elapsed_us: now.elapsed().as_micros(),
            proposal: live.first().map_or_else(String::new, |&k| init[k].clone()),
        });
    }
    let menu_hash = format!("{:x?}", knotrail::snapshot::pin(records.as_flattened()));
    Ledger {
        setting: cfg.clone(),
        bank: bank.clone(),
        name: format!("{kind}_{}", if active { "active" } else { "random" }),
        initial: init.to_vec(),
        steps,
        menu_hash,
    }
}
pub fn learn(cfg: Setting) {
    assert!(cfg.width >= 2 && cfg.menu > 0 && cfg.chunk > 0);
    let start = Instant::now();
    let lim = Limits {
        depth: cfg.source_depth,
        width: cfg.source_width,
        repeat: cfg.repeat,
    };
    let src = sources(cfg.seed as usize, lim, 12, cfg.bank == "mdl");
    let bank = if cfg.bank == "mdl" {
        Bank {
            pieces: compress(&src, 8, 20),
            exclusive: true,
        }
    } else {
        bank(&src, "bank_only", cfg.seed as usize)
    };
    assert!(!bank.pieces.is_empty());
    let mut g = Rng(cfg.seed ^ 0x1872a);
    let training = (0..cfg.n)
        .map(|_| Machine::new(&mut g, cfg.hops, cfg.width))
        .collect::<Vec<_>>();
    let word = word(cfg.seed, cfg.hops);
    let cases = training
        .iter()
        .map(|v| v.present(&word))
        .collect::<Vec<_>>();
    let fit = join::join(&cases, lim, &bank, cfg.max_maps, cfg.max_pairs);
    let mut init = fit.tied.clone();
    let mut unique = BTreeSet::new();
    init.retain(|s| unique.insert(bank.expand(s)));
    let setup = start.elapsed().as_micros();
    let mut ledgers = vec![];
    for kind in ["fresh", "wide", "edit", "sham"] {
        for a in [false, true] {
            ledgers.push(query(&cfg, &init, &bank, &training, kind, a))
        }
    }
    println!(
        "{}",
        json!({"cfg":cfg,"setup_us":setup,"src":src,"fit":fit,"ledgers":ledgers})
    );
}
pub fn run(train: bool) {
    for l in io::stdin().lock().lines() {
        let line = l.unwrap();
        if train {
            learn(serde_json::from_str(&line).unwrap());
            continue;
        }
        let mut archive: serde_json::Value = serde_json::from_str(&line).unwrap();
        let ledgers: Vec<Ledger> = serde_json::from_value(archive["ledgers"].take()).unwrap();
        let c = &ledgers[0].setting;
        let mut g = Rng(c.seed ^ 0x19000341);
        let truth = word(c.seed, c.hops);
        let xs = (0..c.test)
            .map(|_| Machine::new(&mut g, c.hops, c.width + 2).present(&truth))
            .collect::<Vec<_>>();
        let witness = truth
            .iter()
            .map(|&v| ["ELL", "EL", "ER", "ERR"][v])
            .collect::<String>();
        // For independent structural verification only, after all acquisition.
        assert_eq!(score(&xs, &witness, c.repeat).exact_trace, xs.len());
        let mut cache = BTreeMap::new();
        for z in &ledgers {
            let valid = z.initial.iter().any(|s| z.bank.expand(s) == witness);
            let initial = z.initial.first().cloned().unwrap_or_default();
            for k in [0, 1, 2, 4, 8, 12, 16]
                .into_iter()
                .filter(|&k| k <= c.labels)
            {
                let used = z.steps.len().min(k);
                let (s, kept) = if used == 0 {
                    (&initial, z.initial.len())
                } else {
                    let r = &z.steps[used - 1];
                    (&r.proposal, r.kept)
                };
                let key = z.bank.expand(s);
                let matches = key == witness;
                let m = cache.entry(key).or_insert_with(|| {
                    if s.is_empty() {
                        Score {
                            n: xs.len(),
                            ..Default::default()
                        }
                    } else {
                        score_lib(&xs, s, c.repeat, &z.bank)
                    }
                });
                println!(
                    "{}",
                    json!({"seed":c.seed,"name":z.name,"budget":k,"used":used,"kept":kept,"initial":z.initial.len(),"covered":valid,"matched":matches,"score":m})
                );
            }
        }
    }
}
