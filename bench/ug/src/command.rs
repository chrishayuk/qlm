//! Discrete acquisition with a supplied sequence input. Each hypothesis is a
//! binding of observed symbols to map references plus a traversal direction.
pub(crate) mod infer;
use crate::{arena::*, graph::*, library::*, search::*, world::*};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{self, BufRead},
    time::Instant,
};
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Config {
    seed: u64,
    n: usize,
    test: usize,
    limit: usize,
    batch: usize,
    width: usize,
    depth: usize,
    repeat: usize,
    variants: Vec<String>,
    #[serde(default)]
    layout: String,
}
#[derive(Clone)]
struct Prompt {
    obs: Case,
    cues: Vec<u32>,
    word: Vec<usize>,
    system: Machine,
}
fn cipher(seed: u64) -> Vec<u32> {
    let mut rng = Rng(seed ^ 0x81761);
    let mut tokens = vec![];
    while tokens.len() < 5 {
        let id = 1000 + rng.pick(500000) as u32;
        if !tokens.contains(&id) {
            tokens.push(id)
        }
    }
    tokens
}
fn sample(cfg: &Config, part: &str) -> Vec<Prompt> {
    let mut g = Rng(cfg.seed
        ^ match part {
            "train" => 190003,
            "known" => 201882,
            "novel" => 229339,
            "long" => 344110,
            "unknown" => 551234,
            "rebind" => 823311,
            "flip" => 903711,
            "audit" => 1110033,
            "shift" => 4478211,
            _ => unreachable!(),
        });
    let mut codes = cipher(cfg.seed);
    if part == "rebind" {
        codes.swap(0, 1)
    }
    let reversed = (cfg.seed % 2 == 1) ^ (part == "flip");
    let mut out = vec![];
    for i in 0..if part == "train" { cfg.n } else { cfg.test } {
        let n = if part == "long" {
            8 + i % 5
        } else {
            2 + g.pick(3)
        };
        let mut word = (0..n).map(|_| g.pick(4)).collect::<Vec<_>>();
        if part == "train" || part == "known" {
            while word.windows(2).any(|v| v == [0, 1]) {
                word = (0..n).map(|_| g.pick(4)).collect()
            }
        } else {
            let j = g.pick(n - 1);
            word[j] = 0;
            word[j + 1] = 1;
        }
        let sys = Machine::new(&mut g, n, if part == "train" { 3 } else { 6 });
        let mut cues = word.iter().map(|&x| codes[x]).collect::<Vec<_>>();
        if reversed {
            cues.reverse()
        }
        let k = g.pick(cues.len() + 1);
        cues.insert(k, if part == "unknown" { 700001 } else { codes[4] });
        if part == "long" {
            cues.insert(g.pick(cues.len() + 1), codes[4])
        }
        out.push(Prompt {
            obs: sys.render(
                &word,
                if part == "shift" {
                    "mixed"
                } else {
                    &cfg.layout
                },
            ),
            word,
            cues,
            system: sys,
        });
    }
    out
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
struct Hyp {
    back: bool,
    choices: Vec<usize>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Checkpoint {
    model: Option<Hyp>,
    vocab: Vec<u32>,
    library: Bank,
    mode: String,
    count: usize,
    left: usize,
}
fn options(p: &mut Plan, lib: &Bank) -> Vec<u64> {
    let id = p.path("I");
    let mut opts = vec![p.add("none", 0, &[INPUT]), id];
    for piece in &lib.pieces {
        opts.push(p.path(piece))
    }
    opts
}
struct CmdGraph {
    p: Plan,
    obs: V,
    outputs: Vec<u64>,
    slots: Vec<u64>,
    opts: Vec<u64>,
    source: Vec<Vec<u64>>,
}
fn graph(x: &Prompt, vocab: &[u32], lib: &Bank, hyps: &[Hyp]) -> CmdGraph {
    assert!(!hyps.is_empty() && x.cues.len() < 255);
    let mut p = Plan::default();
    let opts = options(&mut p, lib);
    let (v, _) = pack(std::slice::from_ref(&x.obs));
    let mut data = v.data().to_vec();
    // A disjoint row of vocabulary indices. Zero is deliberately unbound.
    for c in &x.cues {
        data.push([
            1,
            u32::MAX,
            vocab
                .iter()
                .position(|x| x == c)
                .map_or(0, |j| (j + 1) as u32),
        ]);
    }
    let slots = (0..x.cues.len())
        .rev()
        .map(|i| p.add("from_end", i as u8, &[INPUT]))
        .collect::<Vec<_>>();
    let mut outputs = vec![];
    let mut source = vec![];
    for h in hyps {
        let table = h.choices.iter().map(|&j| opts[j]).collect::<Vec<_>>();
        let mut prev = p.path("I");
        let mut nodes = vec![];
        for i in 0..slots.len() {
            let j = if h.back { slots.len() - i - 1 } else { i };
            let mut reads = vec![slots[j], opts[0]];
            reads.extend_from_slice(&table);
            let action = p.add("choose", 0, &reads);
            prev = p.add("compose", 0, &[prev, action]);
            nodes.push(prev);
        }
        outputs.push(prev);
        source.push(nodes);
    }
    CmdGraph {
        p,
        obs: V::Data(data),
        outputs,
        slots,
        opts,
        source,
    }
}
#[derive(Serialize)]
struct Stat {
    seen: usize,
    scored: usize,
    nodes: u64,
    edges: u64,
    us: u128,
    remaining: Vec<usize>,
    truncated: bool,
}
fn acquire(cfg: &Config, xs: &[Prompt], mode: &str, lib: Bank) -> (Vec<Checkpoint>, Stat) {
    let start = Instant::now();
    let mut vocab = vec![];
    let mut front = vec![Hyp {
        back: false,
        choices: vec![],
    }];
    if mode != "forward" {
        front.push(Hyp {
            back: true,
            choices: vec![],
        })
    }
    let mut checkpoints = vec![];
    let mut stat = Stat {
        seen: 0,
        scored: 0,
        nodes: 0,
        edges: 0,
        us: 0,
        remaining: vec![],
        truncated: false,
    };
    for (t, x) in xs.iter().enumerate() {
        for &c in &x.cues {
            if !vocab.contains(&c) {
                vocab.push(c);
                let mut expanded = vec![];
                for h in &front {
                    for i in if mode == "noskip" { 2 } else { 1 }..lib.pieces.len() + 2 {
                        if expanded.len() == cfg.limit {
                            stat.truncated = true;
                            break;
                        }
                        let mut y = h.clone();
                        y.choices.push(i);
                        expanded.push(y)
                    }
                }
                front = expanded;
            }
        }
        let mut good = vec![];
        stat.seen += front.len();
        // Equal bindings on the visible keys share a run; keep the individual
        // assignments for every future utterance.
        let visible = vocab.iter().map(|c| x.cues.contains(c)).collect::<Vec<_>>();
        let mut shared = BTreeMap::<Hyp, Vec<Hyp>>::new();
        for h in front {
            let mut view = h.clone();
            for (j, &v) in visible.iter().enumerate() {
                if !v {
                    view.choices[j] = 0
                }
            }
            shared.entry(view).or_default().push(h)
        }
        let keys = shared.keys().cloned().collect::<Vec<_>>();
        for chunk in keys.chunks(cfg.batch) {
            let a = graph(x, &vocab, &lib, chunk);
            stat.nodes += a.p.n;
            stat.edges += a.p.edges;
            stat.scored += chunk.len();
            a.p.run(a.obs, cfg.repeat, |_, sess| {
                let data = sess.value(0, INPUT).unwrap().data();
                for (h, id) in chunk.iter().zip(a.outputs) {
                    let k = sess.value(0, id).unwrap().map()[1] as usize;
                    if k != 0 && data[k][2] == data[x.obs.gold + 1][2] {
                        good.extend(shared.remove(h).unwrap())
                    }
                }
            });
        }
        front = good;
        front.sort();
        stat.remaining.push(front.len());
        if [1, 2, 4, 8, 12, 16, 24, 32].contains(&(t + 1)) || t + 1 == cfg.n {
            checkpoints.push(Checkpoint {
                model: front.first().cloned(),
                vocab: vocab.clone(),
                library: lib.clone(),
                mode: mode.into(),
                count: t + 1,
                left: front.len(),
            })
        }
    }
    stat.us = start.elapsed().as_micros();
    (checkpoints, stat)
}
fn learn(cfg: &Config) {
    let lim = Limits {
        depth: cfg.depth,
        width: cfg.width,
        repeat: cfg.repeat,
    };
    let single = if cfg.variants.iter().any(|v| !v.starts_with("infer")) {
        sources(cfg.seed as usize, lim, 12, false)
    } else {
        vec![]
    };
    let multi = if cfg.variants.iter().any(|v| v == "mdl" || v == "mine") {
        sources(cfg.seed as usize, lim, 12, true)
    } else {
        vec![]
    };
    let mdl = compress(&multi, 8, 20);
    let train = sample(cfg, "train");
    let mut out = vec![];
    for mode in &cfg.variants {
        if mode.starts_with("infer") {
            out.push(infer::run(cfg, &train, mode));
            continue;
        }
        let lib = match mode.as_str() {
            "mdl" => Bank {
                pieces: mdl.clone(),
                exclusive: true,
            },
            "mine" => bank(&multi, "mine_only", cfg.seed as usize),
            "bad" => bank(&single, "bank_wrong_only", cfg.seed as usize),
            _ => bank(&single, "bank_only", cfg.seed as usize),
        };
        let (models, stats) = acquire(cfg, &train, mode, lib);
        out.push(json!({"models":models,"stats":stats}));
    }
    println!(
        "{}",
        json!({"config":cfg,"single":single,"multi":multi,"ledger":out})
    );
}
#[derive(Default, Serialize)]
struct Grade {
    n: usize,
    hit: usize,
    covered: usize,
    refs: usize,
    actions: usize,
    sequence_memo: usize,
    coincide: usize,
    cue_edit: usize,
    via_alt: usize,
    via_remove: usize,
    via_same: usize,
    via_ran: usize,
    cue_alt: usize,
    cue_missing: usize,
    sham: usize,
    restored: usize,
    eligible: usize,
    nodes: u64,
    edges: u64,
    us: u128,
}
fn assess(
    cfg: &Config,
    rows: &[Prompt],
    m: &Checkpoint,
    part: &str,
    memory: &BTreeSet<Vec<u32>>,
) -> Grade {
    let mut z = Grade {
        n: rows.len(),
        ..Default::default()
    };
    let codes = cipher(cfg.seed);
    let now = Instant::now();
    for x in rows {
        z.sequence_memo += usize::from(memory.contains(&x.cues));
        let Some(h) = m.model.as_ref() else { continue };
        let a = graph(x, &m.vocab, &m.library, std::slice::from_ref(h));
        let output = a.outputs[0];
        z.nodes += a.p.n;
        z.edges += a.p.edges;
        a.p.run(a.obs, cfg.repeat, |g, sess| {
            let end = sess.value(0, output).unwrap().clone();
            let proof = sess.provenance(0, output);
            let k = end.map()[1] as usize;
            let data = sess.value(0, INPUT).unwrap().data();
            z.covered += usize::from(k != 0);
            z.hit += usize::from(k != 0 && data[k][2] == data[x.obs.gold + 1][2]);
            let mut refs = vec![];
            let mut prev = 1;
            for &j in &a.source[0] {
                let pos = sess.value(0, j).unwrap().map()[1] as usize;
                if pos != prev {
                    refs.push(pos)
                }
                prev = pos;
            }
            z.refs += usize::from(
                refs.iter()
                    .copied()
                    .eq(x.obs.via.iter().skip(1).step_by(2).map(|&j| j + 1)),
            );
            let mut expanded = String::new();
            for &j in &a.slots {
                let ix = sess.value(0, j).unwrap().map()[0] as usize;
                if ix == 0 {
                    expanded.push('?');
                    continue;
                }
                let idx = h.choices[ix - 1];
                if idx > 1 {
                    let piece = &m.library.pieces[idx - 2];
                    if h.back {
                        expanded.insert_str(0, piece)
                    } else {
                        expanded.push_str(piece)
                    }
                }
            }
            let gold = x
                .word
                .iter()
                .map(|&v| match cfg.layout.as_str() {
                    "edge" => ["EF", "EL", "ER", "ET"][v],
                    "early" => ["AF", "AL", "AR", "AT"][v],
                    _ => ["ELL", "EL", "ER", "ERR"][v],
                })
                .collect::<String>();
            z.actions += usize::from(part != "shift" && gold == expanded);
            if part != "audit" {
                return;
            }
            let mut modified = x.word.clone();
            let idx = modified.iter().position(|&v| v == 0).unwrap();
            modified[idx] = 1;
            let alt = x.system.render(&modified, &cfg.layout);
            assert_eq!(alt.rows, x.obs.rows);
            z.coincide += usize::from(alt.gold == x.obs.gold);
            let Some(new) = m.vocab.iter().position(|&v| v == codes[1]) else {
                return;
            };
            let mut slot = x
                .cues
                .iter()
                .enumerate()
                .filter(|&(_, c)| *c == codes[0])
                .map(|(i, _)| i);
            let pos = if cfg.seed % 2 == 1 {
                slot.next_back()
            } else {
                slot.next()
            }
            .unwrap();
            z.eligible += 1;
            let stage = if h.back { a.slots.len() - 1 - pos } else { pos };
            let producer = a.source[0][stage];
            let mut change = sess.value(0, producer).unwrap().map().to_vec();
            for v in [alt.via[2 * idx + 1] + 1, 0] {
                change[1] = v as u32;
                let (val, changed, ran) = sess.probe(|probe| {
                    let t = probe
                        .intervene(g, 0, producer, Some(V::Map(change.clone())))
                        .unwrap();
                    let result = probe.value(0, output).unwrap().map();
                    assert_eq!(&result[2..], &end.map()[2..]);
                    (
                        result[1] as usize,
                        probe.provenance(0, output) != proof,
                        t.ran(),
                    )
                });
                if v == 0 {
                    z.via_remove += usize::from(val == 0 && changed)
                } else {
                    z.via_ran += usize::from(ran > 0);
                    z.via_alt += usize::from(
                        val == alt.gold + 1
                            && changed
                            && k == x.obs.gold + 1
                            && alt.gold != x.obs.gold,
                    );
                    z.via_same += usize::from(
                        val == alt.gold + 1
                            && changed
                            && k == x.obs.gold + 1
                            && alt.gold == x.obs.gold,
                    )
                }
                assert_eq!(sess.value(0, output), Some(&end));
                assert_eq!(sess.provenance(0, output), proof);
                z.restored += 1;
            }

            for (kind, (node, replacement)) in [
                (a.slots[pos], V::Map(vec![1 + new as u32])),
                (a.slots[pos], V::Map(vec![0])),
                (a.opts[0], V::Map((0..end.map().len() as u32).collect())),
            ]
            .into_iter()
            .enumerate()
            {
                let (answer, changed) = sess.probe(|probe| {
                    probe.intervene(g, 0, node, Some(replacement)).unwrap();
                    (
                        probe.value(0, output).unwrap().map()[1] as usize,
                        probe.provenance(0, output) != proof,
                    )
                });
                match kind {
                    0 => {
                        z.cue_edit += usize::from(answer == alt.gold + 1 && changed);
                        z.cue_alt += usize::from(
                            answer == alt.gold + 1
                                && changed
                                && alt.gold != x.obs.gold
                                && k == x.obs.gold + 1,
                        )
                    }
                    1 => z.cue_missing += usize::from(answer == 0),
                    _ => z.sham += usize::from(answer == k && !changed),
                }
                assert_eq!(sess.value(0, output), Some(&end));
                assert_eq!(sess.provenance(0, output), proof);
                z.restored += 1;
            }
        });
    }
    z.us = now.elapsed().as_micros();
    z
}
pub fn run(train: bool) {
    for line in io::stdin().lock().lines() {
        let text = line.unwrap();
        if train {
            learn(&serde_json::from_str(&text).unwrap());
            continue;
        }
        let a: serde_json::Value = serde_json::from_str(&text).unwrap();
        let c: Config = serde_json::from_value(a["config"].clone()).unwrap();
        let original = sample(&c, "train");
        for v in a["ledger"].as_array().unwrap() {
            let models: Vec<Checkpoint> = serde_json::from_value(v["models"].clone()).unwrap();
            for m in &models {
                let memory = original
                    .iter()
                    .take(m.count)
                    .map(|x| x.cues.clone())
                    .collect::<BTreeSet<_>>();
                for part in [
                    "known", "novel", "long", "rebind", "flip", "unknown", "audit", "shift",
                ] {
                    if m.count != c.n && part != "novel" {
                        continue;
                    }
                    let rows = sample(&c, part);
                    let score = assess(&c, &rows, m, part, &memory);
                    println!(
                        "{}",
                        json!({"seed":c.seed,"mode":m.mode,"count":m.count,"left":m.left,"part":part,"score":score})
                    );
                }
            }
        }
    }
}
