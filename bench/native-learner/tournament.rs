//! Policy diagnostics on a finite two-level subset of native synthesis.
//! No new execution semantics. Each leaf is executed by qlm_synth::exact.
use super::schedule::{aligned, compose, fit, score, shuffle};
use super::*;
use qlm_program::{capability, graph::ProgramGraph};
use std::collections::BTreeSet;

fn operation(t: &Task, g: ProgramGraph, steps: u64) -> Operation {
    Operation {
        graph: g,
        data: t.frame.data,
        constants: constants(t),
        inputs: vec![Reg(0)],
        outputs: vec![Reg(1), Reg(2)],
        memory: Memory::ReadOnly,
        steps: StepBound {
            base: steps,
            max: steps,
            per_unit: 0,
        },
    }
}
fn ident(t: &Task, g: ProgramGraph) -> R<capability::Id> {
    capability::id(&operation(t, g, 9)).map_err(|e| format!("{e:?}").into())
}
fn populate(
    space: &mut Space,
    t: &Task,
    n: usize,
    source: &[Example],
    seed: u64,
    gen: u64,
    sparse: bool,
) -> R<Value> {
    let mut meter = Meter::new(gen, gen.checked_mul(100).ok_or("budget overflow")?);
    let mut pool: Vec<_> = space
        .blocks
        .iter()
        .filter(|b| aligned(b))
        .cloned()
        .collect();
    if pool.is_empty() || n < pool.len() || n > 1000 {
        return Err("invalid pool size".into());
    }
    let mut ids = BTreeSet::new();
    for b in &pool {
        ids.insert(ident(t, b.graph.clone())?);
    }
    if ids.len() != pool.len() {
        return Err("duplicate operation in scale input".into());
    }
    let mut log = vec![];
    let mut s = seed;
    if pool.len() < n {
        let base = if sparse {
            pool.len().checked_sub(1).ok_or("no roots")?
        } else {
            pool.len()
        };
        let k = space.actions.len();
        let mut samples: Vec<_> = (0..base * k * k).collect();
        shuffle(&mut samples, &mut s);
        for code in samples {
            let i = code / (k * k);
            let j = code / k % k;
            let l = code % k;
            let mut b = pool[i].clone();
            b.graph = compose(&b, Some(&space.actions[j]));
            b.graph = compose(&b, Some(&space.actions[l]));
            if score(t, &b.graph, source, &mut meter)? != source.len() {
                continue;
            }
            let id = ident(t, b.graph.clone())?;
            if ids.insert(id) {
                b.entry = pool.len();
                log.push(json!([b.entry, i, j, l, id.to_string()]));
                pool.push(b);
                if pool.len() == n {
                    break;
                }
            }
        }
    }
    if pool.len() != n {
        return Err(format!("only {} candidates", pool.len()).into());
    }
    shuffle(&mut pool, &mut s);
    space.blocks = pool;
    Ok(
        json!({"derivations":log,"screen":meter.expansions,"steps":meter.work.used,"size":n,"seed":seed,
 "order":space.blocks.iter().map(|b|b.entry).collect::<Vec<_>>()}),
    )
}
struct Evidence {
    count: usize,
    total: usize,
}
impl Evidence {
    fn mean(&self, n: usize) -> f64 {
        self.total as f64 / (self.count * n) as f64
    }
}
struct Run<'a> {
    space: &'a Space,
    t: &'a Task,
    x: &'a [Example],
    exp: u64,
    work: u64,
    seed: u64,
}
impl Run<'_> {
    fn trial(&self, method: &str, preferred: usize) -> R<Value> {
        let start = Instant::now();
        let mut s = self.seed;
        let n = self.space.blocks.len();
        let k = self.space.actions.len() + 1;
        let mut actions: Vec<_> = (0..k).collect();
        shuffle(&mut actions, &mut s);
        // Same action permutation across arms. Index k-1 is unmodified execution.
        if method == "history" {
            actions.sort_by_key(|&j| j != preferred);
        }
        if method == "hedge" {
            actions.sort_by_key(|&j| {
                if j == k - 1 {
                    0
                } else if j == preferred {
                    1
                } else {
                    2
                }
            });
        }
        if method == "direct" {
            actions.sort_by_key(|&j| j != k - 1);
        }
        if method == "fixed" {
            actions.sort_unstable();
        }
        let mut stats: Vec<_> = (0..n).map(|_| Evidence { count: 0, total: 0 }).collect();
        let mut beam = vec![];
        let mut trace = vec![];
        let mut meter = Meter::new(self.exp, self.work);
        let mut hit = None;
        for round in 0..(self.exp as usize).min(n * k) {
            let i = match method {
                "hedge" => (round / 2) % n,
                "echo" | "random" | "history" | "direct" | "fixed" => round % n,
                "beam" | "greedy" | "uct" if round < n => round,
                "beam" => {
                    if round == n {
                        beam = (0..n).collect::<Vec<_>>();
                        beam.sort_by_key(|&i| std::cmp::Reverse(stats[i].total));
                        beam.truncate(2);
                    }
                    let a = beam[(round - n) % beam.len()];
                    if stats[a].count >= k {
                        break;
                    }
                    a
                }
                "greedy" | "uct" => {
                    let mut best = f64::NEG_INFINITY;
                    let mut arm = None;
                    for (i, r) in stats.iter().enumerate() {
                        if r.count >= k {
                            continue;
                        }
                        let mut u = r.mean(self.x.len());
                        if method == "uct" {
                            u += (2. * (round as f64).ln() / r.count as f64).sqrt();
                        }
                        if u > best {
                            best = u;
                            arm = Some(i)
                        }
                    }
                    arm.ok_or("no action")?
                }
                _ => return Err("unknown method".into()),
            };
            let block = &self.space.blocks[i];
            let j = if method == "echo" {
                let pos = actions
                    .iter()
                    .position(|&a| self.space.actions.get(a) == Some(&block.graph.nodes[0].action))
                    .ok_or("entry action outside space")?;
                let index = stats[i].count;
                actions[if index == 0 {
                    pos
                } else if index <= pos {
                    index - 1
                } else {
                    index
                }]
            } else {
                actions[stats[i].count]
            };
            let g = compose(block, self.space.actions.get(j));
            let hits = score(self.t, &g, self.x, &mut meter)?;
            stats[i].count += 1;
            stats[i].total += hits;
            trace.push(json!([block.entry, j, hits, meter.work.used]));
            if hits == self.x.len() {
                let op = operation(self.t, g, self.x[0].budget + 1);
                hit = Some(json!([
                    block.entry,
                    j,
                    capability::id(&op)
                        .map_err(|e| format!("{e:?}"))?
                        .to_string(),
                    capability::json::operation_json(&op)?
                ]));
                break;
            }
        }
        Ok(
            json!({"method":method,"tried":meter.expansions,"steps":meter.work.used,"hit":hit,"us":start.elapsed().as_micros(),"trace":trace}),
        )
    }
}

pub(super) fn run(
    spec: &str,
    t: &Task,
    x: &[Example],
    space: &mut Space,
    api: &Engine,
    exp: u64,
    work: u64,
) -> R<Value> {
    let parts: Vec<_> = spec.splitn(6, ',').collect();
    let [mode, seed, n, gen, source, history] = parts.as_slice() else {
        return Err("tournament,seed,size,generation_limit,source,history".into());
    };
    let seed = seed.parse::<u64>()?;
    if seed == 0 || exp > 100000 || x.len() > 64 {
        return Err("invalid tournament limits".into());
    }
    let now = Instant::now();
    if fs::metadata(source)?.len() > 65536 {
        return Err("source limit".into());
    }
    let raw = fs::read(source)?;
    let rows: Vec<Value> = serde_json::from_slice(&raw)?;
    if rows.is_empty() || rows.len() > 8 {
        return Err("source examples".into());
    }
    let screens = rows
        .iter()
        .map(|row| observe(api, row, 8, None, &[]))
        .collect::<R<Vec<_>>>()?;
    let pool = populate(
        space,
        t,
        n.parse()?,
        &screens,
        seed,
        gen.parse()?,
        *mode == "sparse",
    )?;
    let setup = now.elapsed().as_micros();
    let r = Run {
        space,
        t,
        x,
        exp,
        work,
        seed: seed ^ 0xa78cbd,
    };
    let mut trials = vec![];
    for m in ["random", "fixed", "direct", "greedy", "beam", "uct", "echo"] {
        trials.push(r.trial(m, 0)?);
    }
    let start = Instant::now();
    let original = space.actions.clone();
    let policy = fit(t, history, space)?;
    let preferred = original
        .iter()
        .position(|a| a == &space.actions[0])
        .ok_or("unknown preference")?;
    space.actions = original;
    let fit_us = start.elapsed().as_micros();
    let r = Run {
        space,
        t,
        x,
        exp,
        work,
        seed: seed ^ 0xa78cbd,
    };
    trials.push(r.trial("history", preferred)?);
    let mut extra = Value::Null;
    if *mode != "tournament" {
        trials.push(r.trial("hedge", preferred)?);
        let original = space.blocks.clone();
        let start = Instant::now();
        space.blocks.sort_by_key(|b| b.graph.nodes.len());
        let size_us = start.elapsed().as_micros();
        let mut small = Run {
            space,
            t,
            x,
            exp,
            work,
            seed: seed ^ 0xa78cbd,
        }
        .trial("hedge", preferred)?;
        small["method"] = json!("small-hedge");
        trials.push(small);
        space.blocks = original;
        let start = Instant::now();
        let table = super::schedule::rank(t, history, space)?;
        let rank_us = start.elapsed().as_micros();
        for m in ["history", "hedge"] {
            let mut trial = Run {
                space,
                t,
                x,
                exp,
                work,
                seed: seed ^ 0xa78cbd,
            }
            .trial(m, preferred)?;
            trial["method"] = json!(format!("profile-{m}"));
            trials.push(trial);
        }
        let mut checks = Meter::new(2 * space.blocks.len() as u64, work);
        let mut solutions = [vec![], vec![]];
        for b in &space.blocks {
            for (j, a) in [None, Some(&space.actions[preferred])]
                .into_iter()
                .enumerate()
            {
                if score(t, &compose(b, a), x, &mut checks)? == x.len() {
                    solutions[j].push(b.entry);
                }
            }
        }
        extra = json!({"size_us":size_us,"rank_us":rank_us,"table":table,"solutions":solutions,"diagnostic_steps":checks.work.used,"order":space.blocks.iter().map(|b|b.entry).collect::<Vec<_>>()});
    }
    // Post-search diagnostic only. Different pass masks imply different behaviour.
    let mut masks = BTreeSet::new();
    let mut diagnostic = Meter::new(space.blocks.len() as u64, work);
    for b in &space.blocks {
        let mut mask = 0u64;
        for (i, e) in x.iter().enumerate() {
            if qlm_synth::exact::reproduces(
                t,
                &b.graph,
                e,
                Limits::bounded(4096, 8192),
                &mut diagnostic.work,
            )
            .map_err(|_| "diagnostic work")?
            {
                mask |= 1u64 << i;
            }
        }
        masks.insert(mask);
    }
    Ok(
        json!({"extra":extra,"pass_masks":masks,"diagnostic_steps":diagnostic.work.used,"source":sha256_hex(&raw),"pool":pool,"setup_us":setup,"policy":policy,"policy_us":fit_us,
 "actions":space.actions.len(),"examples":x.len(),"trials":trials,"limits":[exp,work]}),
    )
}
