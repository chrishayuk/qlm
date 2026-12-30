//! Offline example selection. The selector receives a partition of responses,
//! never a target or reusable token identities, until it commits to a row.
use crate::{
    books::*,
    bridge::{chunk, programs},
    data::Rng,
    graph::*,
    micro::*,
    program::*,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};
#[derive(Serialize, Deserialize)]
pub struct Experiment {
    calibration: Slice,
    train: Slice,
    tests: Vec<Slice>,
    span: usize,
    batch: usize,
    seed: u64,
    seeds: usize,
    groups: Vec<usize>,
    policies: Vec<String>,
    committee: usize,
    refresh: usize,
}
struct Pool {
    hypotheses: Vec<Vec<u8>>,
    targets: Vec<u8>,
    impurity: Vec<usize>,
    us: u128,
    nodes: u64,
}
type Words = Vec<Option<Vec<usize>>>;
fn disagreement(v: impl Iterator<Item = u8>) -> usize {
    let mut bins = [0; 64];
    let mut different = 0;
    for (total, x) in v.enumerate() {
        different += total - bins[x as usize];
        bins[x as usize] += 1;
    }
    different
}
fn pool(b: &Book, p: &Words, prior: u32, s: &Experiment, ops: &[Code]) -> Pool {
    let t = Instant::now();
    let mut hypotheses = Vec::with_capacity(b.n());
    let mut targets = Vec::with_capacity(b.n());
    let mut impurity = vec![];
    let mut nodes = 0;
    let ids = (0..ops.len()).collect::<Vec<_>>();
    assert!(s.span < 63);
    for first in (0..b.n()).step_by(s.batch) {
        let n = s.batch.min(b.n() - first);
        let cases = chunk(b, false, first, n);
        let ix = Index::compile(&cases, ops, &ids, s.span);
        nodes += ix.nodes;
        let maps = ids.iter().map(|id| &ix.maps[id]).collect::<Vec<_>>();
        for (i, x) in cases.iter().enumerate() {
            let text = &x.seq.text;
            let mut symbols = vec![prior];
            let mut partition = Vec::with_capacity(p.len());
            let endings = (ix.q[i] + 1 - s.span..=ix.q[i])
                .map(|j| {
                    let w = ix.data.data()[j][2];
                    let code = symbols
                        .iter()
                        .position(|&other| other == w)
                        .unwrap_or_else(|| {
                            symbols.push(w);
                            symbols.len() - 1
                        });
                    code as u8
                })
                .collect::<Vec<_>>();
            assert_eq!(endings.len(), text.len());
            for word in p {
                let v = word.as_ref().map_or(0, |program| {
                    program.iter().fold(ix.q[i], |a, &j| maps[j][a] as usize)
                });
                partition.push(if v == 0 {
                    0
                } else {
                    endings[v + s.span - 1 - ix.q[i]]
                })
            }
            targets.push(
                symbols
                    .iter()
                    .position(|&v| v == x.seq.goal)
                    .map_or(u8::MAX, |j| j as u8),
            );
            impurity.push(disagreement(partition.iter().copied()));
            hypotheses.push(partition)
        }
    }
    Pool {
        hypotheses,
        targets,
        impurity,
        us: t.elapsed().as_micros(),
        nodes,
    }
}
#[derive(Serialize, Deserialize)]
struct Fit {
    policy: String,
    seed: u64,
    group: usize,
    count: usize,
    winner: usize,
    hits: usize,
    gain: i64,
    observed_prior: usize,
    impurity: u64,
    us: u128,
    choices: Vec<usize>,
}
fn best(scores: &[usize]) -> usize {
    (0..scores.len())
        .min_by_key(|&k| std::cmp::Reverse(scores[k]))
        .unwrap()
}
fn fit(data: &Pool, s: &Experiment, seed: u64, group: usize, policy: &str, order: &[usize]) -> Fit {
    let start = Instant::now();
    let mut rng = Rng(seed ^ (group as u64) << 36);
    let mut hits = vec![0; data.hypotheses[0].len()];
    let mut committee = (0..hits.len()).collect::<Vec<_>>();
    let mut mass = 0;
    let mut choices = vec![];
    let mut prior = 0;
    let mut observed = 0;
    for (i, rows) in order.chunks_exact(group).enumerate() {
        let mut weight = 1;
        if policy == "adaptive" && i % s.refresh == 0 {
            committee.sort_unstable_by_key(|&j| (std::cmp::Reverse(hits[j]), j))
        }
        let mut top = rows[0];
        let mut score = 0;
        for &j in rows {
            let current = if policy == "adaptive" {
                disagreement(
                    committee
                        .iter()
                        .take(s.committee)
                        .map(|&k| data.hypotheses[j][k]),
                )
            } else if policy == "minimum" {
                usize::MAX - data.impurity[j]
            } else {
                data.impurity[j]
            };
            if current > score {
                top = j;
                score = current
            }
        }
        let j = match policy {
            "maximum" | "minimum" | "adaptive" => top,
            "uniform" => rows[rng.pick(group)],
            "mixture" | "corrected" => {
                let k = if rng.pick(2) == 0 {
                    top
                } else {
                    rows[rng.pick(group)]
                };
                if policy == "corrected" && k != top {
                    weight = group + 1
                }
                k
            }
            _ => panic!(),
        };
        choices.push(j);
        mass += data.impurity[j] as u64;
        // Precisely one target revealed per group from this point.
        let y = data.targets[j];
        prior += usize::from(y == 0);
        observed += usize::from(y != u8::MAX);
        for (v, &guess) in hits.iter_mut().zip(&data.hypotheses[j]) {
            *v += weight * usize::from(guess == y)
        }
    }
    let winner = best(&hits);
    Fit {
        policy: policy.to_string(),
        seed,
        group,
        count: observed,
        winner,
        hits: hits[winner],
        gain: hits[winner] as i64 - hits[0] as i64,
        observed_prior: prior,
        impurity: mass,
        us: start.elapsed().as_micros(),
        choices,
    }
}
#[derive(Serialize, Deserialize)]
pub struct Trained {
    s: Experiment,
    ops: Vec<Code>,
    prior: u32,
    lex: Vocab,
    proposals: Words,
    arms: Vec<Fit>,
    full: Vec<usize>,
    optimal: usize,
    calibration_us: u128,
    pool_us: u128,
    nodes: u64,
}
pub fn train(s: Experiment) -> Trained {
    let ops = language();
    let mut lex = Vocab::new();
    let cal = Book::read(&s.calibration, s.span, &mut lex);
    let b = Book::read(&s.train, s.span, &mut lex);
    let prior = mode(cal.labels());
    let mut all = vec![None];
    all.extend(programs(&ops).into_iter().map(|p| Some(p.word)));
    let selection = pool(&cal, &all, prior, &s, &ops);
    let mut unique = BTreeSet::new();
    let proposals = all
        .into_iter()
        .enumerate()
        .filter_map(|(i, word)| {
            unique
                .insert(
                    selection
                        .hypotheses
                        .iter()
                        .map(|v| v[i])
                        .collect::<Vec<_>>(),
                )
                .then_some(word)
        })
        .collect::<Words>();
    let data = pool(&b, &proposals, prior, &s, &ops);
    let mut arms = vec![];
    for k in 0..s.seeds {
        let seed = s.seed + k as u64;
        let mut order = (0..b.n()).collect::<Vec<_>>();
        Rng(seed).perm(&mut order);
        for &m in &s.groups {
            assert_eq!(b.n() % m, 0);
            for policy in &s.policies {
                arms.push(fit(&data, &s, seed, m, policy, &order))
            }
        }
    }
    let mut full = vec![0; proposals.len()];
    for (row, &y) in data.hypotheses.iter().zip(&data.targets) {
        for (n, &v) in full.iter_mut().zip(row) {
            *n += usize::from(v == y)
        }
    }
    let optimal = best(&full);
    let model = Trained {
        s,
        ops,
        lex,
        prior,
        proposals,
        arms,
        full,
        optimal,
        calibration_us: selection.us,
        pool_us: data.us,
        nodes: data.nodes,
    };
    let fit = deploy(&b, &model);
    for (k, v) in fit["stats"].as_object().unwrap() {
        assert_eq!(v[0], model.full[k.parse::<usize>().unwrap()])
    }
    model
}
fn deploy(b: &Book, m: &Trained) -> serde_json::Value {
    let now = Instant::now();
    let s = &m.s;
    let mut ids = m.arms.iter().map(|v| v.winner).collect::<BTreeSet<_>>();
    ids.insert(m.optimal);
    ids.insert(0);
    let mut p = Plan::default();
    p.path("");
    let empty = p.add("none", 0, &[INPUT]);
    let mut cache = BTreeMap::new();
    let mut ends = vec![];
    for &k in &ids {
        let id = if let Some(word) = &m.proposals[k] {
            let mut state = p.path("");
            for &j in word {
                let id = *cache
                    .entry(j)
                    .or_insert_with(|| lower(&mut p, &m.ops[j], s.span).output);
                state = p.add("compose", 0, &[state, id])
            }
            state
        } else {
            empty
        };
        ends.push((k, id))
    }
    let mut stats = BTreeMap::new();
    for start in (0..b.n()).step_by(s.batch) {
        let xs = chunk(b, false, start, s.batch.min(b.n() - start));
        let (raw, q, labels) = raw(&xs);
        p.run(raw, s.span, |_, session| {
            let tokens = session.value(0, INPUT).unwrap().data();
            for &(k, id) in &ends {
                let map = session.value(0, id).unwrap().map();
                let v = stats.entry(k).or_insert([0usize; 4]);
                for (&pos, &y) in q.iter().zip(&labels) {
                    let j = map[pos] as usize;
                    assert!(j == 0 || (j <= pos && j + s.span > pos));
                    let output = if j == 0 { m.prior } else { tokens[j][2] };
                    v[0] += usize::from(y == output);
                    v[1] += usize::from(y == output && output != m.prior);
                    v[2] += usize::from(y != output && y == m.prior);
                    v[3] += usize::from(j != 0)
                }
            }
        })
    }
    json!({"stats":stats,"n":b.n(),"nodes":p.n,"edges":p.edges,"us":now.elapsed().as_micros()})
}
pub fn test(m: Trained) -> serde_json::Value {
    let tests =
        m.s.tests
            .iter()
            .map(|slice| {
                let b = Book::read(slice, m.s.span, &mut m.lex.clone());
                json!({"spec":slice,"out":deploy(&b,&m)})
            })
            .collect::<Vec<_>>();
    json!({"tests":tests})
}
