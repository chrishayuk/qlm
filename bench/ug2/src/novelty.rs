//! Outcome-blind retention policies. No labels or task-specific programs here.
use crate::{
    chain_data::*,
    data::{Rng, Trial},
    invent::{self, Study},
    micro::*,
    program::*,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{collections::BTreeMap, time::Instant};
#[derive(Serialize, Deserialize)]
pub struct Novel {
    study: Study,
    sparse: invent::ResultSet,
    echo: invent::ResultSet,
    arms: BTreeMap<String, Vec<usize>>,
    effects: BTreeMap<String, Effect>,
    target: Vec<invent::Set>,
}
#[derive(Serialize, Deserialize)]
struct Effect {
    compile_us: u128,
    decide_us: u128,
    nodes: u64,
    positions: usize,
    added: usize,
    degenerate: usize,
}
fn unordered(seed: u64, alphabet: usize, n: usize) -> Vec<Example> {
    let mut r = Rng(seed);
    (0..n)
        .map(|_| Example {
            seq: Trial {
                text: (0..20).map(|_| r.pick(alphabet) as u32 + 1).collect(),
                goal: 0,
                referent: 0,
                other: 0,
                revoke: 0,
                sham: 0,
                trail: vec![],
            },
            start: r.pick(20),
        })
        .collect()
}
fn blind(
    name: &str,
    mut xs: Vec<Example>,
    ops: &[Code],
    rank: &[usize],
    bound: usize,
    arms: &mut BTreeMap<String, Vec<usize>>,
) -> Effect {
    for x in &mut xs {
        let t = &mut x.seq;
        t.goal = 0;
        t.referent = 0;
        t.other = 0;
        t.revoke = 0;
        t.sham = 0;
        t.trail.clear();
    }
    let all = (0..ops.len()).collect::<Vec<_>>();
    let fixed = all
        .iter()
        .copied()
        .filter(|&i| ops[i].jump.is_empty())
        .collect::<Vec<_>>();
    let index = Index::compile(&xs, ops, &all, bound);
    assert!(index.labels.iter().all(|&y| y == 0));
    let t = Instant::now();
    let m = index.data.data().len() - 1;
    let mut declined = 0;
    let mut counts = 0;
    for sampling in ["positions", "anchors", "far"] {
        let positions = if sampling == "anchors" {
            index.q.clone()
        } else {
            (1..=m).collect()
        };
        let pattern = |j: usize| {
            positions
                .iter()
                .map(|k| index.maps[&j][*k])
                .collect::<Vec<_>>()
        };
        let mut baseline = vec![
            vec![0; positions.len()],
            positions.iter().map(|&j| j as u32).collect(),
        ];
        baseline.extend(fixed.iter().copied().map(pattern));
        let mut chosen = fixed.clone();
        if sampling != "far" {
            for &id in rank {
                let v = pattern(id);
                if baseline.contains(&v) || v.iter().all(|&x| x == v[0]) {
                    declined += 1;
                    continue;
                }
                baseline.push(v);
                chosen.push(id);
                if chosen.len() == fixed.len() + 2 {
                    break;
                }
            }
        } else {
            for _ in 0..2 {
                let mut winner = None;
                let mut best = 0;
                for &id in rank
                    .iter()
                    .take_while(|&&k| ops[k].cost() == ops[rank[0]].cost())
                {
                    let v = pattern(id);
                    let distance = baseline
                        .iter()
                        .map(|old| old.iter().zip(&v).filter(|(a, b)| a != b).count())
                        .min()
                        .unwrap();
                    if distance > best {
                        best = distance;
                        winner = Some(id)
                    }
                }
                if let Some(id) = winner {
                    chosen.push(id);
                    baseline.push(pattern(id))
                }
            }
        }
        counts += chosen.len() - fixed.len();
        chosen.sort_unstable();
        arms.insert(format!("{name}_{sampling}"), chosen);
    }
    Effect {
        compile_us: index.us,
        decide_us: t.elapsed().as_micros(),
        nodes: index.nodes,
        positions: m,
        added: counts,
        degenerate: declined,
    }
}
pub fn train(study: Study) -> Novel {
    let mut src = study.clone();
    src.depths.clear();
    let sparse = invent::source(src.clone(), "train");
    let echo = invent::source(src, "echo");
    let ops = language();
    let all = (0..ops.len()).collect::<Vec<_>>();
    let mut arms = BTreeMap::new();
    let mut rank = all
        .iter()
        .copied()
        .filter(|&i| !ops[i].jump.is_empty())
        .collect::<Vec<_>>();
    Rng(study.seed ^ (955 << 40)).perm(&mut rank);
    rank.sort_by_key(|&i| ops[i].cost());
    let tier = rank
        .iter()
        .copied()
        .take_while(|&i| ops[i].cost() == ops[rank[0]].cost())
        .collect::<Vec<_>>();
    let fixed = all
        .iter()
        .copied()
        .filter(|&i| ops[i].jump.is_empty())
        .collect::<Vec<_>>();
    let combine = |v: &[usize]| {
        let mut a = [fixed.as_slice(), v].concat();
        a.sort();
        a
    };
    arms.insert("cheap".into(), combine(&tier[..2]));
    arms.insert("tier".into(), combine(&tier));
    let mut sorted = tier.clone();
    sorted.sort();
    for (k, &i) in sorted.iter().enumerate() {
        for &j in &sorted[k + 1..] {
            arms.insert(format!("pair_{i}_{j}"), combine(&[i, j]));
        }
    }
    arms.insert("scratch".into(), all);
    arms.insert("library".into(), sparse.library["library"].clone());
    arms.insert("echo_supervised".into(), echo.library["library"].clone());
    let mut effects = BTreeMap::new();
    let mut cfg = |kind, x| {
        let result = blind(kind, x, &ops, &rank, study.bound, &mut arms);
        effects.insert(kind.to_string(), result);
    };
    let collect = |kind: &str| {
        sparse
            .sources
            .iter()
            .flat_map(|s| scenes(&s.scene, study.source_n, s.stream, kind))
            .collect::<Vec<_>>()
    };
    cfg("sparse", collect("train"));
    cfg("echo", collect("echo"));
    let mut doubled = collect("train");
    for (i, x) in doubled.iter_mut().enumerate() {
        x.start = x.start * 2 + i % 2;
        x.seq.text = x.seq.text.iter().flat_map(|&v| [v, v]).collect()
    }
    cfg("double", doubled);
    cfg(
        "uncorrelated",
        unordered(study.seed ^ (812 << 40), 8, study.source_n * study.sources),
    );
    let target = study
        .depths
        .iter()
        .map(|&h| {
            let stream = study.seed ^ ((854 + h as u64) << 40);
            let layout = Scene::make(stream ^ (507 << 40), h);
            invent::learn(&study, layout, stream, &ops, &arms, &study.counts)
        })
        .collect();
    Novel {
        study,
        sparse,
        echo,
        arms,
        effects,
        target,
    }
}
pub fn test(x: Novel) -> serde_json::Value {
    let data = invent::ResultSet {
        spec: x.study,
        ops: x.sparse.ops.clone(),
        targets: x.target,
        library: x.sparse.library.clone(),
        sources: vec![],
        pruning: vec![],
        prune_us: 0,
    };
    json!({"sparse":invent::test(x.sparse),"echo":invent::test(x.echo),"target":invent::test(data)})
}
