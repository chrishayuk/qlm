//! Paired generator. Every input contains both interpretations regardless of
//! which terminal feedback will be exposed. Only the labels can separate them.
use crate::{
    chain_data::*,
    data::*,
    invent::{self, Study},
    micro::*,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
fn pair(shape: &Scene, n: usize, seed: u64, rate: usize) -> [Vec<Example>; 2] {
    let mut rng = Rng(seed);
    let mut output = [vec![], vec![]];
    let place = |j| shape.order.iter().position(|&i| i == j).unwrap();
    for _ in 0..n {
        let width = 28 + 2 * rng.pick(2);
        let mut seen = BTreeSet::new();
        let mut text = (0..width * shape.order.len())
            .map(|_| loop {
                let v = 1 + rng.pick(1_000_000_000) as u32;
                if seen.insert(v) {
                    break v;
                }
            })
            .collect::<Vec<_>>();
        let anchor = place(0) * width + 4 + rng.pick(width - 8);
        let mut here = [anchor; 2];
        let mut trails = [vec![], vec![]];
        for (stage, &delta) in shape.offsets.iter().enumerate() {
            let forward = place(stage) < place(stage + 1);
            let start = place(stage + 1) * width;
            let band = width / 2;
            let mut lanes = [0usize, 1usize];
            rng.perm(&mut lanes);
            let mut dest = [0; 2];
            for j in 0..2 {
                if j == 1 && here[0] == here[1] {
                    break;
                }
                let at = here[j];
                let symbol = text[at];
                let origin = start + lanes[j] * band;
                let locate = |u: usize, same: bool| {
                    let x = if forward {
                        origin + u
                    } else {
                        origin + band - 1 - u
                    };
                    x + usize::from(((x % 2) == (at % 2)) != same)
                };
                let mut far = locate(8 + rng.pick(3), true);
                if far >= origin + band - 2 {
                    far -= 2
                }
                if far < origin + 2 {
                    far += 2
                }
                let mut near = locate(2 + rng.pick(2), false);
                if near >= origin + band - 2 {
                    near -= 2
                }
                if near < origin + 2 {
                    near += 2
                }
                assert_eq!(far % 2, at % 2);
                assert_ne!(near % 2, at % 2);
                assert!((far > near) == forward && near.abs_diff(far) > 2);
                text[far] = symbol;
                let active = rng.pick(100) < rate;
                if active {
                    text[near] = symbol
                }
                dest[j] = if active && j == 0 { near } else { far };
                if here[0] == here[1] {
                    dest[1] = far
                }
            }
            for j in 0..2 {
                trails[j].push(dest[j]);
                here[j] = dest[j].checked_add_signed(delta as isize).unwrap();
                assert_eq!(here[j] / width, place(stage + 1))
            }
        }
        for j in 0..2 {
            let goal = text[here[j]];
            assert_eq!(text.iter().filter(|&&t| t == goal).count(), 1);
            let mut i = anchor;
            for (&pos, &delta) in trails[j].iter().zip(&shape.offsets) {
                let d = if pos < i { -1 } else { 1 };
                let hit = (1..text.len())
                    .map_while(|k| i.checked_add_signed(d * (k as isize) * (j as isize + 1)))
                    .find(|&v| text.get(v) == Some(&text[i]));
                assert_eq!(hit, Some(pos));
                i = pos.checked_add_signed(delta as isize).unwrap();
            }
            assert_eq!(i, here[j]);
            output[j].push(Example {
                start: anchor,
                seq: Trial {
                    text: text.clone(),
                    goal,
                    referent: here[j],
                    trail: trails[j].clone(),
                    other: 0,
                    revoke: 0,
                    sham: 0,
                },
            })
        }
    }
    for (a, b) in output[0].iter().zip(&output[1]) {
        assert_eq!(a.start, b.start);
        assert_eq!(a.seq.text, b.seq.text)
    }
    output
}
#[derive(Serialize, Deserialize)]
pub struct Config {
    #[serde(flatten)]
    study: Study,
    silent: bool,
}
#[derive(Serialize, Deserialize)]
pub struct Paired {
    silent: bool,
    cfg: Study,
    sources: [invent::ResultSet; 2],
    targets: Vec<invent::Set>,
    arms: Vec<BTreeMap<String, Vec<usize>>>,
    distinct: usize,
}
pub fn train(Config { study: cfg, silent }: Config) -> Paired {
    let ops = language();
    let mut src = cfg.clone();
    src.depths.clear();
    let sources = [0, 1].map(|k| {
        invent::source_with(src.clone(), |shape, n, seed| {
            let mut rows = pair(shape, n, seed, 55);
            std::mem::take(&mut rows[k])
        })
    });
    let mut distinct = 0;
    for s in &sources[0].sources {
        let [x, y] = pair(&s.scene, cfg.source_n, s.stream, 55);
        distinct += x
            .iter()
            .zip(&y)
            .filter(|(a, b)| a.seq.goal != b.seq.goal)
            .count()
    }
    let ids = (0..ops.len()).collect::<Vec<_>>();
    let fixed = ids
        .iter()
        .copied()
        .filter(|&i| ops[i].jump.is_empty())
        .collect::<Vec<_>>();
    let cheapest = ops
        .iter()
        .filter(|e| !e.jump.is_empty())
        .map(|c| c.cost())
        .min()
        .unwrap();
    let tier = ids
        .iter()
        .copied()
        .filter(|&i| ops[i].cost() <= cheapest)
        .collect::<Vec<_>>();
    let strata = ids
        .iter()
        .copied()
        .filter(|&i| {
            ops[i].cost()
                == ops
                    .iter()
                    .filter(|c| c.jump.len() == ops[i].jump.len())
                    .map(|c| c.cost())
                    .min()
                    .unwrap()
        })
        .collect::<Vec<_>>();
    let union = sources
        .iter()
        .flat_map(|s| s.library["library"].iter().copied())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let stream = cfg.seed ^ (1550 << 40);
    let mut scene = Scene::make(stream ^ (2500 << 40), 4);
    for v in &mut scene.offsets {
        *v = v.signum()
    }
    let mut xs = pair(
        &scene,
        *cfg.counts.last().unwrap(),
        stream,
        if silent { 0 } else { 55 },
    );
    if silent {
        assert!(xs[0]
            .iter()
            .zip(&xs[1])
            .all(|(a, b)| a.seq.goal == b.seq.goal));
    }
    let mut targets = vec![];
    let mut arms = vec![];
    for k in [0, 1] {
        let mut modes = BTreeMap::new();
        for (name, allowed) in [
            ("library", &sources[k].library["library"]),
            ("swapped", &sources[1 - k].library["library"]),
            ("union", &union),
            ("tier", &tier),
            ("strata", &strata),
            ("scratch", &ids),
            ("straight", &fixed),
        ] {
            modes.insert(name.to_string(), allowed.clone());
        }
        let fitted = invent::learn_observed(
            &cfg,
            scene.clone(),
            stream,
            &ops,
            &modes,
            &cfg.counts,
            std::mem::take(&mut xs[k]),
        );
        targets.push(fitted);
        arms.push(modes)
    }
    Paired {
        silent,
        cfg,
        sources,
        targets,
        arms,
        distinct,
    }
}
pub fn test(m: Paired) -> serde_json::Value {
    let ops = language();
    let s = &m.cfg;
    let mut results = vec![];
    for (name, salt, rate) in [
        ("standard", 1570u64, 55usize),
        ("absent", 1571, 0),
        ("frequent", 1572, 100),
    ] {
        let cases = pair(&m.targets[0].scene, s.examples, s.seed ^ (salt << 40), rate);
        let diff = cases[0]
            .iter()
            .zip(&cases[1])
            .filter(|(a, b)| a.seq.goal != b.seq.goal)
            .count();
        for (k, obs) in cases.iter().enumerate() {
            let mut cache = BTreeMap::new();
            let mut rows = vec![];
            for (arm, fits) in &m.targets[k].fits {
                for (&n, f) in s.counts.iter().zip(fits) {
                    let z = cache.entry(f.program.clone()).or_insert_with(|| {
                        execute(obs, &ops, f.program.as_deref(), s.bound, name == "standard")
                    });
                    rows.push(json!({"name":arm,"n":n,"out":z}))
                }
            }
            results.push(json!({"regime":name,"condition":k,"different":diff,"rows":rows}))
        }
    }
    let mut calibration = vec![];
    for (k, data) in m.sources.iter().enumerate() {
        for source in &data.sources {
            let both = pair(&source.scene, s.examples, source.stream ^ (1961 << 40), 55);
            let f = &source.fits["library"][0];
            let a = execute(&both[k], &ops, f.program.as_deref(), s.bound, false);
            calibration.push(json!({"k":k,"out":a}))
        }
    }
    json!({"seed":s.seed,"results":results,"source_test":calibration})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn identical_inputs_change_only_feedback() {
        for seed in 0..48 {
            let mut scene = Scene::make(seed, 4);
            for delta in &mut scene.offsets {
                *delta = delta.signum();
            }
            for rate in [0, 100] {
                let [a, b] = pair(&scene, 12, seed + 900, rate);
                for (x, y) in a.iter().zip(b) {
                    assert_eq!(x.start, y.start);
                    assert_eq!(x.seq.text, y.seq.text);
                    assert_eq!(x.seq.goal == y.seq.goal, rate == 0);
                    assert_eq!(x.seq.trail == y.seq.trail, rate == 0);
                }
            }
        }
    }
}
