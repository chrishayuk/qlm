use crate::{
    chain_data::*,
    data::{Rng, Trial},
    graph::*,
    micro::*,
    program::*,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
#[derive(Clone, Serialize, Deserialize)]
pub struct Study {
    pub seed: u64,
    pub depths: Vec<usize>,
    pub counts: Vec<usize>,
    pub examples: usize,
    pub limit: usize,
    pub steps: usize,
    pub bound: usize,
    pub sources: usize,
    pub source_n: usize,
    pub regimes: Vec<String>,
    pub max_length: usize,
}
#[derive(Serialize, Deserialize)]
pub struct Set {
    pub scene: Scene,
    pub stream: u64,
    pub costs: Vec<u128>,
    pub fits: BTreeMap<String, Vec<Fit>>,
    pub index: Vec<(u64, u64, u128)>,
    pub sizes: Vec<usize>,
}
#[derive(Serialize, Deserialize)]
pub struct ResultSet {
    pub spec: Study,
    pub ops: Vec<Code>,
    pub library: BTreeMap<String, Vec<usize>>,
    pub sources: Vec<Set>,
    pub targets: Vec<Set>,
    pub pruning: Vec<(usize, Vec<Fit>, bool)>,
    pub prune_us: u128,
}
pub fn learn(
    spec: &Study,
    shape: Scene,
    stream: u64,
    ops: &[Code],
    arms: &BTreeMap<String, Vec<usize>>,
    counts: &[usize],
) -> Set {
    let xs = scenes(&shape, *counts.last().unwrap(), stream, "train");
    learn_observed(spec, shape, stream, ops, arms, counts, xs)
}
pub fn learn_observed(
    spec: &Study,
    shape: Scene,
    stream: u64,
    ops: &[Code],
    arms: &BTreeMap<String, Vec<usize>>,
    counts: &[usize],
    xs: Vec<Example>,
) -> Set {
    let ids = (0..ops.len()).collect::<Vec<_>>();
    let full = Index::compile(&xs, ops, &ids, spec.bound);
    let mut out = Set {
        scene: shape,
        stream,
        costs: vec![],
        fits: BTreeMap::new(),
        index: vec![(full.nodes, full.edges, full.us)],
        sizes: counts.to_vec(),
    };
    let mut verified = BTreeMap::new();
    for (name, allow) in arms {
        let limited = if name == "library" || name == "union" {
            let ix = Index::compile(&xs, ops, allow, spec.bound);
            out.index.push((ix.nodes, ix.edges, ix.us));
            Some(ix)
        } else {
            None
        };
        let ix = limited.as_ref().unwrap_or(&full);
        let mut fits = vec![];
        let weights = ops
            .iter()
            .map(|c| {
                if name == "unit" || name == "unit_source" {
                    1
                } else {
                    c.cost()
                }
            })
            .collect::<Vec<_>>();
        for &n in counts {
            let f = ix.solve(
                n,
                allow,
                if name == "wide_budget" {
                    spec.limit * 20
                } else {
                    spec.limit
                },
                spec.steps,
                &weights,
            );
            if let Some(prog) = &f.program {
                let verdict = verified.entry(prog.clone()).or_insert_with(|| {
                    let z = execute(&xs, ops, Some(prog), spec.bound, false);
                    out.costs.push(z.us);
                    z
                });
                for (x, &picked) in xs[..n].iter().zip(&verdict.selected) {
                    assert!(picked > 0 && x.seq.text[picked - 1] == x.seq.goal)
                }
            }
            fits.push(f)
        }
        out.fits.insert(name.clone(), fits);
    }
    out
}
pub fn train(spec: Study) -> ResultSet {
    source(spec, "train")
}
pub fn source(spec: Study, kind: &str) -> ResultSet {
    source_with(spec, |s, n, r| scenes(s, n, r, kind))
}
pub fn source_with(
    spec: Study,
    generate: impl Fn(&Scene, usize, u64) -> Vec<Example>,
) -> ResultSet {
    let ops = language();
    let all = (0..ops.len()).collect::<Vec<_>>();
    let fixed = all
        .iter()
        .copied()
        .filter(|&i| ops[i].jump.is_empty())
        .collect::<Vec<_>>();
    let mut library = BTreeMap::from([("scratch".into(), all.clone())]);
    library.insert("unit".into(), all.clone());
    let mut flat = BTreeSet::new();
    let mut learnt = BTreeSet::new();
    let mut first = vec![];
    let mut sources = vec![];
    for i in 0..spec.sources {
        let stream = spec.seed ^ ((i as u64 + 1) << 40);
        let scene = Scene {
            order: if i % 2 == 0 { vec![1, 0] } else { vec![0, 1] },
            offsets: vec![[-1, 1, 2, -2][i % 4]],
        };
        let xs = generate(&scene, spec.source_n, stream);
        let data = learn_observed(&spec, scene, stream, &ops, &library, &[spec.source_n], xs);
        if let Some(prog) = &data.fits["scratch"][0].program {
            learnt.extend(prog.iter().copied().filter(|&u| !ops[u].jump.is_empty()))
        }
        if let Some(prog) = &data.fits["unit"][0].program {
            flat.extend(prog.iter().copied().filter(|&u| !ops[u].jump.is_empty()))
        }
        if i == 0 {
            first = learnt.iter().copied().collect()
        }
        sources.push(data)
    }
    let add = |mut v: Vec<usize>| {
        v.extend(fixed.iter().copied());
        v.sort();
        v
    };
    let timer = std::time::Instant::now();
    let weights = ops.iter().map(|c| c.cost()).collect::<Vec<_>>();
    let union = add(learnt.iter().copied().collect());
    let train = sources
        .iter()
        .map(|s| generate(&s.scene, spec.source_n, s.stream))
        .collect::<Vec<_>>();
    let indices = train
        .iter()
        .map(|xs| Index::compile(xs, &ops, &union, spec.bound))
        .collect::<Vec<_>>();
    let mut pruning = vec![];
    for i in learnt.clone().into_iter().rev() {
        let reduced = add(learnt.iter().copied().filter(|&j| j != i).collect());
        let fits = indices
            .iter()
            .map(|ix| ix.solve(spec.source_n, &reduced, spec.limit, spec.steps, &weights))
            .collect::<Vec<_>>();
        let accepted = fits.iter().all(|f| f.program.is_some());
        if accepted {
            learnt.remove(&i);
        }
        pruning.push((i, fits, accepted))
    }
    let final_ops = add(learnt.iter().copied().collect());
    for ((s, ix), xs) in sources.iter_mut().zip(&indices).zip(&train) {
        let f = ix.solve(spec.source_n, &final_ops, spec.limit, spec.steps, &weights);
        let z = execute(xs, &ops, f.program.as_deref(), spec.bound, false);
        if f.program.is_some() {
            assert_eq!(z.correct, spec.source_n)
        }
        s.fits.insert("library".into(), vec![f]);
    }
    let prune_us = timer.elapsed().as_micros();
    library.insert("union".into(), union);
    let mut random = all
        .iter()
        .copied()
        .filter(|&i| !ops[i].jump.is_empty())
        .collect::<Vec<_>>();
    Rng(spec.seed ^ (255 << 40)).perm(&mut random);
    let mut cheap = random.clone();
    cheap.sort_by_key(|&i| ops[i].cost());
    cheap.truncate(learnt.len());
    library.insert("cheap".into(), add(cheap));
    library.insert("unit_source".into(), add(flat.into_iter().collect()));
    random.truncate(learnt.len());
    library.insert("subset".into(), add(random));
    library.insert("first".into(), add(first));
    library.insert("library".into(), add(learnt.into_iter().collect()));
    library.insert("straight".into(), fixed);
    library.insert("wide_budget".into(), all);
    let targets = spec
        .depths
        .iter()
        .map(|&h| {
            let stream = spec.seed ^ ((h as u64 + 32) << 40);
            let scene = Scene::make(stream ^ (4096 << 40), h);
            learn(&spec, scene, stream, &ops, &library, &spec.counts)
        })
        .collect();
    ResultSet {
        spec,
        ops,
        library,
        sources,
        targets,
        pruning,
        prune_us,
    }
}
// Independent assessment only. Enumerate each restricted-growth string exactly once.
fn patterns(v: &mut Vec<Trial>, prefix: &mut Vec<u32>, max: u32, length: usize) {
    if prefix.len() >= length {
        return;
    }
    for i in 1..=max + 1 {
        prefix.push(i);
        v.push(Trial {
            text: prefix.clone(),
            goal: 0,
            referent: 0,
            trail: vec![],
            other: 0,
            revoke: 0,
            sham: 0,
        });
        patterns(v, prefix, max.max(i), length);
        prefix.pop();
    }
}
pub fn audit(c: &Code, len: usize, bound: usize) -> [usize; 4] {
    assert!(len <= 8);
    let mut xs = vec![];
    patterns(&mut xs, &mut vec![], 0, len);
    let mut scores = [xs.len(), 0, 0, 0];
    let (data, _, _) = Trial::assemble(&xs);
    let mut p = Plan::default();
    let dest = lower(&mut p, c, bound).output;
    p.run(data, bound, |_, session| {
        let output = session.value(0, dest).unwrap().map();
        let mut start = 1;
        for x in xs {
            let a = &x.text;
            for t in 0..a.len() {
                let l = (0..t).rev().find(|&j| a[j] == a[t]);
                let r = (t + 1..a.len()).find(|&j| a[j] == a[t]);
                scores[1] += 1;
                for (k, truth) in [l, r].iter().enumerate() {
                    scores[2 + k] +=
                        usize::from(output[start + t] as usize == truth.map_or(0, |j| j + start))
                }
            }
            start += a.len()
        }
    });
    scores
}
pub fn test(r: ResultSet) -> serde_json::Value {
    let s = &r.spec;
    let dictionary = r.library["union"]
        .iter()
        .filter(|&&i| !r.ops[i].jump.is_empty())
        .map(|&i| (i, audit(&r.ops[i], s.max_length, s.bound)))
        .collect::<BTreeMap<_, _>>();
    let mut panels = vec![];
    for (k, sets) in [&r.sources, &r.targets].iter().enumerate() {
        for set in *sets {
            for (j, kind) in s.regimes.iter().enumerate() {
                let xs = scenes(
                    &set.scene,
                    s.examples,
                    set.stream ^ ((1000 + j as u64) << 40),
                    kind,
                );
                let mut table = BTreeMap::new();
                let mut scores = vec![];
                let mut entries = vec![];
                for (name, arm) in &set.fits {
                    for (&n, fit) in set.sizes.iter().zip(arm) {
                        let idx = table.entry(fit.program.clone()).or_insert_with(|| {
                            let z = execute(
                                &xs,
                                &r.ops,
                                fit.program.as_deref(),
                                s.bound,
                                kind == "long",
                            );
                            let i = scores.len();
                            scores.push(z);
                            i
                        });
                        entries.push((name, n, *idx))
                    }
                }
                panels.push(json!({"source":k==0,"stream":set.stream,"depth":set.scene.offsets.len(),"kind":kind,"entries":entries,"scores":scores}))
            }
        }
    }
    json!({"seed":s.seed,"dictionary":dictionary,"panels":panels})
}
