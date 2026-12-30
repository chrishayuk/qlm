//! Induction on observed continuations only, followed by frozen transfer.
use crate::{
    books::*,
    chain_data::*,
    data::*,
    invent::{self, Study},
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
pub struct Config {
    learn: Slice,
    tests: Vec<Slice>,
    width: usize,
    batch: usize,
    prefixes: Vec<usize>,
    seed: u64,
    targets: usize,
    control: Study,
}
#[derive(Serialize, Deserialize, Default, Clone)]
pub struct Proposal {
    pub word: Vec<usize>,
    cost: usize,
    hits: usize,
    off: usize,
    emits: usize,
    parts: Vec<usize>,
}
#[derive(Serialize, Deserialize)]
pub struct Ranking {
    prior: u32,
    prior_count: usize,
    side: bool,
    n: usize,
    pool: Vec<Proposal>,
    winners: BTreeMap<String, usize>,
    us: u128,
    basis_us: u128,
}
#[derive(Serialize, Deserialize)]
pub struct Bridge {
    s: Config,
    lex: Vocab,
    ops: Vec<Code>,
    ranking: Vec<Ranking>,
    library: BTreeMap<String, Vec<usize>>,
    transfer: Vec<Vec<invent::Set>>,
}
pub fn programs(ops: &[Code]) -> Vec<Proposal> {
    let left = ops.iter().position(|c| *c == Code::straight("L")).unwrap();
    let right = ops.iter().position(|c| *c == Code::straight("R")).unwrap();
    let shift = |d: i8| vec![if d < 0 { left } else { right }; d.unsigned_abs() as usize];
    let mut all = BTreeSet::new();
    for d in -4..=4 {
        all.insert(shift(d));
    }
    for (i, c) in ops.iter().enumerate() {
        if c.jump.is_empty() {
            continue;
        }
        for a in -2..=2 {
            for b in -2..=2 {
                all.insert([shift(a), vec![i], shift(b)].concat());
            }
        }
    }
    let mut out = all
        .into_iter()
        .map(|word| {
            let cost = word.iter().map(|&i| ops[i].cost()).sum();
            Proposal {
                word,
                cost,
                ..Default::default()
            }
        })
        .collect::<Vec<_>>();
    out.sort_by_key(|p| p.cost);
    out
}
pub fn chunk(b: &Book, right: bool, start: usize, n: usize) -> Vec<Example> {
    (start..start + n)
        .map(|i| {
            let w = b.width;
            let text = if right { b.x(i + w + 1) } else { b.x(i) };
            Example {
                start: if right { 0 } else { w - 1 },
                seq: Trial {
                    text: text.to_vec(),
                    goal: b.labels()[i],
                    referent: 0,
                    other: 0,
                    trail: vec![],
                    revoke: 0,
                    sham: 0,
                },
            }
        })
        .collect()
}
fn corpus(spec: &Slice, w: usize, vocab: &mut Vocab) -> Book {
    let mut size = spec.clone();
    size.n += w;
    Book::read(&size, w, vocab)
}
fn rank(b: &Book, right: bool, s: &Config, ops: &[Code]) -> Vec<Ranking> {
    let start = Instant::now();
    let n = s.learn.n;
    let mut out = vec![];
    let mut shuffled = b.labels()[..n].to_vec();
    Rng(s.seed).perm(&mut shuffled);
    let mut candidates = programs(ops);
    let ids = (0..ops.len()).collect::<Vec<_>>();
    let prior = mode(&b.labels()[..n]);
    let mut basis_us = 0;
    let mut begin = 0;
    for &k in &s.prefixes {
        assert!(k <= n && begin < k);
        for c in &mut candidates {
            c.parts.push(0)
        }
        for i in (begin..k).step_by(s.batch) {
            let len = (k - i).min(s.batch);
            let xs = chunk(b, right, i, len);
            let ix = Index::compile(&xs, ops, &ids, s.width);
            basis_us += ix.us;
            for c in &mut candidates {
                let maps = c.word.iter().map(|id| &ix.maps[id]).collect::<Vec<_>>();
                for (j, &q) in ix.q.iter().enumerate() {
                    let end = maps.iter().fold(q, |p, v| v[p] as usize);
                    let output = if end == 0 {
                        prior
                    } else {
                        ix.data.data()[end][2]
                    };
                    let hit = usize::from(output == ix.labels[j]);
                    c.hits += hit;
                    c.emits += usize::from(end != 0);
                    *c.parts.last_mut().unwrap() += hit;
                    c.off += usize::from(output == shuffled[i + j])
                }
            }
        }
        let count = b.labels()[..k].iter().filter(|&&x| x == prior).count();
        let mut winners = BTreeMap::new();
        for name in ["raw", "penalty", "shuffled", "stable", "fixed"] {
            let mut best = if name == "shuffled" {
                shuffled[..k].iter().filter(|&&x| x == prior).count()
            } else {
                count
            };
            let mut idx = candidates.len();
            for (i, c) in candidates.iter().enumerate() {
                if name == "fixed" && c.word.iter().any(|&id| !ops[id].jump.is_empty()) {
                    continue;
                }
                if name == "stable" {
                    let mut pos = 0;
                    let wins = c
                        .parts
                        .iter()
                        .enumerate()
                        .filter(|&(j, a)| {
                            let stop = s.prefixes[j];
                            let baseline = b.labels()[pos..stop]
                                .iter()
                                .filter(|&&x| x == prior)
                                .count();
                            pos = stop;
                            *a > baseline
                        })
                        .count();
                    if wins < c.parts.len() {
                        continue;
                    }
                }
                let score = match name {
                    "penalty" => c.hits.saturating_sub(2 * c.cost),
                    "shuffled" => c.off,
                    _ => c.hits,
                };
                if score > best {
                    idx = i;
                    best = score
                }
            }
            winners.insert(name.into(), idx);
        }
        out.push(Ranking {
            side: right,
            n: k,
            prior,
            prior_count: count,
            pool: candidates.clone(),
            winners,
            us: start.elapsed().as_micros(),
            basis_us,
        });
        begin = k;
    }
    out
}
fn evaluate_words(
    b: &Book,
    r: &Ranking,
    n: usize,
    batch: usize,
    ops: &[Code],
) -> serde_json::Value {
    let t = Instant::now();
    let mut cache = BTreeMap::new();
    let mut row = BTreeMap::new();
    for (name, &idx) in &r.winners {
        let entry=cache.entry(idx).or_insert_with(||{
            let mut hits=0;let mut won=0;let mut lost=0;let mut emitted=0;
            for start in (0..n).step_by(batch){
                let items=chunk(b,r.side,start,(n-start).min(batch));
                let refs=if let Some(c)=r.pool.get(idx){execute(&items,ops,Some(&c.word),b.width,false).selected}else{vec![0;items.len()]};
                for (x,&j) in items.iter().zip(&refs){
                    let y=if j>0{emitted+=1;x.seq.text[j-1]}else{r.prior};
                    let ok=y==x.seq.goal;
                    hits+=usize::from(ok);won+=usize::from(ok&&y!=r.prior);
                    lost+=usize::from(!ok&&x.seq.goal==r.prior)
                }
            }
            json!({"hits":hits,"won":won,"lost":lost,"emitted":emitted,"word":r.pool.get(idx).map(|p|&p.word)})
        });
        row.insert(name, entry.clone());
    }
    let prior = b.labels()[..n].iter().filter(|&&x| x == r.prior).count();
    json!({"right":r.side,"n":n,"trained":r.n,"frequency":prior,"programs":row,"us":t.elapsed().as_micros()})
}
pub fn train(s: Config) -> Bridge {
    let ops = language();
    let mut lex = Vocab::new();
    let b = corpus(&s.learn, s.width, &mut lex);
    let mut ranking = vec![];
    for right in [false, true] {
        ranking.extend(rank(&b, right, &s, &ops));
    }
    let all = (0..ops.len()).collect::<Vec<_>>();
    let fixed = all
        .iter()
        .copied()
        .filter(|&i| ops[i].jump.is_empty())
        .collect::<Vec<_>>();
    let mut library = BTreeMap::new();
    for name in ["raw", "left", "shuffled", "penalty", "stable"] {
        let mut ids = fixed.clone();
        for r in ranking.iter().filter(|r| r.n == s.learn.n) {
            if name == "left" && r.side {
                continue;
            }
            let j = r.winners[if name == "left" { "raw" } else { name }];
            if let Some(p) = r.pool.get(j) {
                ids.extend(&p.word)
            }
        }
        ids.sort();
        ids.dedup();
        library.insert(
            if name == "raw" {
                "library".to_string()
            } else {
                name.to_string()
            },
            ids,
        );
    }
    for r in ranking.iter().filter(|r| r.n == s.learn.n) {
        let z = evaluate_words(&b, r, s.learn.n, s.batch, &ops);
        for (name, &idx) in &r.winners {
            let expected = r.pool.get(idx).map_or(r.prior_count, |p| p.hits);
            assert_eq!(z["programs"][name]["hits"], expected)
        }
    }
    library.insert("straight".into(), fixed.clone());
    library.insert("scratch".into(), all.clone());
    let mut transfer = vec![];
    for i in 0..s.targets {
        let seed = s.control.seed + i as u64;
        let mut arms = library.clone();
        let mut random = all
            .iter()
            .copied()
            .filter(|&i| !ops[i].jump.is_empty())
            .collect::<Vec<_>>();
        Rng(seed ^ (308 << 40)).perm(&mut random);
        for name in ["random", "cheap"] {
            if name == "cheap" {
                random.sort_by_key(|&j| ops[j].cost())
            }
            let mut ids = fixed.clone();
            ids.extend(&random[..library["library"].len() - fixed.len()]);
            ids.sort();
            arms.insert(name.to_string(), ids);
        }
        let mut sets = vec![];
        for &h in &s.control.depths {
            let stream = seed ^ ((350 + h as u64) << 40);
            let layout = Scene::make(stream ^ (502 << 40), h);
            sets.push(invent::learn(
                &s.control,
                layout,
                stream,
                &ops,
                &arms,
                &s.control.counts,
            ))
        }
        transfer.push(sets)
    }
    Bridge {
        s,
        lex,
        ops,
        ranking,
        library,
        transfer,
    }
}
pub fn test(m: Bridge) -> serde_json::Value {
    let mut words = vec![];
    for test in &m.s.tests {
        let b = corpus(test, m.s.width, &mut m.lex.clone());
        for r in m.ranking.iter().filter(|r| r.n == m.s.learn.n) {
            words
                .push(json!({"book":test.book,"eval":evaluate_words(&b,r,test.n,m.s.batch,&m.ops)}))
        }
    }
    let mut audits = BTreeMap::new();
    for ids in m.library.values() {
        for &i in ids {
            let c = &m.ops[i];
            if c.jump.is_empty() {
                continue;
            }
            audits
                .entry(i)
                .or_insert_with(|| invent::audit(c, m.s.control.max_length, m.s.width));
        }
    }
    let mut panels = vec![];
    for (i, targets) in m.transfer.into_iter().enumerate() {
        let mut spec = m.s.control.clone();
        spec.seed += i as u64;
        let r = invent::ResultSet {
            spec,
            ops: m.ops.clone(),
            library: BTreeMap::from([("union".to_string(), vec![])]),
            sources: vec![],
            targets,
            pruning: vec![],
            prune_us: 0,
        };
        panels.push(invent::test(r))
    }
    json!({"words":words,"audits":audits,"panels":panels})
}
