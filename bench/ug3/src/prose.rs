use crate::{cover::*, graph::*, readout::*, stream::*, Rng};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::time::Instant;
#[derive(Serialize, Deserialize)]
pub struct Slice {
    pub book: String,
    pub start: usize,
    pub n: usize,
}
#[derive(Serialize, Deserialize)]
pub struct Spec {
    sample: Slice,
    tests: Vec<Slice>,
    width: usize,
    chunk: usize,
    seed: u64,
    arm: String,
    limit: Limits,
}
#[derive(Serialize, Deserialize)]
pub struct Model {
    s: Spec,
    lex: Lex,
    fit: List,
    load_us: u128,
    training: Counts,
}
pub fn book(x: &Slice, w: usize, lex: &mut Lex) -> Vec<Case> {
    assert!(matches!(
        x.book.as_str(),
        "frankenstein" | "pride_and_prejudice" | "moby_dick"
    ));
    let file = std::fs::read_to_string(format!("corpus/{}.txt", x.book)).unwrap();
    let text = file
        .split_once("*** START OF THE PROJECT GUTENBERG")
        .unwrap()
        .1
        .split_once('\n')
        .unwrap()
        .1
        .split_once("*** END OF THE PROJECT GUTENBERG")
        .unwrap()
        .0;
    assert!(x.start >= w);
    let ids = text
        .split(|c: char| !c.is_alphabetic())
        .filter(|s| !s.is_empty())
        .skip(x.start - w)
        .take(x.n + w)
        .map(|s| lex.id(&s.to_lowercase()))
        .collect::<Map>();
    assert_eq!(ids.len(), w + x.n);
    ids.windows(w + 1)
        .map(|v| row(v[..w].to_vec(), v[w], 0))
        .collect()
}
#[derive(Default, Serialize, Deserialize)]
struct Counts {
    pub n: usize,
    hits: usize,
    local: usize,
    local_hits: usize,
    null: usize,
    nodes: u64,
    edges: u64,
    us: u128,
    words: Map,
    picks: Map,
}
fn score(rows: &[Case], rules: &[Rule], chunk: usize) -> Counts {
    let mut z = Counts::default();
    for batch in rows.chunks(chunk) {
        let y = apply(batch, rules);
        z.hits += y.exact;
        z.local += y.local;
        z.null += y.null;
        z.us += y.us;
        z.n += batch.len();
        z.nodes = y.nodes;
        z.edges = y.edges;
        for (i, &j) in y.picks.iter().enumerate() {
            if j > 0 && j != u32::MAX {
                assert_eq!(y.words[i], batch[i].obs.graph.values[j as usize - 1]);
                z.local_hits += usize::from(y.words[i] == batch[i].obs.answer)
            }
        }
        z.words.extend(y.words);
        z.picks.extend(y.picks)
    }
    z
}
pub fn train(s: Spec) -> Model {
    let t = Instant::now();
    let mut lex = Lex::default();
    let mut rows = book(&s.sample, s.width, &mut lex);
    if s.arm == "shuffled" {
        let mut v = rows.iter().map(|c| c.obs.answer).collect::<Map>();
        Rng(s.seed).perm(&mut v);
        for (c, w) in rows.iter_mut().zip(v) {
            c.obs.answer = w
        }
    }
    let axes = if s.arm == "order" {
        vec![0, 1]
    } else {
        vec![0, 1, 2, 3]
    };
    let b = Batch::new(rows.iter().map(|x| &x.obs));
    let load_us = t.elapsed().as_micros();
    let fit = induce(&b, &axes, s.limit);
    drop(b);
    let training = score(&rows, &fit.rules, s.chunk);
    assert_eq!(fit.hits, training.hits);
    assert_eq!(fit.n, training.n);
    assert_eq!(fit.valid + training.null, fit.n);
    Model {
        s,
        lex,
        fit,
        load_us,
        training,
    }
}
pub fn test(m: Model) -> serde_json::Value {
    let s = &m.s;
    let mut lex = Lex::default();
    let train = book(&s.sample, s.width, &mut lex);
    assert_eq!(lex.words, m.lex.words);
    let prior = Base::fit(&train, 4, false);
    let mut results = vec![];
    for x in &s.tests {
        let mut vocab = lex.clone();
        let mut rows = book(x, s.width, &mut vocab);
        let baselines = prior.scores(&rows);
        let original = score(&rows, &m.fit.rules, s.chunk);
        let default = score(&rows, &m.fit.rules[..m.fit.rules.len().min(1)], s.chunk);
        let target = rows.iter().map(|c| c.obs.answer).collect::<Map>();
        let mut examples = vec![];
        for ((r, &p), &q) in rows.iter().zip(&original.picks).zip(&original.words) {
            if p != 0 && p != u32::MAX && examples.len() < 3 {
                examples.push(json!({"x":vocab.render(&r.obs.graph.values),"gold":vocab.name(r.obs.answer),"prediction":vocab.name(q),"position":p}))
            }
        }
        for c in &mut rows {
            c.obs.graph.arcs[2].fill(0);
            c.obs.graph.arcs[3].fill(0)
        }
        let cut = score(&rows, &m.fit.rules, s.chunk);
        let changed = original
            .words
            .iter()
            .zip(&cut.words)
            .filter(|(a, b)| a != b)
            .count();
        let rescued = target
            .iter()
            .zip(&original.words)
            .zip(&cut.words)
            .filter(|((a, b), c)| a == b && a != c)
            .count();
        let harmed = target
            .iter()
            .zip(&original.words)
            .zip(&cut.words)
            .filter(|((a, b), c)| a != b && a == c)
            .count();
        results.push(json!({"book":x.book,"target":target,"original":original,"cut":cut,"default":default.hits,"baselines":baselines,
   "changed":changed,"gained_by_equal":rescued,"lost_by_equal":harmed,"examples":examples}))
    }
    json!({"results":results})
}
