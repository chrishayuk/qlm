//! SPIKE (step 1 of the reuse read, 21 December 2026): how much a read over the story's own earlier words adds to a
//! frozen base. Evidence only: its weights are never loaded into a checkpoint.
//!
//! The base row comes from the live composed session before each push. The features come from the document's token
//! ids in order, not from graph edges, so this is also the read's sequence-only control.
//!
//! p(w) is proportional to base(w) · exp(θ · f(w)) for each distinct earlier word w, and to base(w) otherwise. The
//! loss is convex in θ, the only parameters. No gradient reaches the base.
use super::native::{minimize, Estimate, Limits, Refusal};
use crate::{ComposedSession, Composition, Model, Policy};
use rayon::prelude::*;
use std::collections::BTreeMap;

pub const FEATURES: [&str; 23] = [
    "used",
    "same_sentence",
    "gap_1",
    "gap_2",
    "gap_3_4",
    "uses_2",
    "uses_3_4",
    "uses_5_up",
    "link_1",
    "link_2",
    "link_3",
    "link_share",
    "rarity",
    "rarity_squared",
    "rarity_same_sentence",
    "rarity_gap_1",
    "base_logp",
    "base_logp_same_sentence",
    "log_distance",
    "last_word",
    "previous_word",
    "rarity_link_1",
    "sentence_start",
];
pub const K: usize = FEATURES.len();

pub struct Candidate {
    pub word: u32,
    pub base: f64,
    pub f: [f64; K],
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub enum Kind {
    /// Used only in earlier sentences.
    Earlier,
    /// Used already in this sentence.
    Here,
    First,
    End,
}

pub struct Position {
    pub document: usize,
    pub kind: Kind,
    /// The base's probability of the target.
    pub target: f64,
    pub hit: Option<usize>,
    pub candidates: Vec<Candidate>,
}

fn features(
    ids: &[u32],
    end: u32,
    unknown: Option<u32>,
    rarity: &[f64],
    row: &[f64],
) -> Vec<Candidate> {
    #[derive(Default)]
    struct Use {
        count: usize,
        last: usize,
        sentence: usize,
        links: [usize; 3],
    }
    let mut uses: BTreeMap<u32, Use> = BTreeMap::new();
    let n = ids.len();
    let now = ids.iter().filter(|&&t| t == end).count();
    let mut sentence = 0;
    let mut followed = 0usize;
    for (i, &t) in ids.iter().enumerate() {
        // how many of the words before occurrence i match the words before the pending position
        let depth = (0..3)
            .take_while(|&d| i > d && ids[i - 1 - d] == ids[n - 1 - d])
            .count();
        if depth > 0 {
            followed += 1;
        }
        if t == end {
            sentence += 1;
            continue;
        }
        if Some(t) == unknown {
            continue;
        }
        let u = uses.entry(t).or_default();
        u.count += 1;
        u.last = i;
        u.sentence = sentence;
        for l in &mut u.links[..depth] {
            *l += 1;
        }
    }
    let flag = |b: bool| f64::from(u8::from(b));
    let start = n == 0 || ids[n - 1] == end;
    uses.into_iter()
        .map(|(word, u)| {
            let gap = now - u.sentence;
            let r = rarity[word as usize];
            let base = row[word as usize];
            let (here, one) = (flag(gap == 0), flag(gap == 1));
            let f = [
                1.0,
                here,
                one,
                flag(gap == 2),
                flag((3..=4).contains(&gap)),
                flag(u.count == 2),
                flag((3..=4).contains(&u.count)),
                flag(u.count >= 5),
                flag(u.links[0] > 0),
                flag(u.links[1] > 0),
                flag(u.links[2] > 0),
                if followed > 0 {
                    u.links[0] as f64 / followed as f64
                } else {
                    0.0
                },
                r,
                r * r,
                r * here,
                r * one,
                base / 10.0,
                base / 10.0 * here,
                ((n - u.last) as f64).ln() / 5.0,
                flag(u.last + 1 == n),
                flag(u.last + 2 == n),
                r * flag(u.links[0] > 0),
                flag(start),
            ];
            Candidate {
                word,
                base: base.exp(),
                f,
            }
        })
        .collect()
}

/// Rows of every position of `docs`, in document order.
pub fn observe(
    model: &Model,
    composition: &Composition,
    docs: &[Vec<Vec<u32>>],
    unknown: Option<u32>,
    rarity: &[f64],
) -> Result<Vec<Position>, String> {
    let end = model.end() as u32;
    let rows: Result<Vec<Vec<Position>>, String> = docs
        .par_iter()
        .enumerate()
        .map(|(document, doc)| {
            let size = doc.iter().map(|s| s.len() + 1).sum();
            let mut session: ComposedSession<&Model> =
                composition.session(model, Policy::Threshold, size)?;
            let (mut ids, mut out) = (Vec::with_capacity(size), Vec::with_capacity(size));
            for sentence in doc {
                for t in sentence.iter().copied().chain([end]) {
                    let row = session.next_log_probs()?;
                    let candidates = features(&ids, end, unknown, rarity, &row);
                    let hit = candidates.iter().position(|c| c.word == t);
                    let kind = match hit {
                        _ if t == end => Kind::End,
                        Some(i) if candidates[i].f[1] > 0.0 => Kind::Here,
                        Some(_) => Kind::Earlier,
                        None => Kind::First,
                    };
                    out.push(Position {
                        document,
                        kind,
                        target: row[t as usize],
                        hit,
                        candidates,
                    });
                    session.push_unscored_from(t, qlm_wgraph::Mode::Observed)?;
                    ids.push(t);
                }
            }
            Ok(out)
        })
        .collect();
    Ok(rows?.into_iter().flatten().collect())
}

/// The same positions with each one's features moved to other candidates (a fixed rotation).
pub fn shuffle(rows: &mut [Position]) {
    for p in rows {
        let f: Vec<_> = p.candidates.iter().map(|c| c.f).collect();
        let n = f.len();
        for (i, c) in p.candidates.iter_mut().enumerate() {
            c.f = f[(i + n / 2 + 1) % n];
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The new log-probability of the target, and (with `g`) the loss gradient added to it.
pub fn log_prob(p: &Position, theta: &[f64], g: Option<&mut [f64]>) -> f64 {
    let e: Vec<f64> = p
        .candidates
        .iter()
        .map(|c| c.base * dot(theta, &c.f).exp())
        .collect();
    let rest = 1.0 - p.candidates.iter().map(|c| c.base).sum::<f64>();
    let z = rest.max(0.0) + e.iter().sum::<f64>();
    if let Some(g) = g {
        for (c, e) in p.candidates.iter().zip(&e) {
            for (g, f) in g.iter_mut().zip(&c.f) {
                *g += e / z * f;
            }
        }
        if let Some(h) = p.hit {
            for (g, f) in g.iter_mut().zip(&p.candidates[h].f) {
                *g -= f;
            }
        }
    }
    p.target + p.hit.map_or(0.0, |h| dot(theta, &p.candidates[h].f)) - z.ln()
}

const CHUNK: usize = 2048;

/// Fit θ with a ridge. `keep` names the features that may be used.
pub fn fit(
    rows: &[Position],
    keep: &[bool; K],
    ridge: f64,
    limits: Limits,
) -> Result<Estimate, Refusal> {
    let n = rows.len() as f64;
    minimize(
        vec![0.0; K],
        limits,
        rows.len(),
        &|| false,
        &|_| (),
        |theta| {
            // fixed chunks reduced in order: the result does not depend on the threads
            let parts: Vec<(f64, Vec<f64>)> = rows
                .par_chunks(CHUNK)
                .map(|chunk| {
                    let mut g = vec![0.0; K];
                    let loss = chunk
                        .iter()
                        .map(|p| -log_prob(p, theta, Some(&mut g)))
                        .sum();
                    (loss, g)
                })
                .collect();
            let (mut loss, mut g) = (0.0, vec![0.0; K]);
            for (l, part) in parts {
                loss += l;
                g.iter_mut().zip(part).for_each(|(a, b)| *a += b);
            }
            for (i, g) in g.iter_mut().enumerate() {
                *g = if keep[i] {
                    *g / n + 2.0 * ridge * theta[i]
                } else {
                    0.0
                };
            }
            Ok((loss / n + ridge * dot(theta, theta), g))
        },
    )
}
