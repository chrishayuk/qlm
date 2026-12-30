//! The reads over a plain array of token ids, with no graph and no session.
//!
//! It scores, selects, weighs and sums from the learned arrays themselves, in the engine's order of operations, so it
//! equals a session bit for bit and a fault in the engine's addressing or in its value sum shows as a difference. The
//! memory and the readout are the engine's own functions, so it does not check those.
#![allow(dead_code)]
use qlm_block::attention::{Selection, Weighting};
use qlm_block::*;

/// A word's addressing vector.
fn vector(m: &Model, word: usize) -> &[f64] {
    let n = m.address.q1;
    &m.address.eq1[word * n..(word + 1) * n]
}

/// What a distance adds to a score: its band's bias, and what the query makes of the band.
fn by_distance(m: &Model, query: &[f64], distance: usize, rel: &Relevance) -> [f64; 2] {
    let band = (m.address.bands.iter())
        .filter(|&&last| distance > last)
        .count();
    let learned = rel.qb.as_ref().map(|all| &all[band * query.len()..]);
    let of_query = learned.map_or(0.0, |b| query.iter().zip(b).map(|(q, b)| q * b).sum());
    [rel.bb[band], of_query]
}

/// The relevance of every earlier word at position `t`: the query times the learned matrix, times each word.
pub fn scores(m: &Model, words: &[usize], t: usize, rel: &Relevance) -> Vec<f64> {
    if t < 2 {
        return Vec::new();
    }
    let query = vector(m, words[t - 1]);
    let n = query.len();
    let column = |c: usize| (0..n).fold(0.0, |sum, a| sum + query[a] * rel.m[a * n + c]);
    let turned: Vec<f64> = (0..n).map(column).collect();
    let score = |j: usize| {
        let key = vector(m, words[j]);
        let content: f64 = turned.iter().zip(key).map(|(a, b)| a * b).sum();
        let [bias, of_query] = by_distance(m, query, t - 1 - j, rel);
        content + bias + of_query
    };
    (0..t - 1).map(score).collect()
}

/// The relevance of the current word to itself, or of START: every product summed in one pass.
fn pair(m: &Model, query: &[f64], key: &[f64], distance: usize) -> f64 {
    let (rel, n) = (&m.relevance, query.len());
    let mut content = 0.0;
    for a in 0..n {
        for c in 0..n {
            content += query[a] * rel.m[a * n + c] * key[c];
        }
    }
    let [bias, of_query] = by_distance(m, query, distance, rel);
    content + bias + of_query
}

/// Every candidate of the model's attention at position `t` with its score: the earlier words in the window, then
/// the current word and START where the configuration has them.
pub fn candidates(m: &Model, words: &[usize], t: usize) -> Vec<(usize, f64)> {
    let kinds = m.attention.candidates;
    let near = |j: &usize| kinds.window.is_none_or(|w| t - 1 - j <= w);
    let all = scores(m, words, t, &m.relevance).into_iter().enumerate();
    let mut out: Vec<(usize, f64)> = all.filter(|(j, _)| near(j)).collect();
    if t > 0 {
        let query = vector(m, words[t - 1]);
        if kinds.self_node {
            out.push((t - 1, pair(m, query, query, 0)));
        }
        if kinds.start {
            out.push((START_NODE, pair(m, query, vector(m, m.start()), t)));
        }
    }
    out
}

/// The places of the best `k` scores that `keep` accepts, best first and the earlier of two equals first.
fn ranked(scores: &[f64], k: usize, keep: impl Fn(f64) -> bool) -> Vec<usize> {
    let mut places: Vec<usize> = (0..scores.len()).filter(|&i| keep(scores[i])).collect();
    places.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
    places.truncate(k);
    places
}

/// The fitted route at position `t`.
pub fn fitted_route(m: &Model, words: &[usize], t: usize) -> Route {
    if !m.arm.attention {
        return Vec::new();
    }
    let all = candidates(m, words, t);
    let scores: Vec<f64> = all.iter().map(|&(_, s)| s).collect();
    let (k, positive) = match m.attention.selection {
        Selection::All => (usize::MAX, false),
        Selection::Positive => (usize::MAX, true),
        Selection::TopK(k) => (k, false),
        Selection::PositiveTopK(k) => (k, true),
    };
    let kept = ranked(&scores, k, |s| !positive || s > 0.0);
    let best = kept.first().map_or(0.0, |&i| scores[i]);
    let share = |i: usize| match m.attention.weighting {
        Weighting::Damped | Weighting::UnitSum => scores[i],
        Weighting::Softmax { temp } => ((scores[i] - best) / temp).exp(),
        Weighting::Uniform => 1.0,
    };
    let sum: f64 = kept.iter().map(|&i| share(i)).sum();
    let whole = match m.attention.weighting {
        Weighting::Damped => sum + 1.0,
        _ => sum,
    };
    let slot = |&i: &usize| Slot {
        node: all[i].0,
        weight: share(i) / whole,
    };
    kept.iter().map(slot).collect()
}

/// Adds a word's row of a learned table, times `weight`.
fn add_row(table: &Embeddings, word: usize, weight: f64, sum: &mut [f64]) {
    match table {
        Embeddings::Dense { d, data } => {
            let row = &data[word * d..(word + 1) * d];
            sum.iter_mut().zip(row).for_each(|(s, x)| *s += weight * x);
        }
        Embeddings::Sparse {
            indptr, idx, val, ..
        } => {
            for p in indptr[word]..indptr[word + 1] {
                sum[idx[p] as usize] += weight * val[p];
            }
        }
    }
}

/// One position's readout input.
pub fn state_at(m: &Model, words: &[usize], route: &Route) -> Vec<f64> {
    let mut x = vec![0.0; m.d()];
    add_row(
        &m.embed,
        words.last().copied().unwrap_or(m.start()),
        1.0,
        &mut x,
    );
    let mut read = vec![0.0; m.d()];
    for slot in route {
        let word = match slot.node {
            START_NODE => m.start(),
            place => words[place],
        };
        add_row(m.value_table(), word, slot.weight, &mut read);
    }
    if m.arm.attention {
        x.extend(read);
    }
    if let Some(memory) = &m.memory {
        let retrieved = memory.output(&memory.activate(&x));
        x.extend(retrieved);
    }
    x
}

/// The route after `words`, under a threshold or matched policy.
pub fn route_after(m: &Model, words: &[usize], policy: &Policy) -> Route {
    let fitted = fitted_route(m, words, words.len());
    match policy {
        Policy::Matched(rank) if !fitted.is_empty() => {
            ranked(&scores(m, words, words.len(), rank), fitted.len(), |_| true)
                .into_iter()
                .zip(&fitted)
                .map(|(node, slot)| Slot {
                    node,
                    weight: slot.weight,
                })
                .collect()
        }
        Policy::Threshold | Policy::Matched(_) => fitted,
        Policy::Explicit(routes) => routes[words.len()].clone(),
    }
}

/// `log p` of every outcome from its logits.
pub fn log_probs(logits: &[f64]) -> Vec<f64> {
    let total = maths::logsumexp(logits);
    logits.iter().map(|z| z - total).collect()
}

/// A story over the array: END closes a sentence, and the next begins at START.
pub struct ArrayReader<'m> {
    m: &'m Model,
    policy: Policy,
    words: Vec<usize>,
}

impl<'m> ArrayReader<'m> {
    pub fn new(m: &'m Model, policy: Policy) -> Self {
        let words = Vec::new();
        ArrayReader { m, policy, words }
    }
    pub fn route(&self) -> Route {
        route_after(self.m, &self.words, &self.policy)
    }
    pub fn state(&self) -> Vec<f64> {
        state_at(self.m, &self.words, &self.route())
    }
    pub fn logits(&self) -> Vec<f64> {
        self.m.readout.logits(&self.state(), 1)
    }
    pub fn log_probs(&self) -> Vec<f64> {
        log_probs(&self.logits())
    }
    pub fn words(&self) -> &[usize] {
        &self.words
    }
    /// Appends a word of the sentence.
    pub fn append(&mut self, word: usize) {
        self.words.push(word);
    }
    /// Appends a token of the story.
    pub fn push(&mut self, token: usize) {
        match token == self.m.end() {
            true => self.words.clear(),
            false => self.words.push(token),
        }
    }
}
