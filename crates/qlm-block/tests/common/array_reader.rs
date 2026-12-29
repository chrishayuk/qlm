//! An independent reference for the reads: the same arithmetic over a plain array of token ids, with no graph and no
//! session. It scores the words of the array and sums the value table's rows itself, so a session that addressed or
//! read the wrong node would differ from it.
#![allow(dead_code)]
use qlm_block::attention::slots;
use qlm_block::*;

/// The relevance of every earlier word at position `t`.
pub fn scores(m: &Model, words: &[usize], t: usize, rel: &Relevance) -> Vec<f64> {
    if t < 2 {
        return Vec::new();
    }
    let a = &m.address;
    let query = a.query(a.vector(words[t - 1]), rel);
    let score = |j: usize| a.key_score(&query, a.vector(words[j]), t - 1 - j, rel);
    (0..t - 1).map(score).collect()
}

/// Every candidate of the model's attention at position `t` with its score: the earlier words in the window, then
/// the current word and START where the configuration has them.
pub fn candidates(m: &Model, words: &[usize], t: usize) -> Vec<(usize, f64)> {
    let (a, rel, c) = (&m.address, &m.relevance, m.attention.candidates);
    let near = |j: &usize| c.window.is_none_or(|w| t - 1 - j <= w);
    let all = scores(m, words, t, rel).into_iter().enumerate();
    let mut out: Vec<(usize, f64)> = all.filter(|(j, _)| near(j)).collect();
    if t > 0 {
        let q = a.vector(words[t - 1]);
        if c.self_node {
            out.push((t - 1, a.pair_score(q, q, 0, rel)));
        }
        if c.start {
            out.push((START_NODE, a.pair_score(q, a.vector(m.start()), t, rel)));
        }
    }
    out
}

/// The fitted route at position `t`.
pub fn fitted_route(m: &Model, words: &[usize], t: usize) -> Route {
    if !m.arm.attention {
        return Vec::new();
    }
    let all = candidates(m, words, t);
    let scores: Vec<f64> = all.iter().map(|&(_, s)| s).collect();
    slots(m.attention.weigh(&scores), |i| all[i].0)
}

/// One position's readout input.
pub fn state_at(m: &Model, words: &[usize], route: &Route) -> Vec<f64> {
    let current = m.embed.row(words.last().copied().unwrap_or(m.start()));
    let mut read = vec![0.0; m.d()];
    for slot in route {
        let word = node_token(words, slot.node, m.start());
        m.value_table().axpy(word, slot.weight, &mut read);
    }
    let mut x = current.to_vec();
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
            matched_route(&fitted, &scores(m, words, words.len(), rank))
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
