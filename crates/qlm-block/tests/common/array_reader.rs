//! The reads over a plain array of token ids, with no graph and no session.
//!
//! It checks which nodes a session addresses and reads, and how a session keeps its place. It does not check the
//! scores or the arithmetic: those are the engine's own functions ([`Model::attention_route`], [`Model::scores`],
//! `matched_route`, the value table, the memory and the readout), so a fault in one of them shows in both.
use qlm_block::*;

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
    let fitted = m.attention_route(words, words.len());
    match policy {
        Policy::Matched(rank) if !fitted.is_empty() => {
            matched_route(&fitted, &m.scores(words, words.len(), rank))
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
