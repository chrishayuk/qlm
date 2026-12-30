//! The base model's prediction after the words of a Sentence.
use crate::attention::slots;
use crate::model::Model;
use crate::route::{Route, START_NODE};

impl Model {
    /// The places of the Sentence that the next position reads, each with its weight.
    pub(crate) fn addressed(&self, words: &[usize]) -> Route {
        let (Some((&last, before)), true) = (words.split_last(), self.arm.attention) else {
            return Vec::new();
        };
        let (a, rel, c) = (&self.address, &self.relevance, self.attention.candidates);
        let (here, q) = (before.len(), a.vector(last));
        let query = a.query(q, rel);
        let first = c.window.map_or(0, |w| here.saturating_sub(w));
        let mut found: Vec<(usize, f64)> = (first..here)
            .map(|i| (i, a.key_score(&query, a.vector(words[i]), here - i, rel)))
            .collect();
        if c.self_node {
            found.push((here, a.pair_score(q, q, 0, rel)));
        }
        if c.start {
            let start = a.vector(self.start());
            found.push((START_NODE, a.pair_score(q, start, words.len(), rel)));
        }
        let scores: Vec<f64> = found.iter().map(|f| f.1).collect();
        slots(self.attention.weigh(&scores), |i| found[i].0)
    }

    /// What the readout multiplies at the next position: the last word and the values of the places addressed.
    pub(crate) fn state_after(&self, words: &[usize]) -> Vec<f64> {
        let values = self.value_table();
        let mut read = vec![0.0; self.d()];
        for slot in self.addressed(words) {
            // the last row of the table is START's
            let row = match slot.node {
                START_NODE => values.row(values.rows() - 1),
                place => values.row(words[place]),
            };
            for (sum, x) in read.iter_mut().zip(row) {
                *sum += slot.weight * x;
            }
        }
        let last = self
            .embed
            .row(words.last().copied().unwrap_or(self.start()));
        let (_, transformed) = self.transform(self.memory.as_ref(), &last, &read);
        self.state(&last, &read, &transformed)
    }

    /// The score of each word at the next position.
    pub(crate) fn logits_after(&self, words: &[usize]) -> Vec<f64> {
        self.readout.logits(&self.state_after(words), 1)
    }
}
