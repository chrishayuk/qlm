//! What the words at an anchor's links say about a program and its slots: expected counts, read as ratios.

use super::links::{LinkConfig, LinkWeights, Side};
use qlm_program::capability::Id;
use std::collections::BTreeMap;

/// What a text asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Choice {
    /// No number.
    Nothing,
    /// One of the quantities it states.
    Stated,
    /// The value of a program on quantities it states.
    Program(Id),
}

/// One role edge as the read sees it: the word at its end, the side it stands on and its weight.
#[derive(Clone, Debug, PartialEq)]
pub struct Link {
    /// None: the Token's word is not resolved, so it is no evidence.
    pub word: Option<String>,
    pub side: Side,
    pub weight: f64,
}

/// Expected counts of words.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WordCounts {
    pub total: f64,
    pub words: BTreeMap<String, f64>,
}

impl WordCounts {
    pub(super) fn add(&mut self, word: &str, x: f64) {
        self.total += x;
        *self.words.entry(word.to_string()).or_default() += x;
    }
}

/// The fitted table of the relation read.
///
/// The words of a text are drawn from the background, except the word at each used link, which is drawn from its
/// role's counts. So a link is evidence through the ratio
/// P(word | role) / P(word) = (n_word / P(word) + a) / (n + a), the counts smoothed towards the background by `a`.
/// A word the background never counted is no evidence either way: its ratio is 1 for every choice.
#[derive(Clone, Debug, PartialEq)]
pub struct RelationTable {
    pub config: LinkConfig,
    pub smoothing: f64,
    pub weights: LinkWeights,
    /// Expected uses of each choice.
    pub prior: BTreeMap<Choice, f64>,
    /// The words at the Goal's links, per choice.
    pub goal: BTreeMap<Choice, WordCounts>,
    /// The words at the links of the quantity in a slot, per choice, slot and side.
    pub slot: BTreeMap<(Choice, usize, Side), WordCounts>,
    /// The background's counts, one per word occurrence of the fitted texts.
    pub background: BTreeMap<String, u64>,
}

impl RelationTable {
    /// A table that knows the choices and the background, and no relation yet.
    pub(super) fn start(
        config: LinkConfig,
        smoothing: f64,
        choices: impl IntoIterator<Item = Choice>,
        background: BTreeMap<String, u64>,
    ) -> Self {
        RelationTable {
            config,
            smoothing,
            weights: LinkWeights::uniform(&config),
            prior: choices.into_iter().map(|p| (p, 0.0)).collect(),
            goal: BTreeMap::new(),
            slot: BTreeMap::new(),
            background,
        }
    }

    /// P(word), or none for a word the background never counted.
    pub fn background_probability(&self, word: &str) -> Option<f64> {
        let n = *self.background.get(word)?;
        Some(n as f64 / self.background.values().sum::<u64>() as f64)
    }

    fn ratio(&self, counts: Option<&WordCounts>, word: &str) -> f64 {
        let Some(p) = self.background_probability(word) else {
            return 1.0;
        };
        let Some(c) = counts else {
            return 1.0;
        };
        let n = c.words.get(word).copied().unwrap_or(0.0);
        (n / p + self.smoothing) / (c.total + self.smoothing)
    }

    /// The evidence of one Goal link for `choice`, without its weight.
    pub fn goal_ratio(&self, choice: Choice, word: &str) -> f64 {
        self.ratio(self.goal.get(&choice), word)
    }

    /// The evidence of one link of the quantity in `slot` of `choice`, without its weight.
    pub fn slot_ratio(&self, choice: Choice, slot: usize, side: Side, word: &str) -> f64 {
        self.ratio(self.slot.get(&(choice, slot, side)), word)
    }

    /// P(choice), smoothed over the choices the table knows.
    pub fn choice_probability(&self, choice: Choice) -> f64 {
        let z: f64 = self.prior.values().sum();
        let n = self.prior.get(&choice).copied().unwrap_or(0.0);
        (n + self.smoothing) / (z + self.smoothing * self.prior.len() as f64)
    }

    /// The Goal's evidence for `choice` over its links. No link: none.
    pub fn goal_evidence(&self, choice: Choice, links: &[Link]) -> Option<f64> {
        self.evidence(links, |l| {
            (l.word.as_deref()).map_or(1.0, |w| self.goal_ratio(choice, w))
        })
    }

    /// The evidence that the quantity with `links` fills `slot` of `choice`. No link: none.
    pub fn slot_evidence(&self, choice: Choice, slot: usize, links: &[Link]) -> Option<f64> {
        self.evidence(links, |l| {
            (l.word.as_deref()).map_or(1.0, |w| self.slot_ratio(choice, slot, l.side, w))
        })
    }

    fn evidence(&self, links: &[Link], ratio: impl Fn(&Link) -> f64) -> Option<f64> {
        let p: Vec<f64> = links.iter().map(|l| l.weight).collect();
        let r: Vec<f64> = links.iter().map(ratio).collect();
        (!links.is_empty()).then(|| self.config.linking.evidence(&p, &r).0)
    }
}
