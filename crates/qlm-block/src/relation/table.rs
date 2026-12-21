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

/// The nearest fitted words a word borrows from.
const NEAREST: usize = 10;

/// Evidence borrowed from words used alike (an experiment: no fitted table has it unless a caller gives it).
///
/// A word counted `c` times keeps `c / (c + strength)` of its own ratio and takes the rest from the pooled ratio of its
/// nearest counted words, each weighted by its similarity times its count.
#[derive(Clone, Debug, PartialEq)]
pub struct Borrowing {
    strength: f64,
    near: BTreeMap<String, Vec<(String, f64)>>,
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
    /// The background's occurrences in all.
    occurrences: u64,
    borrowing: Option<Borrowing>,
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
            occurrences: background.values().sum(),
            background,
            borrowing: None,
        }
    }

    /// The same table read with evidence borrowed from `similar`: for a word, others with their similarity, the most
    /// similar first. Refused: a strength that is not positive, or a similarity that is not in (0, 1].
    pub fn with_borrowing(
        mut self,
        strength: f64,
        similar: &BTreeMap<String, Vec<(String, f64)>>,
    ) -> Result<Self, String> {
        let bad = |s: &f64| !(*s > 0.0 && *s <= 1.0);
        if !(strength > 0.0 && strength.is_finite()) {
            return Err(format!("the borrowing strength {strength} is not positive"));
        }
        if let Some((w, _)) = similar
            .iter()
            .find(|(_, near)| near.iter().any(|n| bad(&n.1)))
        {
            return Err(format!("a similarity of {w:?} is not in (0, 1]"));
        }
        let counted = |w: &str, near: &[(String, f64)]| {
            (near.iter())
                .filter(|(v, _)| v != w && self.background.contains_key(v))
                .take(NEAREST)
                .cloned()
                .collect()
        };
        let near = similar
            .iter()
            .map(|(w, n)| (w.clone(), counted(w, n)))
            .collect();
        self.borrowing = Some(Borrowing { strength, near });
        Ok(self)
    }

    /// P(word), or none for a word the background never counted.
    pub fn background_probability(&self, word: &str) -> Option<f64> {
        let n = *self.background.get(word)?;
        Some(n as f64 / self.occurrences as f64)
    }

    fn ratio(&self, counts: Option<&WordCounts>, word: &str) -> f64 {
        let own = self.own_ratio(counts, word);
        let Some(b) = &self.borrowing else {
            return own;
        };
        let count = |w: &str| self.background.get(w).copied().unwrap_or(0) as f64;
        let near = b.near.get(word).map_or(&[][..], Vec::as_slice);
        let weight: f64 = near.iter().map(|(v, s)| s * count(v)).sum();
        if weight == 0.0 {
            return own;
        }
        let pooled = (near.iter())
            .map(|(v, s)| s * count(v) * self.own_ratio(counts, v))
            .sum::<f64>()
            / weight;
        let keep = count(word) / (count(word) + b.strength);
        keep * own + (1.0 - keep) * pooled
    }

    fn own_ratio(&self, counts: Option<&WordCounts>, word: &str) -> f64 {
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
