//! Which new word comes next, given the words the document holds: the third policy form of the occurrence read.
//!
//! The base says how likely the next word is one the document has not used. This read never changes that: the words not
//! used yet share exactly the mass the base gives them together, weighed by
//! `base(w) · exp(Σ weight · clue(w))`. Every used word, END and the unknown row keep the base's value bit for bit, so
//! the read cannot make any word that was said more likely.
//!
//! The clues are the word associations ([`crate::WordAssociations`]) of the document's words: the mean lift over each of
//! three sets of them, which the shared addressing contract finds on the graph ([`EvidenceWords`]). A word is evidence
//! once however often it occurs, and a frequent word is none: the table says which. A document without such a word
//! leaves the row untouched.
//!
//! With [`Clue::BaseLogp`] the base enters as `base^(1 + weight / scale)`.
use super::weighted::{declared, flag, name, total, Weighted};
use super::words::{sequence, Symbol};
use super::{ReadError, NAME};
use crate::cycle::selection::share_out;
use crate::cycle::{Operator, Output, Physical};
use crate::lexical::Rows;
use crate::WordAssociations;
use qlm_program::capability::Id;
use qlm_wgraph::address::{normalise, Address, Norm};
use qlm_wgraph::{basics::NodeId, Graph};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

pub const VERSION: u32 = 4;
/// What evidence calls this policy form.
pub const FORM: &str = "new_words";
/// How many of the likeliest new words the evidence explains.
const EXPLAINED: usize = 5;
/// Values held for each outcome besides its clues: its place, its score and the lifts being summed.
const PER_OUTCOME: u64 = 8;
/// Values held for one Token: its place in the order and in the sets of words.
const PER_TOKEN: u64 = 8;

/// What is known about a word the document has not used.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Clue {
    BaseLogp,
    /// The word's surprise in the statistics text.
    Rarity,
    /// The word is too frequent to be evidence itself.
    Frequent,
    /// Its mean lift from the words of this sentence, of the earlier sentences, and of those the newest ones.
    ThisSentence,
    Earlier,
    Newest,
}

impl Clue {
    pub const ALL: [Clue; 6] = [
        Clue::BaseLogp,
        Clue::Rarity,
        Clue::Frequent,
        Clue::ThisSentence,
        Clue::Earlier,
        Clue::Newest,
    ];

    /// Whether it comes from the document's words. Without these the read only recalibrates the base.
    pub fn associates(self) -> bool {
        matches!(self, Clue::ThisSentence | Clue::Earlier | Clue::Newest)
    }
}

/// How the lifts of several evidence words become one value. Stored in the checkpoint: a sum would grow with the length
/// of the document.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Combine {
    Mean,
}

/// The model data the read uses, with its content id.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Data {
    /// Each outcome's surprise in nats in the statistics text (a checkpoint array).
    rarity: Vec<f64>,
    /// The checkpoint's own section.
    table: Option<Arc<WordAssociations>>,
    /// The outcome each form names (from the width alone).
    rows: Rows,
    content: [u8; 32],
}

impl Data {
    pub fn new(rarity: Vec<f64>, table: Arc<WordAssociations>) -> Self {
        let mut h = Sha256::new();
        rarity.iter().for_each(|x| h.update(x.to_le_bytes()));
        let p = table.parts();
        h.update((p.unknown.map_or(-1, i64::from)).to_le_bytes());
        p.class.iter().for_each(|x| h.update(x.to_le_bytes()));
        p.class_lift.iter().for_each(|x| h.update(x.to_le_bytes()));
        p.evidence.iter().for_each(|&x| h.update([u8::from(x)]));
        p.starts.iter().for_each(|x| h.update(x.to_le_bytes()));
        for e in &p.entries {
            h.update(e.row.to_le_bytes());
            h.update(e.lift.to_le_bytes());
        }
        Self {
            rows: Rows::of(rarity.len()),
            rarity,
            table: Some(table),
            content: h.finalize().into(),
        }
    }
    pub fn rarity(&self) -> &[f64] {
        &self.rarity
    }
    pub fn table(&self) -> Option<&Arc<WordAssociations>> {
        self.table.as_ref()
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NewWords {
    pub version: u32,
    pub text: String,
    pub width: usize,
    pub unknown: Option<u32>,
    pub max_tokens: usize,
    /// How many words [`Clue::Newest`] looks at.
    pub newest: usize,
    pub combine: Combine,
    pub clues: Vec<Weighted<Clue>>,
    #[serde(skip)]
    pub data: Arc<Data>,
}

/// For each clue that associates, the vocabulary rows of its evidence words and each one's share.
pub type Shares = BTreeMap<Clue, Vec<(u32, f64)>>;

/// The forms of the words that are evidence for one clue, each with its share, by the shared addressing contract.
pub struct EvidenceWords<'a> {
    pub read: &'a NewWords,
    pub clue: Clue,
}

impl EvidenceWords<'_> {
    pub fn scores(&self, g: &Graph) -> Result<Vec<(NodeId, f64)>, ReadError> {
        let found = self.read.words(g)?;
        let set = self
            .read
            .set(self.clue, &found.this_sentence, &found.earlier);
        let form = |w: &u32| (found.forms[w], 1.0);
        self.read.share(set.iter().map(form).collect())
    }
}

impl Address<ReadError> for EvidenceWords<'_> {
    fn address(&self, g: &mut Graph, _: NodeId) -> Result<Vec<(NodeId, f64)>, ReadError> {
        self.scores(g)
    }
}

/// The document's words at the pending position.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reading {
    /// The vocabulary rows the document has used.
    pub used: BTreeSet<usize>,
    /// The words that are evidence, each once, in the order they came: this sentence's, and the earlier sentences'.
    pub this_sentence: Vec<u32>,
    pub earlier: Vec<u32>,
    /// The form of each of them, and its every occurrence.
    pub forms: BTreeMap<u32, NodeId>,
    pub witnesses: BTreeMap<u32, Vec<NodeId>>,
    /// The Tokens whose word is not known, or is no word of the vocabulary.
    pub unresolved: Vec<NodeId>,
}

impl NewWords {
    pub(crate) fn header(value: &Value) -> Option<Self> {
        let read: Self = serde_json::from_value(value.clone()).ok()?;
        // one spelling of each policy: a hashed manifest has no second form
        (serde_json::to_value(&read).ok()? == *value && read.check_policy().is_ok()).then_some(read)
    }

    fn check_policy(&self) -> Result<(), ReadError> {
        if self.version != VERSION
            || self.text != crate::spell::SENTENCES_1
            || self.width < 3
            || self.width > u32::MAX as usize
            || self.max_tokens == 0
            || self.newest == 0
            || !declared(&self.clues)
            || self.unknown.is_some_and(|u| u as usize >= self.width - 1)
        {
            return Err("invalid new-word policy or limits".into());
        }
        Ok(())
    }

    pub fn check(&self, width: usize) -> Result<(), ReadError> {
        self.check_policy()?;
        let d = &self.data;
        let table = d.table.as_ref().map(|t| t.parts());
        if width != self.width
            || d.rarity.len() != width
            || d.rarity.iter().any(|r| !(r.is_finite() && *r >= 0.0))
            || table.is_none_or(|t| t.class.len() + 1 != width || t.unknown != self.unknown)
        {
            return Err("invalid new-word rarity, associations or width".into());
        }
        Ok(())
    }

    pub(crate) fn check_vocab(&self, vocab: &[String]) -> Result<(), ReadError> {
        self.check(vocab.len() + 1)?;
        if crate::spell::unknown_row(vocab) != self.unknown {
            return Err("the new-word policy names another unknown word".into());
        }
        Ok(())
    }

    pub(crate) fn allowance(&self) -> crate::compose::StepAllowance {
        let base = crate::compose::StepAllowance::STANDARD;
        crate::compose::StepAllowance {
            nodes_per_token: base.nodes_per_token.max(self.nodes_per_token()),
            held_per_token: base.held_per_token.max(PER_TOKEN),
            held_per_width: base.held_per_width.max(self.held_per_width()),
            ..base
        }
    }

    /// A Token and its form, for the used words and again for each set of evidence words.
    fn nodes_per_token(&self) -> u64 {
        let sets = self.clues.iter().filter(|c| c.evidence.associates());
        2 * (1 + sets.count() as u64)
    }

    fn held_per_width(&self) -> u64 {
        PER_OUTCOME + self.clues.len() as u64
    }

    fn table(&self) -> Result<&WordAssociations, ReadError> {
        let missing = ReadError::Invalid("the new-word read has no associations");
        self.data.table.as_deref().ok_or(missing)
    }

    pub(super) fn identities(&self, g: &Graph) -> Result<Vec<(NodeId, NodeId, bool)>, ReadError> {
        super::words::identities(g, self.width - 1, self.max_tokens)
    }

    fn width_is(&self, base: &[f64]) -> Result<(), ReadError> {
        match base.len() == self.width && self.data.rarity.len() == self.width {
            true => Ok(()),
            false => Err("new-word row or rarity width".into()),
        }
    }

    pub fn words(&self, g: &Graph) -> Result<Reading, ReadError> {
        let evidence = &self.table()?.parts().evidence;
        let mut out = Reading::default();
        let mut seen = BTreeSet::new();
        for (node, symbol) in sequence(g, self.width - 1, self.max_tokens)? {
            let form = match symbol {
                Symbol::End => {
                    let new = |w: &u32| seen.insert(*w);
                    out.earlier.extend(out.this_sentence.drain(..).filter(new));
                    continue;
                }
                Symbol::Unresolved => {
                    out.unresolved.push(node);
                    continue;
                }
                Symbol::Word(form) => form,
            };
            let Some(word) = self.data.rows.row(g, form) else {
                if g.model_ref(form).is_some() {
                    return Err("a form of another vocabulary".into());
                }
                out.unresolved.push(node);
                continue;
            };
            out.used.insert(word as usize);
            if evidence.get(word as usize) == Some(&true) {
                out.forms.insert(word, form);
                out.witnesses.entry(word).or_default().push(node);
                if !out.this_sentence.contains(&word) {
                    out.this_sentence.push(word);
                }
            }
        }
        Ok(out)
    }

    /// The words the document has not used and the base gives any probability, in id order.
    pub fn outcomes(&self, found: &Reading, base: &[f64]) -> Vec<usize> {
        let unknown = self.unknown.map(|u| u as usize);
        let new =
            |i: &usize| !found.used.contains(i) && Some(*i) != unknown && base[*i].is_finite();
        (0..self.width - 1).filter(new).collect()
    }

    /// Which of these words are evidence for `clue`.
    fn set<'a>(&self, clue: Clue, this_sentence: &'a [u32], earlier: &'a [u32]) -> &'a [u32] {
        match clue {
            Clue::ThisSentence => this_sentence,
            Clue::Earlier => earlier,
            Clue::Newest => &earlier[earlier.len().saturating_sub(self.newest)..],
            Clue::BaseLogp | Clue::Rarity | Clue::Frequent => &[],
        }
    }

    /// The declared rule for several evidence words.
    fn share(&self, words: Vec<(NodeId, f64)>) -> Result<Vec<(NodeId, f64)>, ReadError> {
        match self.combine {
            Combine::Mean => normalise(&words, Norm::Sum).map_err(|_| "evidence shares".into()),
        }
    }

    /// The document's own evidence words for every clue of the policy.
    pub fn shares(&self, g: &Graph) -> Result<Shares, ReadError> {
        let associating = self.clues.iter().map(|c| c.evidence);
        (associating.filter(|c| c.associates()))
            .map(|clue| {
                let forms = EvidenceWords { read: self, clue }.scores(g)?;
                let row = |(form, share)| self.data.rows.row(g, form).map(|row| (row, share));
                Ok((clue, forms.into_iter().filter_map(row).collect()))
            })
            .collect()
    }

    /// The control: these words in place of the document's own.
    pub fn shares_of(&self, this_sentence: &[u32], earlier: &[u32]) -> Shares {
        let associating = self.clues.iter().map(|c| c.evidence);
        (associating.filter(|c| c.associates()))
            .map(|clue| {
                let set = self.set(clue, this_sentence, earlier);
                let Combine::Mean = self.combine;
                let share = 1.0 / set.len().max(1) as f64;
                (clue, set.iter().map(|&w| (w, share)).collect())
            })
            .collect()
    }

    /// The combined lift each outcome has from `words`; zero when there are none.
    fn lifts(&self, outcomes: &[usize], words: &[(u32, f64)]) -> Result<Vec<f64>, ReadError> {
        let table = self.table()?;
        let mut sum = vec![0.0; self.width];
        for &(a, share) in words {
            let class = |row: u32| table.unlisted(a, row).unwrap_or(0.0);
            for &o in outcomes {
                sum[o] += share * class(o as u32);
            }
            for e in table.related(a) {
                sum[e.row as usize] += share * (e.lift - class(e.row));
            }
        }
        Ok(outcomes.iter().map(|&o| sum[o]).collect())
    }

    /// One row of scaled values per clue of the policy, over the outcomes.
    pub fn values(
        &self,
        outcomes: &[usize],
        shares: &Shares,
        base: &[f64],
    ) -> Result<Vec<Vec<f64>>, ReadError> {
        let evidence = &self.table()?.parts().evidence;
        let each = |f: &dyn Fn(usize) -> f64| outcomes.iter().map(|&o| f(o)).collect();
        let value = |c: &Weighted<Clue>| {
            let mut values: Vec<f64> = match c.evidence {
                Clue::BaseLogp => each(&|o| base[o]),
                Clue::Rarity => each(&|o| self.data.rarity[o]),
                Clue::Frequent => each(&|o| flag(!evidence[o])),
                associating => self.lifts(outcomes, &shares[&associating])?,
            };
            values.iter_mut().for_each(|v| *v /= c.scale);
            Ok(values)
        };
        self.clues.iter().map(value).collect()
    }

    /// The row, the new words, and each clue's values over them. Without an evidence word the row is the base's.
    fn combine(&self, g: &Graph, found: &Reading, base: &[f64]) -> Result<Combined, ReadError> {
        self.width_is(base)?;
        let mut out = Combined {
            row: base.to_vec(),
            outcomes: vec![],
            values: vec![],
        };
        if found.forms.is_empty() {
            return Ok(out);
        }
        out.outcomes = self.outcomes(found, base);
        out.values = self.values(&out.outcomes, &self.shares(g)?, base)?;
        let mass: f64 = out.outcomes.iter().map(|&o| base[o].exp()).sum();
        if mass > 0.0 {
            let score = |i| {
                let at: Vec<f64> = out.values.iter().map(|v| v[i]).collect();
                total(&self.clues, &at)
            };
            let members: Vec<(usize, f64)> = (out.outcomes.iter().enumerate())
                .map(|(i, &o)| (o, score(i)))
                .collect();
            share_out(&mut out.row, &members, mass.ln())
                .ok_or(ReadError::Invalid("the new-word read leaves no mass"))?;
        }
        Ok(out)
    }

    pub fn predict(&self, g: &Graph, base: &[f64]) -> Result<Vec<f64>, ReadError> {
        Ok(self.combine(g, &self.words(g)?, base)?.row)
    }

    /// The row, the words that are evidence with their occurrences, and what they add to the likeliest new words.
    pub(crate) fn evidence(&self, g: &Graph, base: &[f64]) -> Result<(Vec<f64>, Value), ReadError> {
        let found = self.words(g)?;
        let Combined {
            row,
            outcomes,
            values,
        } = self.combine(g, &found, base)?;
        let mut order: Vec<usize> = (0..outcomes.len()).collect();
        let p = |i: usize| row[outcomes[i]];
        order.sort_by(|&a, &b| p(b).total_cmp(&p(a)).then(a.cmp(&b)));
        let candidate = |&i: &usize| {
            let term = |(c, v): (&Weighted<Clue>, &Vec<f64>)| (name(c.evidence), c.weight * v[i]);
            let terms: BTreeMap<String, f64> = self.clues.iter().zip(&values).map(term).collect();
            json!({"word": outcomes[i], "terms": terms})
        };
        let candidates: Vec<Value> = order.iter().take(EXPLAINED).map(candidate).collect();
        let words = |w: &[u32]| -> Vec<Value> {
            let one = |w: &u32| json!({"word": w, "form": found.forms[w], "witnesses": found.witnesses[w]});
            w.iter().map(one).collect()
        };
        let evidence = json!({"form": FORM, "combine": self.combine,
            "this_sentence": words(&found.this_sentence), "earlier": words(&found.earlier),
            "candidates": candidates, "unresolved": found.unresolved});
        Ok((row, evidence))
    }
}

struct Combined {
    row: Vec<f64>,
    outcomes: Vec<usize>,
    values: Vec<Vec<f64>>,
}

impl Operator for NewWords {
    fn content(&self) -> Id {
        let mut h = Sha256::new();
        h.update(serde_json::to_vec(&(NAME, self)).expect("a plain policy serialises"));
        h.update(self.data.content);
        Id::from_bytes(h.finalize().into())
    }
    fn apply(&self, g: &Graph, _: NodeId, _: NodeId, row: &[f64]) -> Result<Output, String> {
        Ok(Output {
            row: self.predict(g, row)?,
            work: self.work(),
            counted: self.physical(g),
        })
    }
    fn work(&self) -> u64 {
        // each evidence word is in at most three of the sets, and touches each outcome at most twice
        ((6 * self.max_tokens + 2 * self.clues.len() + 2) * self.width) as u64
    }
    fn physical(&self, g: &Graph) -> Physical {
        let n = g.token_nodes().len() as u64;
        Physical {
            nodes_read: self.nodes_per_token() * n,
            held: n * PER_TOKEN + self.held_per_width() * self.width as u64,
        }
    }
}

#[cfg(test)]
#[path = "new_words_tests.rs"]
mod tests;
