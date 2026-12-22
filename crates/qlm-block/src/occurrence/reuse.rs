//! A count-and-recency read over the document's own words: the second policy form of the occurrence read.
//!
//! Two steps decide the next word ([`Branches`]). The gate says how likely the word is one the document has used,
//! from the pending position alone ([`super::gate`]). Then, among the used words, `p(w)` is proportional to
//! `base(w) · exp(Σ weight · path(w))`; among the others the base's proportions stand. A used word is one with a
//! resolved occurrence. END is the text's structure and the unknown row pools many words, so neither is in a branch:
//! both keep the base's value bit for bit. A document with no used word leaves the row untouched.
//!
//! A path type counts once for a word however many occurrences witness it. The witnesses are kept in the evidence.
//! With [`Path::BaseLogp`] the base enters as `base^(1 + weight / scale)`.
use super::gate::{Input, Position};
use super::{ReadError, NAME};
use crate::cycle::selection::Branches;
use crate::cycle::{Operator, Output, Physical};
use crate::lexical::{detached_form, form_of, Rows, Unresolved};
use qlm_program::capability::Id;
use qlm_wgraph::{basics::NodeId, Graph};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

pub const VERSION: u32 = 3;
/// What evidence calls this policy form.
pub const FORM: &str = "count_and_recency";

/// Values held for one Token besides its path values: its place in the order and its use.
const PER_TOKEN: usize = 8;

/// What a candidate's uses in the document say about it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Path {
    /// Last used in this sentence, or one, two, or three to four sentences before it.
    SameSentence,
    Gap1,
    Gap2,
    Gap3To4,
    /// Used twice, three to four times, or more.
    Uses2,
    Uses3To4,
    Uses5Up,
    /// The word's surprise in the statistics text, alone and with other paths.
    Rarity,
    RaritySquared,
    RaritySameSentence,
    RarityGap1,
    BaseLogp,
    BaseLogpSameSentence,
    LogDistance,
    LastWord,
    PreviousWord,
}

/// One type of evidence with its supplied scale and its fitted weight: it adds `weight · value / scale`. A scale that
/// keeps the scaled value near one lets one ridge suit every weight.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Weighted<T> {
    pub evidence: T,
    #[serde(with = "decimal")]
    pub scale: f64,
    #[serde(with = "decimal")]
    pub weight: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reuse {
    pub version: u32,
    pub text: String,
    pub width: usize,
    pub unknown: Option<u32>,
    pub max_tokens: usize,
    /// Words rarer than this probability in the statistics text count as this rare: a count of one or two is no
    /// evidence of how rare a word is.
    #[serde(with = "decimal")]
    pub rarity_floor: f64,
    /// The log-odds that the next word is a used one, from the pending position.
    pub gate: Vec<Weighted<Input>>,
    /// The most distinct words a document had at any position the gate was fitted on. Beyond it the gate
    /// extrapolates, and the evidence says so.
    pub fitted_words: usize,
    /// Which used word it is.
    pub paths: Vec<Weighted<Path>>,
    /// Each outcome's surprise in nats in the statistics text (a checkpoint array).
    #[serde(skip)]
    pub rarity: Vec<f64>,
    /// The outcome each form names: a cache of the composition's lexicon, indexed once ([`Rows::of`]) and rebuilt
    /// from the frozen model by every composition ([`Reuse::with_rows`]). It is not the section's content, so it is
    /// neither saved nor compared; the read refuses to run without it.
    #[serde(skip)]
    pub rows: Arc<Rows>,
}

/// Equal content: every field but the row index, which is a cache of the composition, not of the section.
impl PartialEq for Reuse {
    fn eq(&self, o: &Self) -> bool {
        fn content(r: &Reuse) -> impl PartialEq + '_ {
            (
                r.version,
                &r.text,
                r.width,
                r.unknown,
                r.max_tokens,
                r.rarity_floor.to_bits(),
                &r.gate,
                r.fitted_words,
                &r.paths,
            )
        }
        let bits = |r: &Self| r.rarity.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        content(self) == content(o) && bits(self) == bits(o)
    }
}

impl Reuse {
    /// This read with the row index of `lexicon` (a composition's).
    pub(crate) fn with_rows(&self, lexicon: &crate::lexical::Lexicon) -> Result<Self, ReadError> {
        let rows =
            Rows::of(lexicon, self.width).map_err(|e| ReadError::Composition(e.to_string()))?;
        Ok(Self {
            rows: rows.into(),
            ..self.clone()
        })
    }
}

/// A distinct word of the document, with the Tokens that witness it and one value per path type of the policy.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub word: u32,
    /// The form its witnesses share.
    pub form: NodeId,
    pub witnesses: Vec<NodeId>,
    pub values: Vec<f64>,
}

/// What the read finds at the pending position.
#[derive(Clone, Debug, PartialEq)]
pub struct Reading {
    /// The document's distinct words in id order.
    pub candidates: Vec<Candidate>,
    /// The Tokens whose word is not known.
    pub unresolved: Vec<NodeId>,
    pub(crate) branches: Branches,
    /// How many different words the document has used.
    pub distinct_words: usize,
    /// One scaled value per gate input of the policy, when there is a choice to make.
    pub gate: Option<Vec<f64>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Symbol {
    /// The word, by its form on the graph.
    Word(NodeId),
    End,
    /// No identity: not known to be the same word as any other occurrence.
    Unresolved,
}

#[derive(Default)]
struct Uses {
    nodes: Vec<NodeId>,
    last: usize,
    sentence: usize,
}

/// The pending position, as every candidate sees it.
struct Pending {
    length: usize,
    sentence: usize,
}

/// What evidence calls one type of evidence, as in checkpoints and requests.
pub fn name(evidence: impl Serialize) -> String {
    let v = serde_json::to_value(evidence).expect("a unit variant serialises");
    v.as_str().unwrap_or_default().into()
}

/// The fitted log score, or log-odds, of these values.
fn total<T>(weights: &[Weighted<T>], values: &[f64]) -> f64 {
    let terms = weights.iter().zip(values);
    terms.map(|(w, v)| w.weight * v).sum()
}

/// The non-zero contributions by name.
fn terms<T: Copy + Serialize>(weights: &[Weighted<T>], values: &[f64]) -> BTreeMap<String, f64> {
    let used = weights.iter().zip(values).filter(|(_, v)| **v != 0.0);
    used.map(|(w, v)| (name(w.evidence), w.weight * v))
        .collect()
}

/// No type twice, at least one, every scale positive and every weight a number.
fn declared<T: Copy + Ord>(weights: &[Weighted<T>]) -> bool {
    let distinct: BTreeSet<T> = weights.iter().map(|w| w.evidence).collect();
    !weights.is_empty()
        && distinct.len() == weights.len()
        && (weights.iter()).all(|w| w.weight.is_finite() && w.scale.is_finite() && w.scale > 0.0)
}

fn flag(b: bool) -> f64 {
    f64::from(u8::from(b))
}

impl Path {
    /// Every path type of this version.
    pub const ALL: [Path; 16] = [
        Path::SameSentence,
        Path::Gap1,
        Path::Gap2,
        Path::Gap3To4,
        Path::Uses2,
        Path::Uses3To4,
        Path::Uses5Up,
        Path::Rarity,
        Path::RaritySquared,
        Path::RaritySameSentence,
        Path::RarityGap1,
        Path::BaseLogp,
        Path::BaseLogpSameSentence,
        Path::LogDistance,
        Path::LastWord,
        Path::PreviousWord,
    ];

    /// Before its scale. `rarity` is a surprise in nats, `base` a log-probability.
    fn value(self, u: &Uses, at: &Pending, rarity: f64, base: f64) -> f64 {
        let gap = at.sentence - u.sentence;
        let count = u.nodes.len();
        let (r, b) = (rarity, base);
        match self {
            Path::SameSentence => flag(gap == 0),
            Path::Gap1 => flag(gap == 1),
            Path::Gap2 => flag(gap == 2),
            Path::Gap3To4 => flag((3..=4).contains(&gap)),
            Path::Uses2 => flag(count == 2),
            Path::Uses3To4 => flag((3..=4).contains(&count)),
            Path::Uses5Up => flag(count >= 5),
            Path::Rarity => r,
            Path::RaritySquared => r * r,
            Path::RaritySameSentence => r * flag(gap == 0),
            Path::RarityGap1 => r * flag(gap == 1),
            Path::BaseLogp => b,
            Path::BaseLogpSameSentence => b * flag(gap == 0),
            Path::LogDistance => ((at.length - u.last) as f64).ln(),
            Path::LastWord => flag(u.last + 1 == at.length),
            Path::PreviousWord => flag(u.last + 2 == at.length),
        }
    }
}

impl Reuse {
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
            || !(self.rarity_floor > 0.0 && self.rarity_floor < 1.0)
            || !declared(&self.gate)
            || !declared(&self.paths)
            || self.unknown.is_some_and(|u| u as usize >= self.width - 1)
        {
            return Err("invalid reuse policy or limits".into());
        }
        Ok(())
    }

    pub fn check(&self, width: usize) -> Result<(), ReadError> {
        self.check_policy()?;
        if width != self.width
            || self.rarity.len() != width
            || self
                .rarity
                .iter()
                .any(|r| !(0.0..=-self.rarity_floor.ln()).contains(r))
        {
            return Err("invalid reuse rarity table or width".into());
        }
        Ok(())
    }

    pub(crate) fn check_vocab(&self, vocab: &[String]) -> Result<(), ReadError> {
        self.check(vocab.len() + 1)?;
        if crate::spell::unknown_row(vocab) != self.unknown {
            return Err("the reuse policy names another unknown word".into());
        }
        Ok(())
    }

    pub(crate) fn allowance(&self) -> crate::compose::StepAllowance {
        let base = crate::compose::StepAllowance::STANDARD;
        crate::compose::StepAllowance {
            held_per_token: base.held_per_token.max(self.held_per_token()),
            ..base
        }
    }

    fn held_per_token(&self) -> u64 {
        (PER_TOKEN + self.paths.len()) as u64
    }

    /// The outcomes in neither branch.
    pub(crate) fn kept(&self) -> Vec<usize> {
        let unknown = self.unknown.map(|u| u as usize);
        unknown.into_iter().chain([self.width - 1]).collect()
    }

    fn sequence(&self, g: &Graph) -> Result<Vec<(NodeId, Symbol)>, ReadError> {
        let nodes = g.token_sequence().map_err(ReadError::Graph)?;
        if nodes.len() > self.max_tokens {
            return Err(ReadError::TokenLimit);
        }
        let end = self.width - 1;
        nodes
            .into_iter()
            .map(|n| {
                // END is the text's structure, not a word: nothing repeats it, and no edit takes it away
                if g.token(n).and_then(|t| usize::try_from(t).ok()) == Some(end) {
                    return Ok((n, Symbol::End));
                }
                match form_of(g, n) {
                    Ok(form) => Ok((n, Symbol::Word(form))),
                    Err(Unresolved::NoForm(_)) => Ok((n, Symbol::Unresolved)),
                    Err(e) => Err(ReadError::Identity(e)),
                }
            })
            .collect()
    }

    /// Every occurrence of a word that has, or had, an identity edge ([`super::Form::identities`]).
    pub(super) fn identities(&self, g: &Graph) -> Result<Vec<(NodeId, NodeId, bool)>, ReadError> {
        let known = |(n, symbol)| match symbol {
            Symbol::Word(form) => Some((n, form, true)),
            Symbol::Unresolved => detached_form(g, n).map(|form| (n, form, false)),
            Symbol::End => None,
        };
        Ok(self.sequence(g)?.into_iter().filter_map(known).collect())
    }

    /// The document's distinct words, and what the gate sees. A word outside the vocabulary is no outcome, so never
    /// a candidate.
    pub fn read(&self, g: &Graph, base: &[f64]) -> Result<Reading, ReadError> {
        if base.len() != self.width || self.rarity.len() != self.width {
            return Err("reuse row or rarity width".into());
        }
        if self.rows.width() != self.width {
            return Err("the reuse read has no row index of its composition".into());
        }
        let tokens = self.sequence(g)?;
        let mut uses: BTreeMap<NodeId, Uses> = BTreeMap::new();
        let mut unresolved = vec![];
        let mut at = Pending {
            length: tokens.len(),
            sentence: 0,
        };
        let mut begins = 0;
        for (i, (node, symbol)) in tokens.into_iter().enumerate() {
            match symbol {
                Symbol::End => {
                    at.sentence += 1;
                    begins = i + 1;
                }
                Symbol::Unresolved => unresolved.push(node),
                Symbol::Word(word) => {
                    let u = uses.entry(word).or_default();
                    u.nodes.push(node);
                    u.last = i;
                    u.sentence = at.sentence;
                }
            }
        }
        let distinct_words = uses.len();
        let mut candidates = Vec::with_capacity(uses.len());
        for (form, u) in uses {
            // a spelled word has a form but no vocabulary row: the base gives it no probability to raise, so its
            // uses are reported with those whose word is not known
            let Some(word) = self.rows.row(g, form) else {
                if g.surface(form).is_none() {
                    return Err("a form that names no row and no word".into());
                }
                unresolved.extend(u.nodes);
                continue;
            };
            let (rarity, base) = (self.rarity[word as usize], base[word as usize]);
            // a word the base rules out has no mass to raise, and the pooled row is no word
            if !base.is_finite() || self.unknown == Some(word) {
                continue;
            }
            let value = |p: &Weighted<Path>| p.evidence.value(&u, &at, rarity, base) / p.scale;
            let values = self.paths.iter().map(value).collect();
            candidates.push(Candidate {
                word,
                form,
                witnesses: u.nodes,
                values,
            });
        }
        candidates.sort_by_key(|c| c.word);
        let members: Vec<usize> = candidates.iter().map(|c| c.word as usize).collect();
        let branches = Branches::of(base, &members, &self.kept());
        let gate = branches.open().then(|| {
            let at = Position {
                native_odds: branches.odds(),
                distinct_words,
                in_sentence: at.length - begins,
            };
            let value = |w: &Weighted<Input>| w.evidence.value(&at) / w.scale;
            self.gate.iter().map(value).collect()
        });
        Ok(Reading {
            candidates,
            unresolved,
            branches,
            distinct_words,
            gate,
        })
    }

    fn combine(&self, base: &[f64], found: &Reading) -> Result<Vec<f64>, ReadError> {
        let Some(gate) = &found.gate else {
            return Ok(base.to_vec());
        };
        let score = |c: &Candidate| (c.word as usize, total(&self.paths, &c.values));
        let members: Vec<_> = found.candidates.iter().map(score).collect();
        let odds = total(&self.gate, gate);
        (found.branches)
            .decide(base.to_vec(), &members, &self.kept(), odds)
            .ok_or(ReadError::Invalid("the reuse read leaves no mass"))
    }

    pub fn predict(&self, g: &Graph, base: &[f64]) -> Result<Vec<f64>, ReadError> {
        self.combine(base, &self.read(g, base)?)
    }

    /// The row, the gate's contributions, and which uses gave each candidate which contribution.
    pub(crate) fn evidence(&self, g: &Graph, base: &[f64]) -> Result<(Vec<f64>, Value), ReadError> {
        let found = self.read(g, base)?;
        let row = self.combine(base, &found)?;
        let gate = found.gate.as_ref().map(|values| {
            json!({"log_odds": total(&self.gate, values), "terms": terms(&self.gate, values),
                "base_log_odds": found.branches.odds(), "distinct_words": found.distinct_words,
                "beyond_fit": found.distinct_words > self.fitted_words})
        });
        let candidate = |c: &Candidate| {
            json!({"word": c.word, "form": c.form, "witnesses": c.witnesses,
                "score": total(&self.paths, &c.values), "terms": terms(&self.paths, &c.values)})
        };
        let candidates: Vec<Value> = found.candidates.iter().map(candidate).collect();
        Ok((
            row,
            json!({"form": FORM, "gate": gate, "candidates": candidates, "unresolved": found.unresolved}),
        ))
    }
}

impl Operator for Reuse {
    fn content(&self) -> Id {
        let mut h = Sha256::new();
        h.update(serde_json::to_vec(&(NAME, self)).expect("a plain policy serialises"));
        self.rarity.iter().for_each(|r| h.update(r.to_le_bytes()));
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
        (self.max_tokens * (1 + self.paths.len()) + 2 * self.width) as u64
    }
    fn physical(&self, g: &Graph) -> Physical {
        let n = g.token_nodes().len() as u64;
        Physical {
            nodes_read: 4 * n,
            held: n * self.held_per_token() + 2 * self.width as u64,
        }
    }
}

#[cfg(test)]
#[path = "reuse_tests.rs"]
mod tests;

/// Reals travel as their shortest exact decimal string.
mod decimal {
    use serde::{de::Error, Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(x: &f64, s: S) -> Result<S::Ok, S::Error> {
        format!("{x:?}").serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        String::deserialize(d)?.parse().map_err(D::Error::custom)
    }
}
