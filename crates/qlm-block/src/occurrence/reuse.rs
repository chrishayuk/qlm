//! A count-and-recency read over the document's own words: the second policy form of the occurrence read.
//!
//! Every distinct word the document has used is a candidate for the next word. For a candidate `w`,
//! `p(w)` is proportional to `base(w) · exp(Σ weight · path(w))`, and every other outcome keeps its base mass, so
//! "none of these" is the base's own remainder. The row is combined by [`Reduction::LogScore`]. A document with no
//! candidate leaves the row untouched.
//!
//! A path type counts once for a word however many occurrences witness it. The witnesses are kept in the evidence.
//!
//! A repeat that the model generated depends on the use it repeats, so it is not a further witness: it adds no count, no
//! recency and no link. A word the model generated and the document had not used is a use like any other. The words
//! just before the pending position are its context whoever wrote them.
//! With [`Path::BaseLogp`] the base enters as `base^(1 + weight / BASE_SCALE)`.
use super::{ReadError, NAME};
use crate::compose::author::produced;
use crate::compose::form_edit::detached_form;
use crate::cycle::selection::Reduction;
use crate::cycle::{Operator, Output, Physical};
use crate::lexical::{form_of, Rows, Unresolved};
use qlm_program::capability::Id;
use qlm_wgraph::{basics::NodeId, Graph};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::sync::Arc;

pub const VERSION: u32 = 2;
/// What evidence calls this policy form.
pub const FORM: &str = "count_and_recency";
/// The word every out-of-vocabulary surface shares: it says nothing about which word was used.
pub(crate) const UNKNOWN: &str = "<unk>";

// The encodings of version 2: each keeps its path near one, so one ridge suits every weight.
const RARITY_SCALE: f64 = 10.0;
const BASE_SCALE: f64 = 10.0;
const DISTANCE_SCALE: f64 = 5.0;
/// Words before an earlier occurrence that are compared with the words before the pending position.
const DEPTH: usize = 3;

/// What a candidate's uses in the document say about it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Path {
    /// The word was used.
    Used,
    /// Last used in this sentence, or one, two, or three to four sentences before it.
    SameSentence,
    Gap1,
    Gap2,
    Gap3To4,
    /// Used twice, three to four times, or more.
    Uses2,
    Uses3To4,
    Uses5Up,
    /// A use followed the same one, two or three words that come before the pending position.
    Link1,
    Link2,
    Link3,
    /// The share of the uses of the previous word that this word followed.
    LinkShare,
    /// Such a use, after the same one or two words, stands in this very sentence. Text rarely says a pair again
    /// before its sentence ends, and a link alone cannot tell the two cases apart.
    Link1SameSentence,
    Link2SameSentence,
    /// The word's surprise in the statistics text, alone and with other paths.
    Rarity,
    RaritySquared,
    RaritySameSentence,
    RarityGap1,
    RarityLink1,
    RarityLink1SameSentence,
    BaseLogp,
    BaseLogpSameSentence,
    LogDistance,
    LastWord,
    PreviousWord,
    SentenceStart,
}

/// One path type and its fitted weight.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Weighted {
    pub path: Path,
    #[serde(with = "decimal")]
    pub weight: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
    pub paths: Vec<Weighted>,
    /// Each outcome's surprise in nats in the statistics text (a checkpoint array).
    #[serde(skip)]
    pub rarity: Vec<f64>,
    /// The outcome each form names (from the width alone).
    #[serde(skip)]
    pub rows: Arc<Rows>,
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

/// What the document's words offer the pending position.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Found {
    /// The distinct words, in id order.
    pub candidates: Vec<Candidate>,
    /// Tokens whose word is not known.
    pub unresolved: Vec<NodeId>,
    /// Generated repeats: no witnesses of their own.
    pub dependent: Vec<NodeId>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Symbol {
    /// The word, by its form on the graph.
    Word(NodeId),
    End,
    /// No identity: not known to be the same word as any other occurrence.
    Unresolved,
}

impl Symbol {
    fn matches(self, other: Symbol) -> bool {
        self == other && self != Symbol::Unresolved
    }
}

#[derive(Default)]
struct Uses {
    nodes: Vec<NodeId>,
    last: usize,
    sentence: usize,
    links: [usize; DEPTH],
    /// The last sentence in which a use followed the same one, two or three words.
    linked_in: [Option<usize>; DEPTH],
}

/// The pending position, as a candidate sees it.
#[derive(Clone, Copy)]
struct Pending {
    length: usize,
    sentence: usize,
    starts: bool,
    followed: usize,
    /// The candidate is the last word before the position, or the one before that.
    last: bool,
    previous: bool,
}

fn flag(b: bool) -> f64 {
    f64::from(u8::from(b))
}

impl Path {
    /// Every path type of this version.
    pub const ALL: [Path; 26] = [
        Path::Used,
        Path::SameSentence,
        Path::Gap1,
        Path::Gap2,
        Path::Gap3To4,
        Path::Uses2,
        Path::Uses3To4,
        Path::Uses5Up,
        Path::Link1,
        Path::Link2,
        Path::Link3,
        Path::LinkShare,
        Path::Link1SameSentence,
        Path::Link2SameSentence,
        Path::Rarity,
        Path::RaritySquared,
        Path::RaritySameSentence,
        Path::RarityGap1,
        Path::RarityLink1,
        Path::RarityLink1SameSentence,
        Path::BaseLogp,
        Path::BaseLogpSameSentence,
        Path::LogDistance,
        Path::LastWord,
        Path::PreviousWord,
        Path::SentenceStart,
    ];

    /// Its name in checkpoints, requests and evidence.
    pub fn name(self) -> String {
        let v = serde_json::to_value(self).expect("a unit variant serialises");
        v.as_str().unwrap_or_default().into()
    }

    fn value(self, u: &Uses, at: &Pending, rarity: f64, base: f64) -> f64 {
        let gap = at.sentence - u.sentence;
        let count = u.nodes.len();
        let r = rarity / RARITY_SCALE;
        let b = base / BASE_SCALE;
        match self {
            Path::Used => 1.0,
            Path::SameSentence => flag(gap == 0),
            Path::Gap1 => flag(gap == 1),
            Path::Gap2 => flag(gap == 2),
            Path::Gap3To4 => flag((3..=4).contains(&gap)),
            Path::Uses2 => flag(count == 2),
            Path::Uses3To4 => flag((3..=4).contains(&count)),
            Path::Uses5Up => flag(count >= 5),
            Path::Link1 => flag(u.links[0] > 0),
            Path::Link2 => flag(u.links[1] > 0),
            Path::Link3 => flag(u.links[2] > 0),
            Path::LinkShare if at.followed == 0 => 0.0,
            Path::LinkShare => u.links[0] as f64 / at.followed as f64,
            Path::Link1SameSentence => flag(u.linked_in[0] == Some(at.sentence)),
            Path::Link2SameSentence => flag(u.linked_in[1] == Some(at.sentence)),
            Path::Rarity => r,
            Path::RaritySquared => r * r,
            Path::RaritySameSentence => r * flag(gap == 0),
            Path::RarityGap1 => r * flag(gap == 1),
            Path::RarityLink1 => r * flag(u.links[0] > 0),
            Path::RarityLink1SameSentence => r * flag(u.linked_in[0] == Some(at.sentence)),
            Path::BaseLogp => b,
            Path::BaseLogpSameSentence => b * flag(gap == 0),
            Path::LogDistance => ((at.length - u.last) as f64).ln() / DISTANCE_SCALE,
            Path::LastWord => flag(at.last),
            Path::PreviousWord => flag(at.previous),
            Path::SentenceStart => flag(at.starts),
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
        let distinct: std::collections::BTreeSet<_> = self.paths.iter().map(|p| p.path).collect();
        if self.version != VERSION
            || self.text != crate::spell::SENTENCES_1
            || self.width < 3
            || self.width > u32::MAX as usize
            || self.max_tokens == 0
            || !(self.rarity_floor > 0.0 && self.rarity_floor < 1.0)
            || self.paths.is_empty()
            || distinct.len() != self.paths.len()
            || self.paths.iter().any(|p| !p.weight.is_finite())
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
            || self.rows.len() != width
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
        let unknown = vocab.iter().position(|w| w == UNKNOWN);
        if unknown != self.unknown.map(|u| u as usize) {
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

    /// Values held for one Token at most: its place in the order, its use, and one value per path type.
    fn held_per_token(&self) -> u64 {
        (4 + 2 * DEPTH + self.paths.len()) as u64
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

    /// What the document's words offer. A word outside the vocabulary is a context like any other, but no outcome, so
    /// never a candidate.
    pub fn candidates(&self, g: &Graph, base: &[f64]) -> Result<Found, ReadError> {
        if base.len() != self.width || self.rarity.len() != self.width {
            return Err("reuse row or rarity width".into());
        }
        let tokens = self.sequence(g)?;
        let n = tokens.len();
        let mut uses: BTreeMap<NodeId, Uses> = BTreeMap::new();
        let mut found = Found::default();
        let mut at = Pending {
            length: n,
            sentence: 0,
            starts: tokens.last().is_none_or(|t| t.1 == Symbol::End),
            followed: 0,
            last: false,
            previous: false,
        };
        for (i, &(node, symbol)) in tokens.iter().enumerate() {
            let depth = (0..DEPTH)
                .take_while(|&d| i > d && tokens[i - 1 - d].1.matches(tokens[n - 1 - d].1))
                .count();
            let generated = g.provenance(node).is_some_and(|p| produced(p.mode));
            if let Symbol::Word(form) = symbol {
                if generated && uses.contains_key(&form) {
                    found.dependent.push(node);
                    continue;
                }
            }
            at.followed += usize::from(depth > 0);
            match symbol {
                Symbol::End => at.sentence += 1,
                Symbol::Unresolved => found.unresolved.push(node),
                Symbol::Word(word) => {
                    let u = uses.entry(word).or_default();
                    u.nodes.push(node);
                    u.last = i;
                    u.sentence = at.sentence;
                    u.links[..depth].iter_mut().for_each(|l| *l += 1);
                    u.linked_in[..depth].fill(Some(at.sentence));
                }
            }
        }
        for (form, u) in uses {
            let Some(word) = self.rows.row(g, form) else {
                if g.model_ref(form).is_some() {
                    return Err("a form of another vocabulary".into());
                }
                continue;
            };
            let base = base[word as usize];
            // a word the base rules out has no mass to raise
            if !base.is_finite() {
                continue;
            }
            let before = |d: usize| n > d && tokens[n - 1 - d].1 == Symbol::Word(form);
            let pending = Pending {
                last: before(0),
                previous: before(1),
                ..at
            };
            let rarity = self.rarity[word as usize];
            let value = |p: &Weighted| p.path.value(&u, &pending, rarity, base);
            found.candidates.push(Candidate {
                word,
                form,
                values: self.paths.iter().map(value).collect(),
                witnesses: u.nodes,
            });
        }
        found.candidates.sort_by_key(|c| c.word);
        Ok(found)
    }

    fn score(&self, c: &Candidate) -> f64 {
        self.paths
            .iter()
            .zip(&c.values)
            .map(|(p, v)| p.weight * v)
            .sum()
    }

    fn combine(&self, base: &[f64], candidates: &[Candidate]) -> Result<Vec<f64>, ReadError> {
        if candidates.is_empty() {
            return Ok(base.to_vec());
        }
        let terms = candidates.iter().map(|c| (c.word as usize, self.score(c)));
        Reduction::LogScore
            .apply(base.to_vec(), terms, None)
            .ok_or(ReadError::Invalid("the reuse read leaves no mass"))
    }

    pub fn predict(&self, g: &Graph, base: &[f64]) -> Result<Vec<f64>, ReadError> {
        self.combine(base, &self.candidates(g, base)?.candidates)
    }

    /// The row, and which uses gave each candidate which contribution.
    pub(crate) fn evidence(&self, g: &Graph, base: &[f64]) -> Result<(Vec<f64>, Value), ReadError> {
        let Found {
            candidates,
            unresolved,
            dependent,
        } = self.candidates(g, base)?;
        let row = self.combine(base, &candidates)?;
        let paths: Vec<Value> = candidates
            .iter()
            .map(|c| {
                let terms: BTreeMap<String, f64> = self
                    .paths
                    .iter()
                    .zip(&c.values)
                    .filter(|(_, v)| **v != 0.0)
                    .map(|(p, v)| (p.path.name(), p.weight * v))
                    .collect();
                json!({"word": c.word, "form": c.form, "witnesses": c.witnesses, "score": self.score(c), "terms": terms})
            })
            .collect();
        Ok((
            row,
            json!({"form": FORM, "candidates": paths, "unresolved": unresolved, "dependent": dependent}),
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
        (self.max_tokens * (DEPTH + self.paths.len()) + self.width) as u64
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
