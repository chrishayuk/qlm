//! Bounded forward minimum-description-length selection. The same observed
//! prefix graph and occurrence selection serve every candidate. No model,
//! ledger or policy decisions are input to the search.
use super::native::scalar::minimum_by;
use crate::occurrence::{
    Condition, Observation, Policy, Read, ReadError, Rule, ADDRESSES, CONTEXT, EMPIRICAL, END_MASS,
    NAME, PATH_LIMIT, RESIDUAL, RULE_LIMIT, SIDE, SPELLING, TOKEN_LIMIT, WEIGHTS,
};
use crate::saved::{self, digest_of, name_of, provenance::BASE, Made, Maker};
use crate::sections::{CompositionStage, Sections, COMPOSITION};
use crate::attention::{Candidates, Selection, Weighting};
use crate::{Addressing, Arm, AttentionConfig, Composition, Embeddings, Model, Readout, Relevance};
use knotrail::Pin;
use serde::Serialize;
use serde_json::json;
use std::{collections::BTreeMap, path::Path};

const WRITER: &str = "occurrence-read/1";

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Limits {
    pub documents: usize,
    pub tokens: usize,
    pub paths: usize,
    pub trials: usize,
    pub rules: usize,
    pub positions: usize,
    pub symbols: usize,
}
#[derive(Debug, PartialEq)]
pub enum Refusal {
    Limit(&'static str),
    Empty,
    Cancelled,
    InvalidPrior,
    Engine(String),
    Encoding(crate::spell::EncodeError),
    Read(ReadError),
    Sink,
}
type Result<T> = std::result::Result<T, Refusal>;
impl From<ReadError> for Refusal {
    fn from(e: ReadError) -> Self {
        match e {
            ReadError::Graph(crate::state::StateError::Budget("walk paths")) => {
                Self::Limit("paths")
            }
            ReadError::TokenLimit => Self::Limit("tokens"),
            other => Self::Read(other),
        }
    }
}
impl From<String> for Refusal {
    fn from(e: String) -> Self {
        Self::Engine(e)
    }
}
impl From<saved::Refusal> for Refusal {
    fn from(e: saved::Refusal) -> Self {
        Self::Engine(e.to_string())
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct Trial {
    pub ordinal: usize,
    pub round: usize,
    pub stage: &'static str,
    pub policy: Policy,
    pub loss: f64,
    pub bits: usize,
}
impl Trial {
    fn cost(&self) -> f64 {
        self.loss + self.bits as f64
    }
}
// WRRU-004-D description code. Fixed header = length (32), family
// (2), rule count (5), veto flag (1). Rule = kind, address, weight.
// Veto = kind and producer. Context position needs two bits.
const HEADER_BITS: usize = 32 + 2 + 5 + 1;
const RULE_BITS: usize = 2 + 6 + 2;
const VETO_BITS: usize = 2 + 5;
const BACK_BITS: usize = 2;

/// Charge a deterministic compact count table independent of the serializer.
/// Braces, comma separators, quoted UTF-8 keys, colon and unsigned decimal counts.
fn count_bits(counts: &BTreeMap<String, usize>) -> usize {
    let mut bytes = 2 + counts.len().saturating_sub(1);
    for (word, &count) in counts {
        bytes += 3 + count.checked_ilog10().unwrap_or(0) as usize + 1;
        bytes += word
            .bytes()
            .map(|b| match b {
                b'"' | b'\\' | 8 | 9 | 10 | 12 | 13 => 2,
                0..=31 => 6,
                _ => 1,
            })
            .sum::<usize>();
    }
    HEADER_BITS + 8 * bytes
}
struct Search<'a> {
    obs: Vec<(Observation, usize, Vec<f64>)>,
    bits: usize,
    symbols: usize,
    limits: Limits,
    trials: usize,
    cancel: &'a dyn Fn() -> bool,
    record: &'a mut dyn FnMut(&Trial) -> bool,
}
impl Search<'_> {
    fn score(&mut self, p: Policy, stage: &'static str) -> Result<Trial> {
        if self.trials >= self.limits.trials {
            return Err(Refusal::Limit("trials"));
        }
        let mut loss = 0.;
        for (obs, y, base) in &self.obs {
            if (self.cancel)() {
                return Err(Refusal::Cancelled);
            }
            let row = obs.predict(&p, &WEIGHTS, base, |_| {})?;
            loss -= row[*y] / std::f64::consts::LN_2;
        }
        if !loss.is_finite() || loss < 0. {
            return Err(Refusal::InvalidPrior);
        }
        // Kind, address and weight. A trigger adds recency and a lexical id.
        let literal = (usize::BITS - (self.symbols - 1).leading_zeros()) as usize;
        let bits = self.bits
            + p.rules
                .iter()
                .map(|r| RULE_BITS + usize::from(r.when.is_some()) * (BACK_BITS + literal))
                .sum::<usize>()
            + usize::from(p.veto.is_some()) * (VETO_BITS + BACK_BITS + literal);
        self.trials += 1;
        let t = Trial {
            ordinal: self.trials,
            round: match stage {
                "empty" | "plain" => 0,
                "add" => p.rules.len() - 1,
                "drop" => p.rules.len() + 1,
                _ => p.rules.len(),
            },
            stage,
            policy: p,
            loss,
            bits,
        };
        if !(self.record)(&t) {
            return Err(Refusal::Sink);
        }
        Ok(t)
    }
    fn additions(&mut self, p: &Policy, first: bool) -> Result<Trial> {
        minimum_by(
            |offer| {
                for address in 0..ADDRESSES {
                    for weight in 0..WEIGHTS.len() {
                        let n = if first { 1 } else { CONTEXT * self.symbols };
                        for i in 0..n {
                            let when = (!first).then_some(Condition {
                                back: i / self.symbols,
                                symbol: (i % self.symbols) as u32,
                            });
                            let mut candidate = p.clone();
                            candidate.rules.push(Rule {
                                address,
                                weight,
                                when,
                            });
                            offer(self.score(candidate, if first { "plain" } else { "add" })?)?;
                        }
                    }
                }
                Ok(())
            },
            Trial::cost,
            || Refusal::InvalidPrior,
        )?
        .ok_or(Refusal::Empty)
    }
    fn run(&mut self) -> Result<(Trial, &'static str)> {
        let mut winner = self.score(Policy::default(), "empty")?;
        let mut cur = self.additions(&Policy::default(), true)?;
        loop {
            // The incumbent comes first on ties. Drops are recorded controls
            // and never enter the choice, even when cheaper than every veto.
            winner = minimum_by(
                |offer| {
                    offer(winner)?;
                    offer(cur.clone())?;
                    for target in 0..cur.policy.rules.len() {
                        for back in 0..CONTEXT {
                            for symbol in 0..self.symbols {
                                let mut p = cur.policy.clone();
                                p.veto = Some((
                                    target,
                                    Condition {
                                        back,
                                        symbol: symbol as u32,
                                    },
                                ));
                                offer(self.score(p, "veto")?)?;
                            }
                        }
                        let mut p = cur.policy.clone();
                        p.rules.remove(target);
                        self.score(p, "drop")?;
                    }
                    Ok(())
                },
                Trial::cost,
                || Refusal::InvalidPrior,
            )?
            .ok_or(Refusal::Empty)?;
            if cur.policy.rules.len() == self.limits.rules {
                return Err(Refusal::Limit("rules"));
            }
            let next = self.additions(&cur.policy, false)?;
            if next.cost() >= cur.cost() {
                return Ok((winner, "local_exhaustion"));
            }
            cur = next;
        }
    }
}
pub struct Acquired {
    made: Made,
    pub trials: usize,
    pub winner: Trial,
    pub stop: &'static str,
}
impl Acquired {
    /// The acquired model, not yet saved.
    pub fn made(&self) -> &Made {
        &self.made
    }
    /// Publish it in a new repository at `out` and name its revision. Refuses an existing `out`, leaving it untouched.
    pub fn save(&self, out: &Path, by: Maker<'_>) -> Result<Pin> {
        Ok(self.made.save(out, by)?)
    }
}

/// The distances at which address bands begin. This base attends to nothing, so no answer depends on them.
const BANDS: [usize; 3] = [1, 3, 7];

/// A bias-only F0 readout. Its empirical prior reserves one class for
/// unenumerated spellings. No inherited parameters or attention.
fn base(counts: &BTreeMap<String, usize>) -> Result<(Model, Vec<String>)> {
    let total = counts.values().sum::<usize>() as f64;
    let mut rest = SPELLING;
    let mut vocab = Vec::new();
    let mut prior = Vec::new();
    for (word, &count) in counts.iter().filter(|(w, _)| !w.is_empty()) {
        let spelling = crate::occurrence::spelling_mass(word);
        rest -= spelling;
        prior.push((spelling + EMPIRICAL * count as f64 / total).ln());
        vocab.push(word.clone());
    }
    if rest <= 0. {
        return Err(Refusal::InvalidPrior);
    }
    vocab.push(RESIDUAL.into());
    prior.push(rest.ln());
    prior.push((END_MASS + EMPIRICAL * counts[""] as f64 / total).ln());
    let n = prior.len();
    let mut weights = vec![0.; n];
    weights.extend(prior);
    let model = Model {
        id: String::new(),
        derivation: None,
        arm: Arm {
            attention: false,
            memory: false,
        },
        v: vocab.len(),
        embed: Embeddings::dense(1, vec![0.; n + 1]),
        values: None,
        address: Addressing {
            q1: 1,
            eq1: vec![0.; n + 1],
            bands: BANDS,
        },
        relevance: Relevance {
            m: vec![0.],
            bb: [0.; 4],
            qb: None,
        },
        top: 1,
        // the base attends to nothing: every word is read alike
        attention: AttentionConfig {
            candidates: Candidates::default(),
            selection: Selection::PositiveTopK(1),
            weighting: Weighting::Damped,
        },
        memory: None,
        readout: Readout {
            din: 1,
            v1: n,
            w: weights,
        },
    };
    Ok((model, vocab))
}
pub fn acquire(
    raw: &str,
    limits: Limits,
    cancel: &dyn Fn() -> bool,
    record: &mut dyn FnMut(&Trial) -> bool,
) -> Result<Acquired> {
    if !(1..=RULE_LIMIT).contains(&limits.rules)
        || !(1..=TOKEN_LIMIT).contains(&limits.tokens)
        || !(1..=PATH_LIMIT).contains(&limits.paths)
        || limits.symbols > u16::MAX as usize
    {
        return Err(Refusal::Limit("codec"));
    }
    let segmentation = crate::TextLayer::closed_named(Vec::new(), crate::TextLayer::DOCUMENT_1)?;
    let mut counts = BTreeMap::new();
    let mut docs = vec![];
    let mut positions = 0;
    for line in raw.lines() {
        if cancel() {
            return Err(Refusal::Cancelled);
        }
        if docs.len() >= limits.documents {
            return Err(Refusal::Limit("documents"));
        }
        let words = segmentation.tokens(line);
        if words.is_empty() {
            return Err(Refusal::Empty);
        }
        positions += words.len() + 1;
        if words.len() > limits.tokens || positions > limits.positions {
            return Err(Refusal::Limit("positions"));
        }
        for w in &words {
            *counts.entry(w.clone()).or_insert(0) += 1;
            if counts.len() > limits.symbols {
                return Err(Refusal::Limit("symbols"));
            }
        }
        docs.push(line);
    }
    if docs.is_empty() {
        return Err(Refusal::Empty);
    }
    counts.insert(String::new(), docs.len());
    let population = digest_of(raw.as_bytes());
    let (model, words) = base(&counts)?;
    let fit = fit_documents(
        &model,
        &words,
        Sections::default(),
        docs,
        limits,
        count_bits(&counts),
        cancel,
        record,
    )?;
    let mut made = Made {
        model,
        sections: Sections {
            occurrences: Some(fit.read.into()),
            composition: vec![CompositionStage::Occurrences],
            ..Default::default()
        },
        words,
        records: BTreeMap::new(),
        population,
        label: None,
        earlier: vec![],
    };
    let source = json!({"path": "corpus", "sha256": name_of(&population)});
    let record = json!({"writer": WRITER, "sources": [source], "limits": limits});
    for part in [BASE, NAME, COMPOSITION] {
        made.learned(part, &record)?;
    }
    Ok(Acquired {
        made,
        trials: fit.trials,
        winner: fit.winner,
        stop: fit.stop,
    })
}

mod composed;
use composed::fit_documents;
pub use composed::{fit_on, Estimate};

#[cfg(test)]
#[path = "occurrence_tests.rs"]
mod tests;
