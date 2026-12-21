//! The weights of the new-word read ([`crate::occurrence::NewWords`]) over a frozen checkpoint that holds the word
//! associations. The loss is which new word came, where a new word came; it is convex, and the base is a fixed offset.
use super::base::Split;
use super::corpus::Documents;
use super::frozen::{fitted, session, unfitted, At, Frozen, Record, Refusal, Result, Scaled};
use super::native::{self, Estimate, Limits, Progress};
use super::reuse::{solve, Kind};
use crate::occurrence::new_words::{Clue, Combine, Data, NewWords, VERSION};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::{Path as File, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const WRITER: &str = concat!("qlm-block/fit/new_words ", env!("CARGO_PKG_VERSION"));
/// Positions reduced together: each has a value for every new word.
const CHUNK: usize = 64;

/// Everything the fit depends on, apart from the engine.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub parent: PathBuf,
    /// The id the caller expects of the parent.
    pub parent_id: String,
    pub stories: Split,
    /// Whole stories of the split to fit on, from its start.
    pub take: usize,
    /// The longest document, in Tokens, the fitted read accepts.
    pub max_tokens: usize,
    /// The least probability a word counts as having in the statistics text.
    pub rarity_floor: f64,
    /// How many of the newest earlier words have a clue of their own.
    pub newest: usize,
    pub combine: Combine,
    pub clues: Vec<Scaled<Clue>>,
    pub ridge: f64,
    /// `values` bounds the stored values of every new word of every position fitted on.
    pub limits: Limits,
}

/// Whose words are the evidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Words {
    Own,
    /// The control: as many words of another story of the same set, in its own order.
    AnotherStory,
}

/// The new words at one position, where one came.
struct Choice {
    base: Vec<f64>,
    /// By clue, then by new word.
    values: Vec<Vec<f64>>,
    hit: usize,
    /// The log of the mass the new words share.
    mass: f64,
}

pub struct Position {
    pub document: usize,
    pub kind: Kind,
    /// The parent's log-probability of the word that came.
    pub target: f64,
    choice: Option<Choice>,
}

impl Choice {
    /// The read's log-probability of each new word among the new words.
    fn shares(&self, x: &[f64]) -> Vec<f64> {
        let mut s = self.base.clone();
        for (w, values) in x.iter().zip(&self.values).filter(|(w, _)| **w != 0.0) {
            s.iter_mut().zip(values).for_each(|(s, v)| *s += w * v);
        }
        let top = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total = top + s.iter().map(|s| (s - top).exp()).sum::<f64>().ln();
        s.iter_mut().for_each(|s| *s -= total);
        s
    }

    fn credit(&self, x: &[f64], g: &mut [f64]) -> f64 {
        let shares = self.shares(x);
        let p: Vec<f64> = shares.iter().map(|s| s.exp()).collect();
        for (g, values) in g.iter_mut().zip(&self.values) {
            let mean: f64 = p.iter().zip(values).map(|(p, v)| p * v).sum();
            *g += mean - values[self.hit];
        }
        -shares[self.hit]
    }
}

impl Position {
    /// The read's log-probability of the word that came.
    pub fn log_prob(&self, weights: &[f64]) -> f64 {
        (self.choice.as_ref()).map_or(self.target, |c| c.mass + c.shares(weights)[c.hit])
    }
}

/// The weights over these positions. A clue that is not `used` keeps weight zero.
pub fn weights(
    rows: &[Position],
    used: &[bool],
    ridge: f64,
    limits: Limits,
    cancel: &dyn Fn() -> bool,
    report: &dyn Fn(Progress),
) -> std::result::Result<Estimate, native::Refusal> {
    let rows: Vec<&Choice> = rows.iter().filter_map(|p| p.choice.as_ref()).collect();
    let credit = |c: &&Choice, x: &[f64], g: &mut [f64]| c.credit(x, g);
    solve(&rows, CHUNK, used, ridge, limits, cancel, report, credit)
}

/// A parent checkpoint opened for the fit, and the unfitted read over it.
pub struct Parent {
    frozen: Frozen,
    pub read: NewWords,
}

impl Parent {
    pub fn open(request: &Request) -> Result<Self> {
        let frozen = Frozen::open(&request.parent, &request.parent_id)?;
        let table = (frozen.sections.word_associations.as_ref())
            .ok_or(Refusal::Composition("it has no word associations"))?;
        let read = NewWords {
            version: VERSION,
            text: crate::spell::SENTENCES_1.into(),
            width: frozen.width(),
            unknown: frozen.unknown(),
            max_tokens: request.max_tokens,
            newest: request.newest,
            combine: request.combine,
            clues: unfitted(&request.clues),
            data: Data::new(frozen.rarity(request.rarity_floor)?, Arc::clone(table)).into(),
        };
        read.check(frozen.width()).map_err(session)?;
        Ok(Self { frozen, read })
    }

    pub fn stories(
        &self,
        split: &Split,
        skip: usize,
        take: usize,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Documents> {
        self.frozen.stories(split, skip, take, cancel)
    }

    /// Every position of `docs`, in document order, as the parent's session and the read see it.
    pub fn observe(&self, docs: &Documents, words: Words, values: usize) -> Result<Vec<Position>> {
        let lists: Vec<Vec<u32>> = match words {
            Words::Own => vec![],
            Words::AnotherStory => docs.iter().map(|d| self.evidence_words(d)).collect(),
        };
        let held = AtomicUsize::new(0);
        let rows: Result<Vec<Vec<Position>>> = (0..docs.len())
            .into_par_iter()
            .map(|document| {
                let mut out = vec![];
                self.frozen.walk(&docs[document], |at| {
                    out.push(self.position(document, at, &lists, (&held, values))?);
                    Ok(())
                })?;
                Ok(out)
            })
            .collect();
        Ok(rows?.into_iter().flatten().collect())
    }

    /// A story's words that are evidence, each once, in order.
    fn evidence_words(&self, doc: &[Vec<u32>]) -> Vec<u32> {
        let table = self.read.data.table().expect("checked at opening");
        let mut out = vec![];
        for &w in doc.iter().flatten() {
            if table.parts().evidence.get(w as usize) == Some(&true) && !out.contains(&w) {
                out.push(w);
            }
        }
        out
    }

    fn position(
        &self,
        document: usize,
        at: At,
        lists: &[Vec<u32>],
        (held, limit): (&AtomicUsize, usize),
    ) -> Result<Position> {
        let At { g, row, here, word } = at;
        let found = self.read.words(g).map_err(session)?;
        let used = found.used.contains(&(word as usize));
        let mut out = Position {
            document,
            kind: self.frozen.kind(word, here, used),
            target: row[word as usize],
            choice: None,
        };
        // the read leaves the base as it is where it knows nothing, and where no new word came
        if found.forms.is_empty() || out.kind != Kind::First {
            return Ok(out);
        }
        let outcomes = self.read.outcomes(&found, row);
        let Ok(hit) = outcomes.binary_search(&(word as usize)) else {
            return Ok(out);
        };
        let added = outcomes.len() * (self.read.clues.len() + 1);
        if held.fetch_add(added, Ordering::Relaxed) + added > limit {
            return Err(Refusal::Fit(native::Refusal::Limit));
        }
        let shares = if lists.is_empty() {
            self.read.shares(g).map_err(session)?
        } else {
            let (this, earlier) = (found.this_sentence.len(), found.earlier.len());
            let others = (1..lists.len()).map(|k| &lists[(document + k) % lists.len()]);
            // where no other story has as many words, the longest gives what it has
            let long = |d: &&Vec<u32>| d.len() >= this + earlier;
            let donor = others.clone().find(long).or(others.max_by_key(|d| d.len()));
            let words: Vec<u32> = donor.into_iter().flatten().copied().collect();
            let (before, after) = words.split_at(earlier.min(words.len()));
            (self.read).shares_of(&after[..this.min(after.len())], before)
        };
        let values = (self.read.values(&outcomes, &shares, row)).map_err(session)?;
        let base: Vec<f64> = outcomes.iter().map(|&o| row[o]).collect();
        out.choice = Some(Choice {
            mass: base.iter().map(|b| b.exp()).sum::<f64>().ln(),
            base,
            values,
            hit,
        });
        Ok(out)
    }
}

/// A fitted read and its parent, not yet saved.
pub struct Fitted {
    parent: Parent,
    request: Request,
    pub estimate: Estimate,
}

pub fn fit(
    request: Request,
    cancel: &dyn Fn() -> bool,
    report: &dyn Fn(Progress),
) -> Result<Fitted> {
    let mut parent = Parent::open(&request)?;
    let docs = parent.stories(&request.stories, 0, request.take, cancel)?;
    let rows = parent.observe(&docs, Words::Own, request.limits.values)?;
    let every = vec![true; request.clues.len()];
    let estimate = weights(&rows, &every, request.ridge, request.limits, cancel, report)
        .map_err(Refusal::Fit)?;
    fitted(&mut parent.read.clues, &estimate.parameters);
    Ok(Fitted {
        parent,
        request,
        estimate,
    })
}

impl Fitted {
    pub fn read(&self) -> &NewWords {
        &self.parent.read
    }

    /// How the fit ended.
    pub fn outcomes(&self) -> serde_json::Value {
        super::base::outcome(&self.estimate)
    }

    /// Write the parent's model and sections with the read added, and return the new checkpoint's id.
    pub fn save(&self, out: &File, engine: String, created: &str) -> Result<String> {
        let r = &self.request;
        let settings = json!({"take": r.take, "rarity_floor": r.rarity_floor, "ridge": r.ridge, "limits": r.limits});
        let record = Record {
            writer: WRITER,
            source: &r.stories,
            settings,
            outcomes: self.outcomes(),
        };
        (self.parent.frozen).save(
            self.parent.read.clone().into(),
            record,
            out,
            engine,
            created,
        )
    }
}
