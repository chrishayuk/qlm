//! The weights of the count-and-recency read ([`crate::occurrence::Reuse`]) over a frozen checkpoint.
//!
//! Each position's row, gate inputs and candidates come from a live composed session and from the read's own reader,
//! so the fit and the model compute the same thing.
mod loss;

pub(super) use loss::solve;
pub use loss::{shuffle, weights, Choice, Kind, Position, Step, Weights};

use super::base::Split;
use super::corpus::Documents;
use super::frozen::{fitted, session, unfitted, At, Frozen, Record, Result};
pub use super::frozen::{Refusal, Scaled};
use super::native::{self, Estimate, Limits, Progress};
use crate::occurrence::gate::Input;
use crate::occurrence::reuse::{Candidate, Path, Reuse, VERSION};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path as File, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

const WRITER: &str = concat!("qlm-block/fit/reuse ", env!("CARGO_PKG_VERSION"));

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
    pub gate: Vec<Scaled<Input>>,
    pub paths: Vec<Scaled<Path>>,
    pub ridge: f64,
    /// `values` bounds the stored path values of every candidate of every position.
    pub limits: Limits,
}

/// A parent checkpoint opened for the fit, and the unfitted read over it.
pub struct Parent {
    frozen: Frozen,
    pub read: Reuse,
}

impl Parent {
    pub fn open(request: &Request) -> Result<Self> {
        let frozen = Frozen::open(&request.parent, &request.parent_id)?;
        let width = frozen.width();
        let read = Reuse {
            version: VERSION,
            text: crate::spell::SENTENCES_1.into(),
            width,
            unknown: frozen.unknown(),
            max_tokens: request.max_tokens,
            rarity_floor: request.rarity_floor,
            gate: unfitted(&request.gate),
            paths: unfitted(&request.paths),
            fitted_words: 0,
            rarity: frozen.rarity(request.rarity_floor)?,
            rows: crate::lexical::Rows::of(width).into(),
        };
        read.check(width).map_err(session)?;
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
    pub fn observe(&self, docs: &Documents, values: usize) -> Result<Vec<Position>> {
        let held = AtomicUsize::new(0);
        let rows: Result<Vec<Vec<Position>>> = docs
            .par_iter()
            .enumerate()
            .map(|(document, doc)| self.document(document, doc, &held, values))
            .collect();
        Ok(rows?.into_iter().flatten().collect())
    }

    fn document(
        &self,
        document: usize,
        doc: &[Vec<u32>],
        held: &AtomicUsize,
        limit: usize,
    ) -> Result<Vec<Position>> {
        let mut out = Vec::new();
        self.frozen.walk(
            doc,
            |At {
                 g,
                 row,
                 here,
                 word: t,
             }| {
                let reading = self.read.read(g, row).map_err(session)?;
                let found = reading.candidates;
                let added = found.len() * self.read.paths.len() + self.read.gate.len();
                if held.fetch_add(added, Ordering::Relaxed) + added > limit {
                    return Err(Refusal::Fit(native::Refusal::Limit));
                }
                let hit = found.iter().position(|c| c.word == t);
                out.push(Position {
                    document,
                    kind: self.frozen.kind(t, here, hit.is_some()),
                    target: row[t as usize],
                    hit,
                    candidates: found.into_iter().map(|c| choice(c, row)).collect(),
                    distinct_words: reading.distinct_words,
                    gate: reading.gate,
                    branches: reading.branches,
                });
                Ok(())
            },
        )?;
        Ok(out)
    }
}

fn choice(c: Candidate, row: &[f64]) -> Choice {
    Choice {
        base: row[c.word as usize].exp(),
        values: c.values,
    }
}

/// A fitted read and its parent, not yet saved.
pub struct Fitted {
    parent: Parent,
    request: Request,
    pub gate: Estimate,
    pub words: Estimate,
}

pub fn fit(
    request: Request,
    cancel: &dyn Fn() -> bool,
    report: &dyn Fn(Step, Progress),
) -> Result<Fitted> {
    let mut parent = Parent::open(&request)?;
    let docs = parent.stories(&request.stories, 0, request.take, cancel)?;
    let rows = parent.observe(&docs, request.limits.values)?;
    let solve = |step, types: usize| {
        let (ridge, limits) = (request.ridge, request.limits);
        let progress = |p| report(step, p);
        weights(
            &rows,
            step,
            &vec![true; types],
            ridge,
            limits,
            cancel,
            &progress,
        )
        .map_err(Refusal::Fit)
    };
    let gate = solve(Step::Gate, request.gate.len())?;
    let words = solve(Step::Words, request.paths.len())?;
    let acts = rows.iter().filter(|p| p.gate.is_some());
    parent.read.fitted_words = acts.map(|p| p.distinct_words).max().unwrap_or(0);
    fitted(&mut parent.read.gate, &gate.parameters);
    fitted(&mut parent.read.paths, &words.parameters);
    Ok(Fitted {
        parent,
        request,
        gate,
        words,
    })
}

impl Fitted {
    pub fn read(&self) -> &Reuse {
        &self.parent.read
    }

    /// How each step's fit ended.
    pub fn outcomes(&self) -> Value {
        json!({Step::Gate.name(): super::base::outcome(&self.gate), Step::Words.name(): super::base::outcome(&self.words)})
    }

    pub fn weights(&self) -> Weights {
        Weights {
            gate: self.gate.parameters.clone(),
            words: self.words.parameters.clone(),
        }
    }

    /// Write the parent's model and sections with the read added, and return the new checkpoint's id.
    pub fn save(&self, out: &File, engine: String, created: &str) -> Result<String> {
        let r = &self.request;
        let settings = json!({"take": r.take, "ridge": r.ridge, "limits": r.limits});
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
