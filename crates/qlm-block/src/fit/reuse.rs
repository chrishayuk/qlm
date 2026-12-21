//! The weights of the count-and-recency read ([`crate::occurrence::Reuse`]) over a frozen checkpoint.
//!
//! Each position's row and candidates come from a live composed session and from the read's own reader, so the fit
//! and the model compute the same thing. The parent's distribution enters as a frozen offset: the loss is convex in
//! the weights, which are the only parameters, and no gradient reaches the parent.
use super::base::Split;
use super::corpus::{self, Documents};
use super::native::{self, minimize, Estimate, Limits, Progress};
use crate::occurrence::reuse::{Candidate, Path, Reuse, Weighted, UNKNOWN, VERSION};
use crate::sections::{native::MODEL_PROVENANCE, write_native, CompositionStage, NativeModel};
use crate::{ComposedSession, Composition, Model, Policy, Sections};
use qlm_format::native::{HASH_POPULATION, POLICIES};
use qlm_format::{sha256_hex, Checkpoint, NativeHashes};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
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
    pub paths: Vec<Path>,
    pub ridge: f64,
    /// `values` bounds the stored path values of every candidate of every position.
    pub limits: Limits,
}

#[derive(Debug)]
pub enum Refusal {
    Format(qlm_format::Error),
    Parent {
        expected: String,
        found: String,
    },
    /// The parent has no exact memory to take each word's rarity from, or already has an occurrence read.
    Composition(&'static str),
    Corpus(corpus::Refusal),
    TooFewStories {
        asked: usize,
        found: usize,
    },
    Session(String),
    Fit(native::Refusal),
}
impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Format(e) => write!(f, "{e}"),
            Self::Parent { expected, found } => {
                write!(f, "parent {found}, but the request expects {expected}")
            }
            Self::Composition(e) => write!(f, "parent: {e}"),
            Self::Corpus(e) => write!(f, "stories: {e:?}"),
            Self::TooFewStories { asked, found } => {
                write!(
                    f,
                    "the split has {found} stories; the request takes {asked}"
                )
            }
            Self::Session(e) => write!(f, "session: {e}"),
            Self::Fit(e) => write!(f, "weights: {e:?}"),
        }
    }
}
impl std::error::Error for Refusal {}
impl From<qlm_format::Error> for Refusal {
    fn from(e: qlm_format::Error) -> Self {
        Self::Format(e)
    }
}
type Result<T> = std::result::Result<T, Refusal>;

/// What the next word was, from the document's own history.
#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// Used only in earlier sentences.
    Earlier,
    SameSentence,
    First,
    End,
}

/// One candidate at one position: the parent's probability of it and its path values.
pub struct Choice {
    pub base: f64,
    pub values: Vec<f64>,
}

pub struct Position {
    pub document: usize,
    pub kind: Kind,
    /// The parent's log-probability of the word that came.
    pub target: f64,
    pub hit: Option<usize>,
    pub candidates: Vec<Choice>,
}

/// A parent checkpoint opened for the fit, and the unfitted read over it.
pub struct Parent {
    checkpoint: Checkpoint,
    sections: Sections,
    model: Model,
    composition: Composition,
    pub read: Reuse,
}

impl Parent {
    pub fn open(request: &Request) -> Result<Self> {
        let checkpoint = Checkpoint::open(&request.parent)?;
        if checkpoint.id != request.parent_id {
            return Err(Refusal::Parent {
                expected: request.parent_id.clone(),
                found: checkpoint.id,
            });
        }
        let sections = Sections::from_checkpoint(&checkpoint)?;
        if sections.occurrences.is_some() {
            return Err(Refusal::Composition("it already has an occurrence read"));
        }
        let memory = sections
            .exact
            .as_ref()
            .ok_or(Refusal::Composition("it has no exact memory"))?;
        let unknown = checkpoint.vocab.iter().position(|w| w == UNKNOWN);
        let mut rarity: Vec<f64> = (memory.unigram().iter())
            .map(|p| -p.max(request.rarity_floor).ln())
            .collect();
        if let Some(u) = unknown {
            rarity[u] = 0.0; // never a candidate: its row pools many words
        }
        let read = Reuse {
            version: VERSION,
            text: crate::spell::SENTENCES_1.into(),
            width: checkpoint.vocab.len() + 1,
            unknown: unknown.map(|u| u as u32),
            max_tokens: request.max_tokens,
            rarity_floor: request.rarity_floor,
            paths: (request.paths.iter())
                .map(|&path| Weighted { path, weight: 0.0 })
                .collect(),
            rarity,
            rows: crate::lexical::Rows::of(checkpoint.vocab.len() + 1).into(),
        };
        read.check(checkpoint.vocab.len() + 1)
            .map_err(|e| Refusal::Session(e.to_string()))?;
        let composition = Composition::from_sections(sections.clone(), &checkpoint.vocab)
            .map_err(Refusal::Session)?;
        let model = Model::from_checkpoint_base_only(&checkpoint)?;
        Ok(Self {
            checkpoint,
            sections,
            model,
            composition,
            read,
        })
    }

    pub fn stories(
        &self,
        split: &Split,
        skip: usize,
        take: usize,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Documents> {
        let docs = corpus::documents(&split.source(), &self.checkpoint.vocab, cancel)
            .map_err(Refusal::Corpus)?;
        let found = docs.len();
        let docs: Documents = docs.into_iter().skip(skip).take(take).collect();
        if docs.len() < take {
            return Err(Refusal::TooFewStories {
                asked: skip + take,
                found,
            });
        }
        Ok(docs)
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
        let end = self.model.end() as u32;
        let size = doc.iter().map(|s| s.len() + 1).sum();
        let mut session: ComposedSession<&Model> = self
            .composition
            .session(&self.model, Policy::Threshold, size)
            .map_err(Refusal::Session)?;
        let mut out = Vec::with_capacity(size);
        let words = doc.iter().flat_map(|s| {
            s.iter()
                .copied()
                .chain([end])
                .enumerate()
                .map(move |(i, t)| (&s[..i], t))
        });
        for (here, t) in words {
            let row = session.next_log_probs().map_err(Refusal::Session)?;
            let found = self
                .read
                .candidates(&session.document().graph(), &row)
                .map_err(|e| Refusal::Session(e.to_string()))?
                .candidates;
            let added = found.len() * self.read.paths.len();
            if held.fetch_add(added, Ordering::Relaxed) + added > limit {
                return Err(Refusal::Fit(native::Refusal::Limit));
            }
            let hit = found.iter().position(|c| c.word == t);
            out.push(Position {
                document,
                kind: match hit {
                    _ if t == end => Kind::End,
                    None => Kind::First,
                    Some(_) if here.contains(&t) => Kind::SameSentence,
                    Some(_) => Kind::Earlier,
                },
                target: row[t as usize],
                hit,
                candidates: found.into_iter().map(|c| choice(c, &row)).collect(),
            });
            session
                .push_unscored_from(t, qlm_wgraph::Mode::Observed)
                .map_err(Refusal::Session)?;
        }
        Ok(out)
    }
}

fn choice(c: Candidate, row: &[f64]) -> Choice {
    Choice {
        base: row[c.word as usize].exp(),
        values: c.values,
    }
}

/// The control: the same positions, with each one's path values moved to other candidates (a fixed rotation).
pub fn shuffle(rows: &mut [Position]) {
    for p in rows {
        let n = p.candidates.len();
        let mut values: Vec<_> = (p.candidates.iter_mut())
            .map(|c| std::mem::take(&mut c.values))
            .collect();
        values.rotate_left(if n > 1 { n / 2 } else { 0 });
        for (c, v) in p.candidates.iter_mut().zip(values) {
            c.values = v;
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Position {
    /// The mass each candidate has after the read, before normalisation, and the total mass.
    fn masses(&self, weights: &[f64]) -> (Vec<f64>, f64) {
        let raised = |c: &Choice| c.base * dot(weights, &c.values).exp();
        let raised: Vec<f64> = self.candidates.iter().map(raised).collect();
        let used: f64 = self.candidates.iter().map(|c| c.base).sum();
        let total = (1.0 - used).max(0.0) + raised.iter().sum::<f64>();
        (raised, total)
    }

    /// The read's probability that the next word is one the document has used.
    pub fn reuse(&self, weights: &[f64]) -> f64 {
        let (raised, total) = self.masses(weights);
        raised.iter().sum::<f64>() / total
    }

    pub fn log_prob(&self, weights: &[f64]) -> f64 {
        let score = |h: usize| dot(weights, &self.candidates[h].values);
        self.target + self.hit.map_or(0.0, score) - self.masses(weights).1.ln()
    }

    /// Adds this position's gradient of the negative log-probability to `g`, and returns that loss.
    fn credit(&self, weights: &[f64], g: &mut [f64]) -> f64 {
        let (raised, total) = self.masses(weights);
        let mut add = |c: &Choice, by: f64| {
            g.iter_mut().zip(&c.values).for_each(|(g, v)| *g += by * v);
        };
        for (c, e) in self.candidates.iter().zip(&raised) {
            add(c, e / total);
        }
        if let Some(h) = self.hit {
            add(&self.candidates[h], -1.0);
        }
        -self.log_prob(weights)
    }
}

const CHUNK: usize = 2048;

/// The weights that minimise the mean loss plus `ridge` times their squared length.
pub fn weights(
    rows: &[Position],
    paths: usize,
    ridge: f64,
    limits: Limits,
    cancel: &dyn Fn() -> bool,
    report: &dyn Fn(Progress),
) -> Result<Estimate> {
    let n = rows.len() as f64;
    let objective = |x: &[f64]| {
        // fixed chunks reduced in order: the result does not depend on the threads
        let parts: Vec<(f64, Vec<f64>)> = rows
            .par_chunks(CHUNK)
            .map(|chunk| {
                let mut g = vec![0.0; paths];
                let loss = chunk.iter().map(|p| p.credit(x, &mut g)).sum();
                (loss, g)
            })
            .collect();
        let (mut loss, mut g) = (0.0, vec![0.0; paths]);
        for (l, part) in parts {
            loss += l;
            g.iter_mut().zip(part).for_each(|(a, b)| *a += b);
        }
        for (g, x) in g.iter_mut().zip(x) {
            *g = *g / n + 2.0 * ridge * x;
        }
        Ok((loss / n + ridge * dot(x, x), g))
    };
    minimize(
        vec![0.0; paths],
        limits,
        rows.len(),
        cancel,
        report,
        objective,
    )
    .map_err(Refusal::Fit)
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
    let rows = parent.observe(&docs, request.limits.values)?;
    let estimate = weights(
        &rows,
        request.paths.len(),
        request.ridge,
        request.limits,
        cancel,
        report,
    )?;
    for (p, &w) in parent.read.paths.iter_mut().zip(&estimate.parameters) {
        p.weight = w;
    }
    Ok(Fitted {
        parent,
        request,
        estimate,
    })
}

impl Fitted {
    pub fn read(&self) -> &Reuse {
        &self.parent.read
    }

    /// Write the parent's model and sections with the read added, and return the new checkpoint's id.
    pub fn save(&self, out: &File, engine: String, created: &str) -> Result<String> {
        let Parent {
            checkpoint,
            sections,
            read,
            ..
        } = &self.parent;
        let recorded = |keys: &[&str]| {
            let mut v = checkpoint.manifest.get("provenance");
            for k in keys {
                v = v.and_then(|v| v.get(k));
            }
            v.cloned()
        };
        let native = Refusal::Composition("it is not a native checkpoint");
        let (Some(Value::Object(old)), Some(population), Some(policies), Some(_)) = (
            recorded(&["sections"]),
            recorded(&["hashes", HASH_POPULATION]),
            checkpoint.config(POLICIES).cloned(),
            recorded(&[MODEL_PROVENANCE]),
        ) else {
            return Err(native);
        };
        let mut provenance: BTreeMap<String, Value> = old.into_iter().collect();
        let r = &self.request;
        let settings = json!({"take": r.take, "ridge": r.ridge, "limits": r.limits});
        provenance.insert(
            crate::occurrence::NAME.into(),
            json!({
                "writer": WRITER, "sources": [r.stories.record()], "parent": checkpoint.id,
                "identity": crate::lexical::FORM, "settings": super::base::decimals(settings),
                "fit": super::base::decimals(super::base::outcome(&self.estimate)),
            }),
        );
        let mut joint = sections.clone();
        joint.occurrences = Some(read.clone().into());
        joint.composition.push(CompositionStage::Occurrences);
        let model = NativeModel::of_checkpoint(checkpoint, sections)?;
        let seen = json!([population, [r.stories.role, r.stories.sha256]]);
        let hashes = NativeHashes {
            engine,
            population: sha256_hex(seen.to_string().as_bytes()),
        };
        Ok(write_native(
            &model,
            &joint,
            policies,
            &provenance,
            &[],
            &hashes,
            out,
            created,
        )?)
    }
}
