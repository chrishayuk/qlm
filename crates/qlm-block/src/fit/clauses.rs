//! The weights of the clause read ([`crate::clause_read`]) over a frozen checkpoint, with or without an occurrence
//! read below it. EXPERIMENT (21 Dec 2026).
//!
//! Both steps are fitted at the positions whose next word stands in exactly one earlier clause, read from the text
//! alone. Step 1 learns which clause that is. Step 2 then learns how far the clause's log probability should move the
//! words' shares of what the row gives them together. Each step is convex in its own weights; the row and, for step 2,
//! the clause probabilities are frozen, so no gradient reaches them.
mod control;
mod loss;
mod parent;

pub use control::Control;
pub use loss::{clause_weights, word_weight, Position};
pub use parent::Parent;

use super::base::{decimals, outcome, Split};
use super::corpus;
use super::native::{self, Estimate, Limits, Progress};
use super::reuse::Scaled;
use crate::clause_read::{ClauseRead, Evidence, Source};
use crate::sections::native::MODEL_PROVENANCE;
use crate::sections::{write_native, CompositionStage, NativeModel};
use qlm_format::native::{HASH_POPULATION, POLICIES};
use qlm_format::{sha256_hex, NativeHashes};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path as File, PathBuf};

const WRITER: &str = concat!("qlm-block/fit/clauses ", env!("CARGO_PKG_VERSION"));

/// Text to fit on: whole documents of a split from its start, and their share of the weight.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Text {
    pub split: Split,
    pub take: usize,
    /// The weight of this text's positions together, against the other texts'.
    pub share: f64,
}

/// The most frequent `words` of a text count as common.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Common {
    pub words: usize,
    pub text: Split,
}

/// Everything the fit depends on, apart from the engine.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub parent: PathBuf,
    /// The id the caller expects of the parent.
    pub parent_id: String,
    pub texts: Vec<Text>,
    /// Documents with more positions than this are left out of the fit; the record says how many.
    pub longest: usize,
    /// The longest document, in Tokens, the fitted read accepts.
    pub max_tokens: usize,
    /// The words that start a clause. Supplied knowledge, recorded as such.
    pub cuts: Vec<String>,
    pub common: Common,
    pub clause: Vec<Scaled<Evidence>>,
    pub word: Scaled<Source>,
    pub ridge: f64,
    /// `values` bounds the stored evidence values and members of every position.
    pub limits: Limits,
}

#[derive(Debug)]
pub enum Refusal {
    Format(qlm_format::Error),
    Parent {
        expected: String,
        found: String,
    },
    /// The parent already has a clause read, or is no native checkpoint.
    Composition(&'static str),
    Corpus(corpus::Refusal),
    TooFewStories {
        asked: usize,
        found: usize,
    },
    /// A cut that is no word of the vocabulary.
    Cut(String),
    /// No text, or a share that is not a positive number.
    Shares,
    Words(String),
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
            Self::Corpus(e) => write!(f, "text: {e:?}"),
            Self::TooFewStories { asked, found } => {
                write!(
                    f,
                    "the split has {found} documents; the request takes {asked}"
                )
            }
            Self::Cut(w) => write!(f, "the cut {w:?} is not in the vocabulary"),
            Self::Shares => write!(f, "each text needs a positive share of the weight"),
            Self::Words(e) => write!(f, "word counts: {e}"),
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

/// One step of the read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Step {
    Clause,
    Word,
}

/// Both steps' fits and the documents that were too long for them.
pub struct Estimates {
    pub clause: Estimate,
    pub word: Estimate,
    pub left_out: usize,
}

impl Estimates {
    pub fn outcomes(&self) -> Value {
        json!({"clause": outcome(&self.clause), "word": outcome(&self.word), "left_out": self.left_out})
    }
    /// `read` with these weights.
    pub fn read(&self, read: &ClauseRead) -> ClauseRead {
        let mut out = read.clone();
        for (e, &w) in out.clause.iter_mut().zip(&self.clause.parameters) {
            e.weight = w;
        }
        out.word.weight = self.word.parameters[0];
        out
    }
}

/// Fit both steps over an open parent, with the shared words where `control` puts them.
pub fn estimate(
    parent: &Parent,
    request: &Request,
    control: Control,
    cancel: &dyn Fn() -> bool,
    report: &dyn Fn(Step, Progress),
) -> Result<Estimates> {
    let shares = || request.texts.iter().map(|t| t.share);
    if request.texts.is_empty() || shares().any(|s| !(s.is_finite() && s > 0.0)) {
        return Err(Refusal::Shares);
    }
    let all: f64 = shares().sum();
    let (mut rows, mut left_out) = (vec![], 0);
    for t in &request.texts {
        let mut docs = parent.documents(&t.split, 0, t.take, cancel)?;
        let positions = |d: &Vec<Vec<u32>>| d.iter().map(|s| s.len() + 1).sum::<usize>();
        docs.retain(|d| positions(d) <= request.longest);
        left_out += t.take - docs.len();
        let mut found = parent.observe(&docs, control, request.limits.values)?;
        let each = t.share / all / found.len() as f64;
        found.iter_mut().for_each(|p| p.weight = each);
        rows.append(&mut found);
    }
    let (ridge, limits) = (request.ridge, request.limits);
    let progress = |p| report(Step::Clause, p);
    let clause = clause_weights(
        &rows,
        parent.read.clause.len(),
        ridge,
        limits,
        cancel,
        &progress,
    )
    .map_err(Refusal::Fit)?;
    let scale = parent.read.word.scale;
    let progress = |p| report(Step::Word, p);
    let word = word_weight(
        &rows,
        &clause.parameters,
        scale,
        ridge,
        limits,
        cancel,
        &progress,
    )
    .map_err(Refusal::Fit)?;
    Ok(Estimates {
        clause,
        word,
        left_out,
    })
}

/// A fitted read and its parent, not yet saved.
pub struct Fitted {
    parent: Parent,
    request: Request,
    pub estimates: Estimates,
}

pub fn fit(
    request: Request,
    cancel: &dyn Fn() -> bool,
    report: &dyn Fn(Step, Progress),
) -> Result<Fitted> {
    let mut parent = Parent::open(&request, cancel)?;
    let estimates = estimate(&parent, &request, Control::None, cancel, report)?;
    parent.read = estimates.read(&parent.read);
    Ok(Fitted {
        parent,
        request,
        estimates,
    })
}

impl Fitted {
    pub fn read(&self) -> &ClauseRead {
        &self.parent.read
    }

    /// Write the parent's model and sections with the read added, and return the new checkpoint's id.
    pub fn save(&self, out: &File, engine: String, created: &str) -> Result<String> {
        let (checkpoint, sections) = (&self.parent.checkpoint, &self.parent.sections);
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
        let texts: Vec<Value> = (r.texts.iter())
            .map(|t| json!({"role": t.split.role, "take": t.take, "share": t.share}))
            .collect();
        let mut sources: Vec<Value> = r.texts.iter().map(|t| t.split.record()).collect();
        sources.push(r.common.text.record());
        let settings = json!({"texts": texts, "longest": r.longest, "ridge": r.ridge, "limits": r.limits,
            "cuts": {"words": r.cuts, "origin": self.read().cuts.origin},
            "common": {"words": r.common.words, "role": r.common.text.role}, "links": "letters only"});
        provenance.insert(
            crate::clause_read::NAME.into(),
            json!({"writer": WRITER, "sources": sources, "parent": checkpoint.id, "experiment": true,
                "identity": crate::lexical::FORM, "settings": decimals(settings),
                "fit": decimals(self.estimates.outcomes())}),
        );
        let mut joint = sections.clone();
        joint.clauses = Some(self.read().clone());
        joint.composition.push(CompositionStage::Clauses);
        let model = NativeModel::of_checkpoint(checkpoint, sections)?;
        let mut seen = vec![population];
        seen.extend((r.texts.iter()).map(|t| json!([t.split.role, t.split.sha256])));
        let hashes = NativeHashes {
            engine,
            population: sha256_hex(json!(seen).to_string().as_bytes()),
        };
        let deps = &[];
        let id = write_native(
            &model,
            &joint,
            policies,
            &provenance,
            deps,
            &hashes,
            crate::sections::EntryPoint::ClauseTask,
            out,
            created,
        )?;
        Ok(id)
    }
}
