//! The weights of the count-and-recency read ([`crate::occurrence::Reuse`]) over a frozen checkpoint.
//!
//! Each position's row, gate inputs and candidates come from a live composed session and from the read's own reader,
//! so the fit and the model compute the same thing.
mod loss;
mod select;

pub use loss::{shuffle, weights, Choice, Kind, Position, Step, Weights};
pub use select::{Round, Select, Selection};

use super::base::Split;
use super::corpus::{self, Documents};
use super::native::{self, Estimate, Limits, Progress};
use crate::declared::{Declarations, Named};
use crate::occurrence::gate::Input;
use crate::occurrence::reuse::{Candidate, Path, Reuse, Weighted, VERSION, VERSION_DECLARED};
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

/// A type of evidence the read may use, and what its value is divided by.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Scaled<T> {
    pub evidence: T,
    pub scale: f64,
}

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
    /// Declarations the request supplies beside the named types: the fit gives each a weight, after the named ones
    /// of its step. Absent from a request without them, which then fits as before.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub declared: Option<Declarations<Scaled<Named>>>,
    /// The most Tokens a copy run is traced back over: required when a path or the gate reads the runs, and refused
    /// otherwise (`Reuse::run_limit`). Absent from a request without them, which then fits as before.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_limit: Option<usize>,
    /// Acquire which of the path types and declared paths the words step keeps (`select`), instead of keeping all
    /// of them. Absent from a request without it, which then fits as before.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub select: Option<Select>,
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

/// Keeps the types whose place in `used` is true.
fn keep<T>(evidence: &mut Vec<T>, used: &[bool]) {
    let mut kept = used.iter();
    evidence.retain(|_| *kept.next().expect("one flag a type"));
}

fn unfitted<T: Clone>(declared: &[Scaled<T>]) -> Vec<Weighted<T>> {
    let zero = |d: &Scaled<T>| Weighted {
        evidence: d.evidence.clone(),
        scale: d.scale,
        weight: 0.0,
    };
    declared.iter().map(zero).collect()
}

fn fitted<T>(evidence: &mut [Weighted<T>], weights: &[f64]) {
    for (e, &w) in evidence.iter_mut().zip(weights) {
        e.weight = w;
    }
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
        let unknown = crate::spell::unknown_row(&checkpoint.vocab);
        let mut rarity: Vec<f64> = (memory.unigram().iter())
            .map(|p| -p.max(request.rarity_floor).ln())
            .collect();
        if let Some(u) = unknown {
            rarity[u as usize] = 0.0; // never a candidate: its row pools many words
        }
        let declared = request.declared.as_ref().map(|d| Declarations {
            gate: unfitted(&d.gate),
            paths: unfitted(&d.paths),
        });
        let read = Reuse {
            version: if declared.is_some() {
                VERSION_DECLARED
            } else {
                VERSION
            },
            declared,
            text: crate::spell::SENTENCES_1.into(),
            width: checkpoint.vocab.len() + 1,
            unknown,
            max_tokens: request.max_tokens,
            rarity_floor: request.rarity_floor,
            gate: unfitted(&request.gate),
            paths: unfitted(&request.paths),
            run_limit: request.run_limit,
            fitted_words: 0,
            rarity,
            rows: Default::default(),
        };
        // the rows of the composition the read joins, through the one resolver
        let mut joint = sections.clone();
        joint.occurrences = Some(read.into());
        joint.attach_rows(&checkpoint.vocab)?;
        let Some(crate::occurrence::Form::Reuse(read)) = &joint.occurrences else {
            return Err(Refusal::Composition("missing reuse policy"));
        };
        let read = read.clone();
        read.check(checkpoint.vocab.len() + 1)
            .map_err(|e| Refusal::Session(e.to_string()))?;
        // The candidate must declare its own demand through the cycle.
        // Observe the parent row immediately before that terminal step.
        joint.composition.push(CompositionStage::Occurrences);
        let composition =
            Composition::from_sections(joint, &checkpoint.vocab).map_err(Refusal::Session)?;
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
            let row = session.occurrence_input().map_err(Refusal::Session)?;
            let reading = self
                .read
                .read(&session.document().graph(), &row)
                .map_err(|e| Refusal::Session(e.to_string()))?;
            let found = reading.candidates;
            let gate = self.read.gate.len() + self.read.gate_features().len();
            let types = self.read.paths.len() + self.read.features().len();
            let added = found.len() * types + gate;
            if held.fetch_add(added, Ordering::Relaxed) + added > limit {
                return Err(Refusal::Fit(native::Refusal::Limit));
            }
            let hit = found.iter().position(|c| c.word == t);
            out.push(Position {
                document,
                kind: match hit {
                    _ if t == end => Kind::End,
                    _ if Some(t) == self.read.unknown => Kind::Unknown,
                    None => Kind::First,
                    Some(_) if here.contains(&t) => Kind::SameSentence,
                    Some(_) => Kind::Earlier,
                },
                target: row[t as usize],
                hit,
                candidates: found.into_iter().map(|c| choice(c, &row)).collect(),
                distinct_words: reading.distinct_words,
                gate: reading.gate,
                branches: reading.branches,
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

/// A fitted read and its parent, not yet saved.
pub struct Fitted {
    parent: Parent,
    request: Request,
    pub gate: Estimate,
    pub words: Estimate,
    /// What the selection admitted, when the request asked for one.
    pub selection: Option<Selection>,
}

pub fn fit(
    request: Request,
    cancel: &dyn Fn() -> bool,
    report: &dyn Fn(Step, Progress),
) -> Result<Fitted> {
    let mut parent = Parent::open(&request)?;
    let docs = parent.stories(&request.stories, 0, request.take, cancel)?;
    let mut rows = parent.observe(&docs, request.limits.values)?;
    let added =
        |of: fn(&Declarations<Scaled<Named>>) -> usize| request.declared.as_ref().map_or(0, of);
    // each step's types: its named ones, then its declarations, as the read's values are
    let steps = [
        (Step::Gate, request.gate.len(), added(|d| d.gate.len())),
        (Step::Words, request.paths.len(), added(|d| d.paths.len())),
    ];
    let (ridge, limits) = (request.ridge, request.limits);
    // which types each step keeps: all of them, or what the selection admits
    let mut used = steps.map(|(_, named, declared)| vec![true; named + declared]);
    let mut selection = None;
    if let Some(select) = request.select {
        let held = parent.stories(&request.stories, request.take, select.validate, cancel)?;
        let mut judge = parent.observe(&held, limits.values)?;
        if select.rotate {
            shuffle(&mut rows);
            shuffle(&mut judge);
        }
        let mut chosen = Selection {
            gate: None,
            words: Vec::new(),
        };
        for (i, (step, named, declared)) in steps.into_iter().enumerate() {
            if step == Step::Gate && !select.gate {
                continue;
            }
            let progress = |p| report(step, p);
            let pool = named + declared;
            let (kept, rounds) = select::admit(
                &rows, &judge, step, pool, select, ridge, limits, cancel, &progress,
            )
            .map_err(Refusal::Fit)?;
            if !kept.contains(&true) {
                return Err(Refusal::Session(format!(
                    "the selection admitted no evidence for the {} (held-out loss {} with none)",
                    step.name(),
                    rounds[0].loss
                )));
            }
            used[i] = kept;
            match step {
                Step::Gate => chosen.gate = Some(rounds),
                Step::Words => chosen.words = rounds,
            }
        }
        selection = Some(chosen);
    }
    let solve = |i: usize, step: Step| {
        let progress = |p| report(step, p);
        weights(&rows, step, &used[i], ridge, limits, cancel, &progress).map_err(Refusal::Fit)
    };
    let gate = solve(0, Step::Gate)?;
    let words = solve(1, Step::Words)?;
    let acts = rows.iter().filter(|p| p.gate.is_some());
    parent.read.fitted_words = acts.map(|p| p.distinct_words).max().unwrap_or(0);
    let (named, declared_gate) = gate.parameters.split_at(request.gate.len());
    fitted(&mut parent.read.gate, named);
    let (named, declared_paths) = words.parameters.split_at(request.paths.len());
    fitted(&mut parent.read.paths, named);
    if let Some(d) = &mut parent.read.declared {
        fitted(&mut d.gate, declared_gate);
        fitted(&mut d.paths, declared_paths);
    }
    // a type the selection did not admit leaves the read
    let [gate_used, paths_used] = &used;
    let (named, declared) = gate_used.split_at(request.gate.len());
    keep(&mut parent.read.gate, named);
    if let Some(d) = &mut parent.read.declared {
        keep(&mut d.gate, declared);
    }
    let (named, declared) = paths_used.split_at(request.paths.len());
    keep(&mut parent.read.paths, named);
    if let Some(d) = &mut parent.read.declared {
        keep(&mut d.paths, declared);
    }
    // what is left is spelled as a policy of its own: no empty declarations, no run budget nothing reads
    let read = &mut parent.read;
    if (read.declared.as_ref()).is_some_and(|d| d.gate.is_empty() && d.paths.is_empty()) {
        (read.declared, read.version) = (None, VERSION);
    }
    if !read.reads_runs() {
        read.run_limit = None;
    }
    Ok(Fitted {
        parent,
        request,
        gate,
        words,
        selection,
    })
}

impl Fitted {
    pub fn read(&self) -> &Reuse {
        &self.parent.read
    }

    /// How each step's fit ended, and the selection's rounds when there was one.
    pub fn outcomes(&self) -> Value {
        let mut out = json!({Step::Gate.name(): super::base::outcome(&self.gate), Step::Words.name(): super::base::outcome(&self.words)});
        if let Some(rounds) = &self.selection {
            out["selection"] = json!(rounds);
        }
        out
    }

    pub fn weights(&self) -> Weights {
        Weights {
            gate: self.gate.parameters.clone(),
            words: self.words.parameters.clone(),
        }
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
        let mut settings = json!({"take": r.take, "ridge": r.ridge, "limits": r.limits});
        if let Some(select) = &r.select {
            settings["select"] = json!(select);
        }
        provenance.insert(
            crate::occurrence::NAME.into(),
            json!({
                "writer": WRITER, "sources": [r.stories.record()], "parent": checkpoint.id,
                "identity": crate::lexical::FORM, "settings": super::base::decimals(settings),
                "fit": super::base::decimals(self.outcomes()),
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
            crate::sections::EntryPoint::ReuseTask,
            out,
            created,
        )?)
    }
}
