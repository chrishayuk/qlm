//! A finished checkpoint with its exact memory counted again from another text, and the mixture fitted again over it.
//!
//! The parent's vocabulary, arrays and settings stay as they are: a word it does not hold is its unknown word, and the
//! memory's order, discount and floor and the mixture's floor are read from the parent, never declared again. A parent
//! with a stage beyond its exact memory is refused, because that stage was fitted over the memory this replaces.
use super::super::corpus::{self, encoded};
use super::super::native::Limits;
use super::super::request_json;
use super::exact::{self, Heldout};
use super::parent::{Opened, Parent};
use super::request::{Memory, Mix, Split, COMPOSITION};
use super::{Event, Observer, Refusal, Stage};
use crate::mix::ExactMix;
use crate::sections::{replace_native, EntryPoint, Sections};
use crate::{ExactMemory, Model};
use qlm_format::{sha256_hex, Checkpoint, NativeHashes};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::Arc;

/// How to fit the two weights. Their floor is the parent's.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Weights {
    /// The weights the fit starts from: the base's, then the memory's.
    pub start: [f64; 2],
    /// `positions` also bounds how many whole held-out documents the fit takes, and then the check.
    pub limits: Limits,
}

/// What to build over a finished checkpoint. A further stage is a further optional field, absent from both the request's
/// meaning and its [`Request::population`] when it is not declared.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub parent: Parent,
    /// The splits the memory counts, whole and in this order.
    pub text: Vec<Split>,
    pub heldout: Split,
    pub mixture: Weights,
}

/// Why a parent's exact memory cannot be replaced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fixed {
    /// Its composition is not the exact memory alone.
    Composition(Vec<&'static str>),
    /// Its mixture is not log-linear.
    Mixture,
    /// Its memory's history does not start with one END, so documents counted that way would not match it.
    Prefix(Vec<u32>),
}

impl std::fmt::Display for Fixed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let stages = COMPOSITION.map(|s| s.name());
        match self {
            Self::Composition(c) => write!(
                f,
                "its composition is {c:?}, not {stages:?}: a stage beyond the memory was fitted over it"
            ),
            Self::Mixture => write!(f, "its mixture is not log-linear"),
            Self::Prefix(p) => write!(f, "its history starts with {p:?}, not one END"),
        }
    }
}

/// What the new memory and mixture take from the parent.
struct Kept {
    memory: Memory,
    floor: f64,
    end: u32,
}

fn kept(sections: &Sections, end: u32) -> Result<Kept, Fixed> {
    let (Some(memory), Some(mixture)) = (&sections.exact, &sections.mixture) else {
        return Err(Fixed::Composition(stages(sections)));
    };
    if sections.composition != COMPOSITION {
        return Err(Fixed::Composition(stages(sections)));
    }
    let Some(ExactMix::LogLinear { floor, .. }) = mixture.exact else {
        return Err(Fixed::Mixture);
    };
    if sections.exact_prefix != [end] {
        return Err(Fixed::Prefix(sections.exact_prefix.clone()));
    }
    let c = memory.config();
    Ok(Kept {
        memory: Memory {
            order: c.order,
            discount: c.discount,
            floor: c.floor,
        },
        floor,
        end,
    })
}

fn stages(sections: &Sections) -> Vec<&'static str> {
    sections.composition.iter().map(|s| s.name()).collect()
}

impl Request {
    /// One digest of what the copy was made from: the parent, then each split's role and manifest digest in order.
    fn population(&self) -> String {
        let split = |s: &Split| json!([s.role, s.sha256]);
        let text: Vec<Value> = self.text.iter().map(split).collect();
        let all = json!({"parent": self.parent.id, "text": text, "heldout": split(&self.heldout)});
        sha256_hex(all.to_string().as_bytes())
    }
}

/// A checked parent and the verified text, before any count.
pub struct Prepared {
    request: Request,
    request_sha256: String,
    parent: Checkpoint,
    model: Model,
    kept: Kept,
    text: encoded::Encoded,
    train: Vec<Vec<Vec<u32>>>,
    check: Vec<Vec<Vec<u32>>>,
}

impl Prepared {
    pub fn new(request: &[u8], cancel: &dyn Fn() -> bool) -> Result<Self, Refusal> {
        let request_sha256 = sha256_hex(request);
        let request: Request = request_json::read(request).map_err(Refusal::Request)?;
        let Opened {
            checkpoint,
            sections,
            text: layer,
        } = request.parent.open()?;
        let kept = kept(&sections, layer.end()).map_err(Refusal::Fixed)?;
        drop(sections);
        let model = Model::from_checkpoint_base_only(&checkpoint)?;
        let mut seen = HashSet::new();
        let positions = request.mixture.limits.positions;
        let pool = request.heldout.source();
        let [train, check] = corpus::heldout(&pool, &layer, positions, &mut seen, cancel)?;
        let splits: Vec<corpus::Source> = request.text.iter().map(Split::source).collect();
        let text = encoded::read(&splits, &layer, &mut seen, cancel)?;
        Ok(Self {
            request,
            request_sha256,
            parent: checkpoint,
            model,
            kept,
            text,
            train,
            check,
        })
    }

    /// The sizes the budgets must cover.
    pub fn summary(&self) -> Value {
        let positions = super::prepared::positions;
        json!({
            "parent": self.parent.id,
            "vocabulary": self.parent.vocab.len(),
            "text": self.text.splits,
            "exact_memory_documents": self.text.documents.len(),
            "exact_memory_tokens": self.text.documents.tokens(),
            "mixture_positions": positions(&self.train),
            "mixture_check_positions": positions(&self.check),
        })
    }

    /// Count the memory, then fit the mixture. `cancel` is asked throughout both.
    pub fn fit(
        self,
        cancel: &dyn Fn() -> bool,
        report: &dyn Fn(Stage, Event),
    ) -> Result<Recounted, Refusal> {
        let observer = Observer { cancel, report };
        let (request, text) = (self.request, self.text);

        observer.start(Stage::ExactMemory)?;
        let docs: Vec<&[u32]> = text.documents.iter().collect();
        let documents = docs.len();
        let memory = Arc::new(ExactMemory::build_documents_until(
            &docs,
            self.model.v1(),
            self.kept.memory.config(),
            cancel,
        )?);
        drop(docs);
        drop(text.documents);
        observer.done(Stage::ExactMemory, exact::counted(&memory, documents));

        observer.start(Stage::Mixture)?;
        let settings = Mix {
            floor: self.kept.floor,
            start: request.mixture.start,
            limits: request.mixture.limits,
        };
        let prefix = vec![self.kept.end];
        let heldout = Heldout {
            prefix: &prefix,
            train: &self.train,
            check: &self.check,
        };
        let (mix, measured) = exact::mix(&self.model, &memory, &settings, &heldout, observer)?;
        let sources: Value = request.text.iter().map(Split::record).collect();
        let mut provenance = exact::provenance(
            [&sources, &json!([request.heldout.record()])],
            &self.kept.memory,
            json!({"rule": COUNTED_DOCUMENTS, "documents": documents, "splits": text.splits}),
            &settings,
            &measured,
        );
        for section in provenance.values_mut() {
            section["request_sha256"] = json!(self.request_sha256);
        }
        observer.done(Stage::Mixture, measured);
        if cancel() {
            return Err(Refusal::Cancelled(Stage::Mixture));
        }
        Ok(Recounted {
            population: request.population(),
            parent: self.parent,
            sections: exact::composed(memory, mix, prefix),
            provenance,
        })
    }
}

/// Which documents the exact memory counts.
const COUNTED_DOCUMENTS: &str =
    "every document of every split of the text, whole and in the order given";

/// A parent with its new memory and mixture, not yet saved.
pub struct Recounted {
    parent: Checkpoint,
    sections: Sections,
    provenance: BTreeMap<String, Value>,
    population: String,
}

impl Recounted {
    /// Write the checkpoint and return its id. `engine` is the digest of the running program, and `by` its entry point.
    pub fn save(
        &self,
        out: &Path,
        by: EntryPoint,
        engine: String,
        created: &str,
    ) -> Result<String, Refusal> {
        let hashes = NativeHashes {
            engine,
            population: self.population.clone(),
        };
        Ok(replace_native(
            &self.parent,
            out,
            &self.sections,
            &self.provenance,
            &hashes,
            by,
            created,
        )?)
    }
}

#[cfg(test)]
#[path = "recount_tests.rs"]
mod tests;
