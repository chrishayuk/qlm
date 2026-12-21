//! A finished checkpoint with its exact memory counted again from another text, and the mixture fitted again over it.
//! It can also count word associations ([`associations`]). Each is a stage the request declares or leaves out.
//!
//! The parent's vocabulary, arrays and settings stay as they are: a word it does not hold is its unknown word, and the
//! memory's order, discount and floor and the mixture's floor are read from the parent, never declared again. A parent
//! with a stage beyond its exact memory is refused, because that stage was fitted over the memory this replaces.
use super::super::corpus::{self, encoded::Encoded};
use super::super::native::Limits;
use super::associations::{self, Associations};
use super::exact::{self, Heldout};
use super::parent::{Opened, Parent};
use super::request::{Memory, Mix, Split, COMPOSITION};
use super::{Event, Observer, Refusal, Stage};
use crate::mix::ExactMix;
use crate::sections::{native::MODEL_PROVENANCE, replace_native, Sections};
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

/// What to build over a finished checkpoint. A stage that is not declared is not run, and the copy has what the parent
/// has.
///
/// `text`, `heldout` and `mixture` declare one stage: the exact memory of `text`, and the mixture over it.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub parent: Parent,
    /// The splits the memory counts, whole and in this order.
    pub text: Option<Vec<Split>>,
    pub heldout: Option<Split>,
    pub mixture: Option<Weights>,
    pub word_associations: Option<Associations>,
}

/// What a request leaves out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Undeclared {
    Stage,
    /// A field of the exact memory's stage (named), when another is there.
    Memory(&'static str),
}

impl std::fmt::Display for Undeclared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Stage => write!(f, "it declares no stage"),
            Self::Memory(field) => write!(f, "its exact memory needs {field} too"),
        }
    }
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
    /// One digest of what the copy was made from: the parent, then for each declared stage its splits' roles and manifest
    /// digests in order. A stage that is not declared has no entry.
    fn population(&self) -> String {
        let split = |s: &Split| json!([s.role, s.sha256]);
        let all = |s: &Vec<Split>| s.iter().map(split).collect::<Value>();
        let mut made = json!({"parent": self.parent.id});
        if let Some(text) = &self.text {
            made["text"] = all(text);
        }
        if let Some(heldout) = &self.heldout {
            made["heldout"] = split(heldout);
        }
        if let Some(asked) = &self.word_associations {
            made[associations::NAME] = all(&asked.text);
        }
        sha256_hex(made.to_string().as_bytes())
    }

    /// The parts of the exact memory's stage: all of them, or none when another stage is declared.
    fn memory(&self) -> Result<Option<(&Vec<Split>, &Split, &Weights)>, Undeclared> {
        match (&self.text, &self.heldout, &self.mixture) {
            (Some(text), Some(heldout), Some(weights)) => Ok(Some((text, heldout, weights))),
            (None, None, None) if self.word_associations.is_none() => Err(Undeclared::Stage),
            (None, None, None) => Ok(None),
            (None, ..) => Err(Undeclared::Memory("text")),
            (_, None, _) => Err(Undeclared::Memory("heldout")),
            _ => Err(Undeclared::Memory("mixture")),
        }
    }
}

/// The exact memory's stage, read and checked.
struct MemoryStage {
    sources: [Value; 2],
    weights: Weights,
    model: Model,
    text: Arc<Encoded>,
    train: Vec<Vec<Vec<u32>>>,
    check: Vec<Vec<Vec<u32>>>,
}

/// A checked parent and the verified text of each declared stage, before any count.
pub struct Prepared {
    request_sha256: String,
    population: String,
    parent: Checkpoint,
    kept: Kept,
    memory: Option<MemoryStage>,
    associations: Option<associations::Prepared>,
}

impl Prepared {
    pub fn new(request: &[u8], cancel: &dyn Fn() -> bool) -> Result<Self, Refusal> {
        let request_sha256 = sha256_hex(request);
        let request: Request = serde_json::from_slice(request).map_err(Refusal::Request)?;
        let population = request.population();
        let asked = request.memory().map_err(Refusal::Undeclared)?;
        let Opened {
            checkpoint,
            sections,
            text: layer,
        } = request.parent.open()?;
        let kept = kept(&sections, layer.end()).map_err(Refusal::Fixed)?;
        drop(sections);

        let mut heldout_ids = HashSet::new();
        let mut counted = None;
        let memory = match asked {
            Some((splits, heldout, weights)) => {
                let model = Model::from_checkpoint_base_only(&checkpoint)?;
                let (pool, positions) = (heldout.source(), weights.limits.positions);
                let [train, check] =
                    corpus::heldout(&pool, &layer, positions, &mut heldout_ids, cancel)?;
                let read = associations::Text::read(splits, &layer, &heldout_ids, cancel)?;
                let text = read.encoded.clone();
                counted = Some((splits, read));
                Some(MemoryStage {
                    sources: [
                        splits.iter().map(Split::record).collect(),
                        json!([heldout.record()]),
                    ],
                    weights: weights.clone(),
                    model,
                    text,
                    train,
                    check,
                })
            }
            None => None,
        };
        let associations = match &request.word_associations {
            Some(asked) => {
                // the same splits are read once
                let text = match counted {
                    Some((splits, read)) if *splits == asked.text => read,
                    _ => associations::Text::read(&asked.text, &layer, &heldout_ids, cancel)?,
                };
                Some(associations::Prepared::new(
                    asked.clone(),
                    text,
                    &layer,
                    cancel,
                )?)
            }
            None => None,
        };
        Ok(Self {
            request_sha256,
            population,
            parent: checkpoint,
            kept,
            memory,
            associations,
        })
    }

    /// The sizes the budgets must cover, and how the parent's readout fit ended.
    pub fn summary(&self) -> Value {
        let positions = super::prepared::positions;
        let mut summary = json!({
            "parent": self.parent.id,
            "parent_readout": self.parent.provenance()[MODEL_PROVENANCE]["readout"],
            "vocabulary": self.parent.vocab.len(),
        });
        if let Some(m) = &self.memory {
            summary["text"] = json!(m.text.splits);
            summary["exact_memory_documents"] = json!(m.text.documents.len());
            summary["exact_memory_tokens"] = json!(m.text.documents.tokens());
            summary["mixture_positions"] = json!(positions(&m.train));
            summary["mixture_check_positions"] = json!(positions(&m.check));
        }
        if let Some(a) = &self.associations {
            summary[associations::NAME] = json!(a.splits());
        }
        summary
    }

    /// Count the memory and the associations, then fit the mixture. `cancel` is asked throughout each.
    pub fn fit(
        self,
        cancel: &dyn Fn() -> bool,
        report: &dyn Fn(Stage, Event),
    ) -> Result<Recounted, Refusal> {
        let observer = Observer { cancel, report };
        let memory = match self.memory {
            Some(stage) => {
                observer.start(Stage::ExactMemory)?;
                let docs: Vec<&[u32]> = stage.text.documents.iter().collect();
                let config = self.kept.memory.config();
                let v1 = stage.model.v1();
                let memory = ExactMemory::build_documents_until(&docs, v1, config, cancel)?;
                let documents = docs.len();
                observer.done(Stage::ExactMemory, exact::counted(&memory, documents));
                let counted = json!({"rule": COUNTED_DOCUMENTS, "documents": documents, "splits": stage.text.splits});
                Some((stage, Arc::new(memory), counted))
            }
            None => None,
        };
        // before the mixture, which is longer: a limit the text exceeds is refused first
        let associations = match self.associations {
            Some(stage) => Some(stage.fit(&self.parent, observer)?),
            None => None,
        };

        let (mut sections, mut provenance) = (Sections::default(), BTreeMap::new());
        if let Some((stage, memory, counted)) = memory {
            let MemoryStage {
                sources: [text, heldout],
                weights,
                model,
                text: read,
                train,
                check,
            } = stage;
            drop(read);
            observer.start(Stage::Mixture)?;
            let settings = Mix {
                floor: self.kept.floor,
                start: weights.start,
                limits: weights.limits,
            };
            let prefix = vec![self.kept.end];
            let held = Heldout {
                prefix: &prefix,
                train: &train,
                check: &check,
            };
            let (mix, measured) = exact::mix(&model, &memory, &settings, &held, observer)?;
            let sources = [&text, &heldout];
            provenance =
                exact::provenance(sources, &self.kept.memory, counted, &settings, &measured);
            observer.done(Stage::Mixture, measured);
            if cancel() {
                return Err(Refusal::Cancelled(Stage::Mixture));
            }
            sections = exact::composed(memory, mix, prefix);
        }
        if let Some((table, made)) = associations {
            sections.word_associations = Some(Arc::new(table));
            provenance.insert(associations::NAME.into(), made);
        }
        for section in provenance.values_mut() {
            section["request_sha256"] = json!(self.request_sha256);
        }
        Ok(Recounted {
            population: self.population,
            parent: self.parent,
            sections,
            provenance,
        })
    }
}

/// Which documents a count reads.
pub(super) const COUNTED_DOCUMENTS: &str =
    "every document of every split of the text, whole and in the order given";

/// A parent with its new sections, not yet saved.
pub struct Recounted {
    parent: Checkpoint,
    sections: Sections,
    provenance: BTreeMap<String, Value>,
    population: String,
}

impl Recounted {
    /// Write the checkpoint and return its id. `engine` is the digest of the running program.
    pub fn save(&self, out: &Path, engine: String, created: &str) -> Result<String, Refusal> {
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
            created,
        )?)
    }
}

#[cfg(test)]
#[path = "recount_tests.rs"]
mod tests;
