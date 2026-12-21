//! A finished checkpoint as the frozen base of a read over the document: opened, walked story by story through a live
//! session, and saved with the fitted read added.
use super::base::Split;
use super::corpus::{self, Documents};
use super::native;
use super::reuse::Kind;
use crate::occurrence::weighted::Weighted;
use crate::occurrence::Form;
use crate::sections::{native::MODEL_PROVENANCE, write_native, CompositionStage, NativeModel};
use crate::{ComposedSession, Composition, Model, Policy, Sections};
use qlm_format::native::{HASH_POPULATION, POLICIES};
use qlm_format::{sha256_hex, Checkpoint, NativeHashes};
use qlm_wgraph::Graph;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path as File;

/// A type of evidence the read may use, and what its value is divided by.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Scaled<T> {
    pub evidence: T,
    pub scale: f64,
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
pub(super) type Result<T> = std::result::Result<T, Refusal>;

pub(super) fn session(e: impl std::fmt::Display) -> Refusal {
    Refusal::Session(e.to_string())
}

pub(super) fn unfitted<T: Copy>(declared: &[Scaled<T>]) -> Vec<Weighted<T>> {
    let zero = |d: &Scaled<T>| Weighted {
        evidence: d.evidence,
        scale: d.scale,
        weight: 0.0,
    };
    declared.iter().map(zero).collect()
}

pub(super) fn fitted<T>(evidence: &mut [Weighted<T>], weights: &[f64]) {
    for (e, &w) in evidence.iter_mut().zip(weights) {
        e.weight = w;
    }
}

pub(super) struct Frozen {
    checkpoint: Checkpoint,
    pub sections: Sections,
    model: Model,
    composition: Composition,
}

/// A pending position: the graph and the base's row, the words of this sentence so far, and the word that came.
pub(super) struct At<'a> {
    pub g: &'a Graph,
    pub row: &'a [f64],
    pub here: &'a [u32],
    pub word: u32,
}

/// What the new section's provenance says about its fit.
pub(super) struct Record<'a> {
    pub writer: &'static str,
    pub source: &'a Split,
    pub settings: Value,
    pub outcomes: Value,
}

impl Frozen {
    /// Refused when it is another checkpoint than `id`, or already has an occurrence read.
    pub fn open(path: &File, id: &str) -> Result<Self> {
        let checkpoint = Checkpoint::open(path)?;
        if checkpoint.id != id {
            return Err(Refusal::Parent {
                expected: id.into(),
                found: checkpoint.id,
            });
        }
        let sections = Sections::from_checkpoint(&checkpoint)?;
        if sections.occurrences.is_some() {
            return Err(Refusal::Composition("it already has an occurrence read"));
        }
        let composition = Composition::from_sections(sections.clone(), &checkpoint.vocab)
            .map_err(Refusal::Session)?;
        let model = Model::from_checkpoint_base_only(&checkpoint)?;
        Ok(Self {
            checkpoint,
            sections,
            model,
            composition,
        })
    }

    pub fn width(&self) -> usize {
        self.checkpoint.vocab.len() + 1
    }

    pub fn unknown(&self) -> Option<u32> {
        crate::spell::unknown_row(&self.checkpoint.vocab)
    }

    /// Each outcome's surprise in nats in the statistics text, where nothing counts as rarer than `floor`.
    pub fn rarity(&self, floor: f64) -> Result<Vec<f64>> {
        let memory =
            (self.sections.exact.as_ref()).ok_or(Refusal::Composition("it has no exact memory"))?;
        let surprise = |p: &f64| -p.max(floor).ln();
        let mut rarity: Vec<f64> = memory.unigram().iter().map(surprise).collect();
        if let Some(u) = self.unknown() {
            rarity[u as usize] = 0.0; // never a candidate: its row pools many words
        }
        Ok(rarity)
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

    /// Every position of a story, as a live session of the base sees it.
    pub fn walk(&self, doc: &[Vec<u32>], mut see: impl FnMut(At) -> Result<()>) -> Result<()> {
        let end = self.model.end() as u32;
        let size = doc.iter().map(|s| s.len() + 1).sum();
        let mut live: ComposedSession<&Model> = self
            .composition
            .session(&self.model, Policy::Threshold, size)
            .map_err(Refusal::Session)?;
        for sentence in doc {
            let words = sentence.iter().copied().chain([end]);
            for (i, word) in words.enumerate() {
                let row = live.next_log_probs().map_err(Refusal::Session)?;
                see(At {
                    g: &live.document().graph(),
                    row: &row,
                    here: &sentence[..i],
                    word,
                })?;
                live.push_unscored_from(word, qlm_wgraph::Mode::Observed)
                    .map_err(Refusal::Session)?;
            }
        }
        Ok(())
    }

    /// What the word that came was. `used`: the document had used it.
    pub fn kind(&self, word: u32, here: &[u32], used: bool) -> Kind {
        match used {
            _ if word as usize == self.model.end() => Kind::End,
            _ if Some(word) == self.unknown() => Kind::Unknown,
            false => Kind::First,
            true if here.contains(&word) => Kind::SameSentence,
            true => Kind::Earlier,
        }
    }

    /// Write the base's model and sections with the read added, and return the new checkpoint's id.
    pub fn save(
        &self,
        read: Form,
        record: Record,
        out: &File,
        engine: String,
        created: &str,
    ) -> Result<String> {
        let Self {
            checkpoint,
            sections,
            ..
        } = self;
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
        provenance.insert(
            crate::occurrence::NAME.into(),
            json!({
                "writer": record.writer, "sources": [record.source.record()], "parent": checkpoint.id,
                "identity": crate::lexical::FORM, "settings": super::base::decimals(record.settings),
                "fit": super::base::decimals(record.outcomes),
            }),
        );
        let mut joint = sections.clone();
        joint.occurrences = Some(read);
        joint.composition.push(CompositionStage::Occurrences);
        let model = NativeModel::of_checkpoint(checkpoint, sections)?;
        let seen = json!([population, [record.source.role, record.source.sha256]]);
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
