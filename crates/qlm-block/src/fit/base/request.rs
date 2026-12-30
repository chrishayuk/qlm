//! What a base-model fit is asked for: every source, setting and budget, and the shape of the model.
use super::super::corpus::Source;
use super::super::native::Limits;
use super::super::request_json;
use super::Refusal;
use crate::saved::{digest_of, name_of};
use crate::sections::CompositionStage;
use knotrail::Pin;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// One split of prepared text: a manifest, the digest the caller expects of it, and the split's name in it.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Split {
    pub manifest: PathBuf,
    pub sha256: String,
    pub role: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Embedding {
    pub offsets: Vec<i64>,
    pub alpha: f64,
    pub dims: usize,
    pub oversample: usize,
    pub power_iters: usize,
    pub seed: u64,
    pub max_sweeps: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Relevance {
    pub dq: usize,
    pub norm_floor: f64,
    pub map_ridge_scale: f64,
    pub fit_ridge_scale: f64,
    pub bands: [usize; 3],
}

/// How the fitted relevance selects and weighs earlier occurrences, as the checkpoint's config states it.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Read {
    pub top: usize,
    pub soft: usize,
    pub attention: Value,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Readout {
    /// Sentences of the readout split to fit on, from its start.
    pub sentences: usize,
    pub lam_w: f64,
    pub lam_b: f64,
    pub limits: Limits,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Memory {
    pub order: usize,
    pub discount: f64,
    pub floor: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Mix {
    pub floor: f64,
    /// The weights the fit starts from: the base's, then the memory's.
    pub start: [f64; 2],
    /// `positions` also bounds how many whole held-out documents the fit takes, and then the check.
    pub limits: Limits,
}

/// Which stages the model has and which reads are composed over it. The engine names one buildable value of each and
/// refuses the rest: a request never gets a shape it did not ask for.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Shape {
    pub arm: String,
    pub composition: Vec<String>,
}

/// A declared shape this procedure cannot build.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unbuildable {
    Arm(String),
    Composition(Vec<String>),
}

/// The buildable arm: a graph read over the embedding, and no story memory.
pub(super) const ARM: &str = "F1";
/// The buildable composition: the exact memory over the base.
pub(super) const COMPOSITION: [CompositionStage; 1] = [CompositionStage::ExactMemory];

impl std::fmt::Display for Unbuildable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let stages = COMPOSITION.map(|s| s.name());
        match self {
            Self::Arm(a) => write!(f, "arm {a:?} cannot be built (this fit builds {ARM:?})"),
            Self::Composition(c) => write!(
                f,
                "composition {c:?} cannot be built (this fit builds {stages:?})"
            ),
        }
    }
}

impl Shape {
    fn check(&self) -> Result<(), Unbuildable> {
        if self.arm != ARM {
            return Err(Unbuildable::Arm(self.arm.clone()));
        }
        if !self
            .composition
            .iter()
            .eq(COMPOSITION.iter().map(|s| s.name()))
        {
            return Err(Unbuildable::Composition(self.composition.clone()));
        }
        Ok(())
    }
}

/// Everything a base-model fit depends on, apart from the engine.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub statistics: Split,
    pub readout: Split,
    pub heldout: Split,
    pub model: Shape,
    /// Words seen fewer times than this in the statistics split share the unknown row.
    pub min_count: usize,
    pub embedding: Embedding,
    pub relevance: Relevance,
    pub read: Read,
    pub readout_fit: Readout,
    pub exact_memory: Memory,
    pub mixture: Mix,
}

impl Split {
    pub(in crate::fit) fn source(&self) -> Source {
        (
            self.manifest.clone(),
            self.sha256.clone(),
            self.role.clone(),
        )
    }

    /// The manifest as provenance names it: its folder and file, not where this machine keeps them.
    pub(in crate::fit) fn record(&self) -> Value {
        let name =
            |p: Option<&std::ffi::OsStr>| p.unwrap_or_default().to_string_lossy().into_owned();
        let folder = name(self.manifest.parent().and_then(Path::file_name));
        json!({"path": format!("{folder}/{}", name(self.manifest.file_name())), "sha256": self.sha256})
    }
}

impl Request {
    /// Read a request and refuse a shape that cannot be built, before any source is opened. Returns the sha256 of the
    /// bytes read, which provenance records.
    pub(super) fn read(bytes: &[u8]) -> Result<(Self, String), Refusal> {
        let request: Self = request_json::read(bytes).map_err(Refusal::Request)?;
        request.model.check().map_err(Refusal::Shape)?;
        Ok((request, name_of(&digest_of(bytes))))
    }

    /// One digest of all the text the model saw: each split's role and manifest digest, in a fixed order.
    pub(super) fn population(&self) -> Pin {
        let splits = [&self.statistics, &self.readout, &self.heldout].map(|s| [&s.role, &s.sha256]);
        digest_of(json!(splits).to_string().as_bytes())
    }
}
