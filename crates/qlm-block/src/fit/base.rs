//! The base model from prepared text: embedding, relevance, exact memory, readout and mixture, each by its own
//! acquisition procedure, saved as one format-3 checkpoint.
//!
//! The caller's [`Request`] declares every setting and budget; nothing here supplies one. The stages are the ones
//! [`super::embed`], [`super::relevance`] and [`super::native`] define, and this module only orders them. No stage
//! receives credit through another: the readout is fitted over frozen inputs, and the mixture over both.
use super::corpus::{self, Source};
use super::embed::{embedding, ppmi, EmbedError, PpmiSpec};
use super::native::{mixture, readout, Estimate, Limits, Progress};
use super::relevance::{baseline_map, inputs, relevance, InputSpec, RelevanceError};
use crate::compose::ExactMixConfig;
use crate::exact::DocumentError;
use crate::mix::ExactMix;
use crate::sections::{
    exact, mixture as mixed, write_native, CompositionStage, Mixture, NativeModel, Sections,
};
use crate::{ExactConfig, ExactMemory, Model};
use qlm_format::{native::POLICY_KEYS, sha256_hex, Array, NativeHashes};
use qlm_wgraph::factorise::SvdBudget;
use qlm_wgraph::linalg::Matrix;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const WRITER: &str = concat!("qlm-block/fit/base ", env!("CARGO_PKG_VERSION"));
/// The stages of this base: a graph read over the embedding, and no story memory.
const ARM: &str = "F1";
/// Which rows the readout is fitted on, as provenance states it.
const READOUT_ROWS: &str = "the first sentences of the readout split, in file order";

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

/// Everything a base-model fit depends on, apart from the engine.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub statistics: Split,
    pub readout: Split,
    pub heldout: Split,
    /// Words seen fewer times than this in the statistics split share the unknown row.
    pub min_count: usize,
    pub embedding: Embedding,
    pub relevance: Relevance,
    pub read: Read,
    pub readout_fit: Readout,
    pub exact_memory: Memory,
    pub mixture: Mix,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Corpus,
    Embedding,
    Relevance,
    ExactMemory,
    Readout,
    Mixture,
}

/// What a running fit tells its caller, who adds time and memory.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub enum Event {
    Start(Mark),
    Progress(Progress),
    /// A finished stage, with what it measured.
    Done(Mark, Value),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "event", rename_all = "lowercase")]
pub enum Mark {
    Start,
    Done,
}

#[derive(Debug)]
pub enum Refusal {
    Corpus(corpus::Refusal),
    /// The two readings of the sources disagree on the vocabulary.
    Vocabulary,
    Embedding(EmbedError),
    Relevance(RelevanceError),
    Memory(DocumentError),
    Fit(Stage, super::native::Refusal),
    Format(qlm_format::Error),
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Corpus(e) => write!(f, "corpus: {e:?}"),
            Self::Vocabulary => write!(f, "corpus: the sources changed between two readings"),
            Self::Embedding(e) => write!(f, "embedding: {e}"),
            Self::Relevance(e) => write!(f, "relevance: {e}"),
            Self::Memory(e) => write!(f, "exact memory: {e}"),
            Self::Fit(stage, e) => write!(f, "{stage:?}: {e:?}"),
            Self::Format(e) => write!(f, "{e}"),
        }
    }
}
impl std::error::Error for Refusal {}
impl From<corpus::Refusal> for Refusal {
    fn from(e: corpus::Refusal) -> Self {
        Self::Corpus(e)
    }
}
impl From<EmbedError> for Refusal {
    fn from(e: EmbedError) -> Self {
        Self::Embedding(e)
    }
}
impl From<RelevanceError> for Refusal {
    fn from(e: RelevanceError) -> Self {
        Self::Relevance(e)
    }
}
impl From<DocumentError> for Refusal {
    fn from(e: DocumentError) -> Self {
        Self::Memory(e)
    }
}
impl From<qlm_format::Error> for Refusal {
    fn from(e: qlm_format::Error) -> Self {
        Self::Format(e)
    }
}
type Result<T> = std::result::Result<T, Refusal>;

/// The verified text of a request, encoded over one vocabulary.
pub struct Prepared {
    request: Request,
    base: corpus::ReadoutCorpus,
    exact: corpus::ExactCorpus,
}

fn positions(docs: &[Vec<Vec<u32>>]) -> usize {
    docs.iter().flatten().map(|s| s.len() + 1).sum()
}

impl Split {
    pub(super) fn source(&self) -> Source {
        (
            self.manifest.clone(),
            self.sha256.clone(),
            self.role.clone(),
        )
    }
    /// The manifest as provenance names it: its folder and file, not where this machine keeps them.
    pub(super) fn record(&self) -> Value {
        let name =
            |p: Option<&std::ffi::OsStr>| p.unwrap_or_default().to_string_lossy().into_owned();
        let folder = name(self.manifest.parent().and_then(Path::file_name));
        json!({"path": format!("{folder}/{}", name(self.manifest.file_name())), "sha256": self.sha256})
    }
}

impl Prepared {
    /// Read and check every split before any fit. All three are disjoint by document.
    pub fn new(request: Request, cancel: &dyn Fn() -> bool) -> Result<Self> {
        let [s, r, h] =
            [&request.statistics, &request.readout, &request.heldout].map(Split::source);
        let sentences = request.readout_fit.sentences;
        let base = corpus::readout(&s, &r, request.min_count, None, sentences, cancel)?;
        let held = request.mixture.limits.positions;
        let exact = corpus::exact(&s, &r, &h, request.min_count, held, cancel)?;
        if exact.vocab != base.vocab {
            return Err(Refusal::Vocabulary);
        }
        Ok(Self {
            request,
            base,
            exact,
        })
    }

    /// The sizes the budgets must cover.
    pub fn summary(&self) -> Value {
        json!({
            "vocabulary": self.base.vocab.len(),
            "statistics_sentences": self.base.statistics.len(),
            "statistics_unknown": self.statistics_unknown(),
            "readout_positions": positions(&self.base.readout),
            "exact_memory_documents": self.exact.memory.len(),
            "exact_memory_tokens": self.exact.memory.iter().map(Vec::len).sum::<usize>(),
            "mixture_positions": positions(&self.exact.train),
            "mixture_check_positions": positions(&self.exact.check),
        })
    }

    /// How many statistics tokens estimate the unknown row. At zero that row has no evidence of its own.
    fn statistics_unknown(&self) -> usize {
        let unknown = self.base.vocab.iter().position(|w| w == corpus::UNKNOWN);
        let ids = self.base.statistics.iter().flatten();
        ids.filter(|&&t| Some(t as usize) == unknown).count()
    }
}

/// A fitted base model, not yet saved.
pub struct Fitted {
    model: NativeModel,
    sections: Sections,
    provenance: BTreeMap<String, Value>,
    population: String,
}

fn policies() -> Value {
    Value::Object(
        POLICY_KEYS
            .iter()
            .map(|&k| (k.into(), Value::Null))
            .collect(),
    )
}

/// Reals as exact decimal strings: a hashed manifest holds no floats.
pub(super) fn decimals(v: Value) -> Value {
    match v {
        Value::Number(n) if n.is_f64() => Value::String(n.to_string()),
        Value::Array(a) => a.into_iter().map(decimals).collect(),
        Value::Object(o) => o.into_iter().map(|(k, v)| (k, decimals(v))).collect(),
        other => other,
    }
}

fn recorded(settings: impl Serialize) -> Value {
    decimals(serde_json::to_value(settings).expect("plain settings serialise"))
}

fn table(m: &Matrix) -> Array {
    Array::new(vec![m.rows(), m.cols()], m.data().to_vec())
}

pub(super) fn outcome(e: &Estimate) -> Value {
    json!({
        "converged": e.criterion.converged(), "criterion": e.criterion, "iterations": e.iterations,
        "objective": e.loss, "gradient_inf": e.gradient_inf, "positions": e.positions, "end_targets": e.ends,
    })
}

fn config(request: &Request) -> Map<String, Value> {
    let Value::Object(config) = json!({
        "arm": ARM, "d": request.embedding.dims, "dq": request.relevance.dq,
        "top": request.read.top, "soft": request.read.soft, "bands": request.relevance.bands,
        "use_att": true, "use_memory": false, "memory_semantics": null,
        "attention": request.read.attention,
    }) else {
        unreachable!("an object literal")
    };
    config
}

/// Fit every stage in order. `report` observes; it cannot change a result.
pub fn fit(
    prepared: Prepared,
    cancel: &dyn Fn() -> bool,
    report: &dyn Fn(Stage, Event),
) -> Result<Fitted> {
    let Prepared {
        request,
        base,
        exact: held,
    } = prepared;
    let start = |stage| report(stage, Event::Start(Mark::Start));
    let done = |stage, v| report(stage, Event::Done(Mark::Done, v));

    start(Stage::Embedding);
    let ids = |s: &Vec<u32>| s.iter().map(|&t| t as usize).collect::<Vec<_>>();
    let statistics: Vec<Vec<usize>> = base.statistics.iter().map(ids).collect();
    let e = &request.embedding;
    let spec = PpmiSpec {
        offsets: e.offsets.clone(),
        alpha: e.alpha,
    };
    let budget = SvdBudget {
        oversample: e.oversample,
        power_iters: e.power_iters,
        seed: e.seed,
        max_sweeps: e.max_sweeps,
    };
    let words = embedding(
        &ppmi(&statistics, base.vocab.len(), &spec)?,
        e.dims,
        &budget,
    )?;
    done(
        Stage::Embedding,
        json!({"words": words.rows(), "dims": words.cols()}),
    );

    start(Stage::Relevance);
    let r = &request.relevance;
    let spec = InputSpec {
        dq: r.dq,
        norm_floor: r.norm_floor,
    };
    let tables = inputs(&words, &statistics, spec)?;
    let map = baseline_map(&tables, &statistics, r.map_ridge_scale)?;
    let read = relevance(&tables, &map, &statistics, r.bands, r.fit_ridge_scale)?;
    drop(statistics);
    done(
        Stage::Relevance,
        json!({"sentences": base.statistics.len()}),
    );

    // before the readout, the long stage: a memory its settings cannot hold is refused first
    start(Stage::ExactMemory);
    let docs: Vec<&[u32]> = held.memory.iter().map(Vec::as_slice).collect();
    let m = &request.exact_memory;
    let settings = ExactConfig {
        order: m.order,
        discount: m.discount,
        floor: m.floor,
    };
    let memory = Arc::new(ExactMemory::build_documents(
        &docs,
        base.vocab.len() + 1,
        settings,
    )?);
    let rows: Vec<usize> = memory.tables().iter().map(|t| t.len()).collect();
    done(
        Stage::ExactMemory,
        json!({"documents": docs.len(), "rows": rows}),
    );

    let splits = [&request.statistics, &request.readout];
    let sources = json!(splits.map(Split::record));
    let mut model = NativeModel {
        vocab: base.vocab,
        arrays: BTreeMap::from([
            ("ein".into(), table(tables.ein())),
            ("eq1".into(), table(tables.eq1())),
            ("m".into(), table(&read.m)),
            (
                "bb".into(),
                Array::new(vec![read.bb.len()], read.bb.to_vec()),
            ),
        ]),
        ints: BTreeMap::new(),
        config: config(&request),
        provenance: Value::Null,
    };

    start(Stage::Readout);
    let progress = |p| report(Stage::Readout, Event::Progress(p));
    let blank = model.clone().before_readout(policies())?;
    let f = &request.readout_fit;
    let head = readout(
        &blank,
        &base.readout,
        [f.lam_w, f.lam_b],
        f.limits,
        cancel,
        &progress,
    )
    .map_err(|e| Refusal::Fit(Stage::Readout, e))?;
    let head_outcome = outcome(&head);
    let shape = vec![blank.width() + 1, blank.v1()];
    drop(blank);
    model
        .arrays
        .insert("w".into(), Array::new(shape, head.parameters));
    model.provenance = json!({
        "writer": WRITER, "sources": sources,
        "settings": recorded(json!({"min_count": request.min_count, "embedding": e, "relevance": r,
            "read": request.read, "readout": f})),
        "readout_rows": {"rule": READOUT_ROWS, "sentences": base.readout.iter().map(Vec::len).sum::<usize>(),
            "documents": base.readout.len()},
        "readout": decimals(head_outcome.clone()),
    });
    done(Stage::Readout, head_outcome);

    start(Stage::Mixture);
    let progress = |p| report(Stage::Mixture, Event::Progress(p));
    let live = Model::from_checkpoint_base_only(&model.parts(PathBuf::new(), policies()))?;
    let x = &request.mixture;
    let from = ExactMixConfig {
        k_base: x.start[0],
        w: x.start[1],
        floor: x.floor,
        prefix: held.prefix.clone(),
    };
    let (weights, alone, check, check_alone, checked) = mixture(
        &live,
        memory.clone(),
        from,
        &held.train,
        &held.check,
        x.limits,
        cancel,
        &progress,
    )
    .map_err(|e| Refusal::Fit(Stage::Mixture, e))?;
    let (k_base, w) = (weights.parameters[0], weights.parameters[1]);
    let mut mix_outcome = outcome(&weights);
    mix_outcome["k_base"] = json!(k_base);
    mix_outcome["w"] = json!(w);
    mix_outcome["base_alone"] = json!(alone);
    mix_outcome["check"] =
        json!({"objective": check, "base_alone": check_alone, "positions": checked});
    let stage = |sources: &Value, rest: Value| {
        let mut p = json!({"writer": WRITER, "sources": sources});
        p.as_object_mut().expect("an object").extend(match rest {
            Value::Object(o) => o,
            _ => Map::new(),
        });
        p
    };
    let provenance = BTreeMap::from([
        (
            exact::NAME.into(),
            stage(&sources, json!({"settings": recorded(m)})),
        ),
        (
            mixed::NAME.into(),
            stage(
                &json!([request.heldout.record()]),
                json!({"settings": recorded(x), "fit": decimals(mix_outcome.clone())}),
            ),
        ),
        (
            crate::sections::COMPOSITION.into(),
            stage(&sources, Value::Null),
        ),
    ]);
    done(Stage::Mixture, mix_outcome);
    let sections = Sections {
        exact: Some(memory),
        mixture: Some(Mixture {
            exact: Some(ExactMix::LogLinear {
                k_base,
                w,
                floor: x.floor,
            }),
            mask_terms: vec![],
        }),
        composition: vec![CompositionStage::ExactMemory],
        exact_prefix: held.prefix,
        ..Default::default()
    };
    Ok(Fitted {
        model,
        sections,
        provenance,
        population: population(&request),
    })
}

/// One digest of all the text the model saw: each split's name and manifest digest, in a fixed order.
fn population(r: &Request) -> String {
    let splits = [&r.statistics, &r.readout, &r.heldout].map(|s| [&s.role, &s.sha256]);
    sha256_hex(json!(splits).to_string().as_bytes())
}

impl Fitted {
    /// Write the checkpoint and return its id. `engine` is the digest of the running program.
    pub fn save(&self, out: &Path, engine: String, created: &str) -> Result<String> {
        let hashes = NativeHashes {
            engine,
            population: self.population.clone(),
        };
        Ok(write_native(
            &self.model,
            &self.sections,
            policies(),
            &self.provenance,
            &[],
            &hashes,
            out,
            created,
        )?)
    }
}
