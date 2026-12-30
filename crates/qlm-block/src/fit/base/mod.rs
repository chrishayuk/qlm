//! The base model from prepared text: embedding, relevance, exact memory, readout and mixture, each by its own
//! acquisition procedure, saved as one revision.
//!
//! The caller's [`Request`] declares every setting and budget, and the shape of the model; nothing here supplies one.
//! The stages are the ones [`super::embed`], [`super::relevance`] and [`super::native`] define, and this module only
//! orders them. No stage receives credit through another: the readout is fitted over frozen inputs, and the mixture over
//! both.
//!
//! A second request, [`recount`], counts another text's exact memory over a finished model and fits only the
//! mixture. [`Task`] is either request.
//!
//! Layout: [`request`] (what is asked for), [`prepared`] (its verified text), [`parent`] (a finished model to build
//! on), `exact` (the stages both requests share), `record` (provenance), `refusal` (why not).
use super::embed::{embedding, ppmi, PpmiSpec};
use super::native::{readout, Progress};
use super::relevance::{baseline_map, inputs, relevance, InputSpec};
use crate::fit::factorise::SvdBudget;
use crate::saved::{provenance::BASE, Made};
use crate::{Addressing, Arm, AttentionConfig, Embeddings, ExactMemory, Model, Readout};
use serde::Serialize;
use serde_json::{json, Value};
use std::sync::Arc;

pub mod composed;
mod exact;
pub mod parent;
pub mod prepared;
mod record;
pub(super) use record::{decimals, outcome};
pub mod recount;
mod refusal;
pub mod request;
mod task;

pub use prepared::Prepared;
pub use refusal::Refusal;
pub use request::Request;
pub use task::{Product, Task};

use exact::Heldout;
use record::{recorded, records, MEMORY_DOCUMENTS, READOUT_ROWS, WRITER};
pub use request::Split;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Corpus,
    Embedding,
    Relevance,
    ExactMemory,
    Readout,
    Mixture,
    /// A step of a composed read's fit ([`composed`]).
    ReuseRead(crate::fit::reuse::Step),
    ClauseRead(crate::fit::clauses::Step),
    SelectedRead,
}

impl Stage {
    /// The stage as refusals and the progress log name it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Corpus => "corpus",
            Self::Embedding => "embedding",
            Self::Relevance => "relevance",
            Self::ExactMemory => "exact_memory",
            Self::Readout => "readout",
            Self::Mixture => "mixture",
            Self::ReuseRead(crate::fit::reuse::Step::Gate) => "reuse_read.gate",
            Self::ReuseRead(crate::fit::reuse::Step::Words) => "reuse_read.words",
            Self::ClauseRead(crate::fit::clauses::Step::Clause) => "clause_read.clause",
            Self::ClauseRead(crate::fit::clauses::Step::Word) => "clause_read.word",
            Self::SelectedRead => "selected_read",
        }
    }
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

/// Who watches a fit and who may stop it.
#[derive(Clone, Copy)]
struct Observer<'a> {
    cancel: &'a dyn Fn() -> bool,
    report: &'a dyn Fn(Stage, Event),
}

impl Observer<'_> {
    fn start(self, stage: Stage) -> Result<(), Refusal> {
        if (self.cancel)() {
            return Err(Refusal::Cancelled(stage));
        }
        (self.report)(stage, Event::Start(Mark::Start));
        Ok(())
    }

    fn done(self, stage: Stage, measured: Value) {
        (self.report)(stage, Event::Done(Mark::Done, measured));
    }
}

/// Fit every stage in order. `report` observes; it cannot change a result. `cancel` is asked at every row the readout and
/// the mixture read and before every other stage, whose kernels run to their end once started.
pub fn fit(
    prepared: Prepared,
    cancel: &dyn Fn() -> bool,
    report: &dyn Fn(Stage, Event),
) -> Result<Made, Refusal> {
    let Prepared {
        request,
        request_sha256,
        base,
        exact: held,
    } = prepared;
    let observer = Observer { cancel, report };
    let start = |stage| observer.start(stage);
    let done = |stage, v| observer.done(stage, v);

    start(Stage::Embedding)?;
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

    start(Stage::Relevance)?;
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
    start(Stage::ExactMemory)?;
    let docs: Vec<&[u32]> = held.memory.iter().map(Vec::as_slice).collect();
    let m = &request.exact_memory;
    let memory = Arc::new(ExactMemory::build_documents(
        &docs,
        base.vocab.len() + 1,
        m.config(),
    )?);
    done(Stage::ExactMemory, exact::counted(&memory, docs.len()));

    let splits = [&request.statistics, &request.readout];
    let sources = json!(splits.map(Split::record));
    let v = base.vocab.len();
    let din = 2 * words.cols();
    let mut model = Model {
        id: String::new(),
        derivation: None,
        arm: Arm {
            attention: true,
            memory: false,
        },
        v,
        embed: Embeddings::dense(words.cols(), tables.ein().data().to_vec()),
        values: None,
        address: Addressing {
            q1: r.dq + 1,
            eq1: tables.eq1().data().to_vec(),
            bands: r.bands,
        },
        relevance: crate::Relevance {
            m: read.m.data().to_vec(),
            bb: read.bb,
            qb: None,
        },
        top: request.read.top,
        attention: AttentionConfig::from_json(&request.read.attention)
            .map_err(|e| Refusal::Saved(e.into()))?,
        memory: None,
        // before its fit the readout prefers no word
        readout: Readout {
            din,
            v1: v + 1,
            w: vec![0.0; (din + 1) * (v + 1)],
        },
    };

    start(Stage::Readout)?;
    let progress = |p| report(Stage::Readout, Event::Progress(p));
    let f = &request.readout_fit;
    let head = readout(
        &model,
        &base.readout,
        [f.lam_w, f.lam_b],
        f.limits,
        cancel,
        &progress,
    )
    .map_err(Refusal::of(Stage::Readout))?;
    let head_outcome = outcome(&head);
    model.readout.w = head.parameters;
    let learned = json!({
        "writer": WRITER, "sources": sources, "request_sha256": request_sha256,
        "settings": recorded(json!({"model": request.model, "min_count": request.min_count, "embedding": e, "relevance": r,
            "read": request.read, "readout": f})),
        "readout_rows": {"rule": READOUT_ROWS, "sentences": base.readout.iter().map(Vec::len).sum::<usize>(),
            "documents": base.readout.len()},
        "readout": decimals(head_outcome.clone()),
    });
    done(Stage::Readout, head_outcome);

    start(Stage::Mixture)?;
    let x = &request.mixture;
    let heldout = Heldout {
        prefix: &held.prefix,
        train: &held.train,
        check: &held.check,
    };
    let (mix, measured) = exact::mix(&model, &memory, x, &heldout, observer)?;
    let mut parts = exact::provenance(
        [&sources, &json!([request.heldout.record()])],
        m,
        json!({"rule": MEMORY_DOCUMENTS, "documents": docs.len()}),
        x,
        &measured,
    );
    done(Stage::Mixture, measured);
    let sections = exact::composed(memory, mix, held.prefix);
    if cancel() {
        return Err(Refusal::Cancelled(Stage::Mixture));
    }
    parts.insert(BASE.into(), learned);
    Ok(Made {
        model,
        sections,
        words: base.vocab,
        records: records(&parts)?,
        population: request.population(),
        label: None,
        earlier: vec![],
    })
}
