//! The base model from prepared text: embedding, relevance, exact memory, readout and mixture, each by its own
//! acquisition procedure, saved as one format-3 checkpoint.
//!
//! The caller's [`Request`] declares every setting and budget, and the shape of the model; nothing here supplies one.
//! The stages are the ones [`super::embed`], [`super::relevance`] and [`super::native`] define, and this module only
//! orders them. No stage receives credit through another: the readout is fitted over frozen inputs, and the mixture over
//! both.
//!
//! **Policies are not in the request.** Format 3 requires all seven policy groups and admits only an explicit null for
//! each, because no read it admits consumes one ([`qlm_format::native::NativeRefusal::UnreadPolicy`]). There is nothing
//! to choose, so a request that names a policy is refused as an unknown field and the checkpoint states the nulls. When
//! a read consumes a group, that group becomes a declared field here.
//!
//! Layout: [`request`] (what is asked for), [`prepared`] (its verified text), `record` (config and provenance),
//! `refusal` (why not).
use super::embed::{embedding, ppmi, PpmiSpec};
use super::native::{mixture, readout, Progress};
use super::relevance::{baseline_map, inputs, relevance, InputSpec};
use crate::compose::ExactMixConfig;
use crate::mix::ExactMix;
use crate::sections::{
    exact, mixture as mixed, write_native, EntryPoint, Mixture, NativeModel, Sections,
};
use crate::{ExactConfig, ExactMemory, Model};
use qlm_format::{Array, NativeHashes};
use qlm_wgraph::factorise::SvdBudget;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub mod prepared;
mod record;
mod refusal;
pub mod request;

pub use prepared::Prepared;
pub use refusal::Refusal;
pub use request::Request;

use record::{
    config, decimals, outcome, policies, recorded, section, table, MEMORY_DOCUMENTS, READOUT_ROWS,
    WRITER,
};
use request::{Split, COMPOSITION};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Corpus,
    Embedding,
    Relevance,
    ExactMemory,
    Readout,
    Mixture,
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

/// A fitted base model, not yet saved.
pub struct Fitted {
    model: NativeModel,
    sections: Sections,
    provenance: BTreeMap<String, Value>,
    population: String,
}

/// Fit every stage in order. `report` observes; it cannot change a result. `cancel` is asked at every row the readout and
/// the mixture read and before every other stage, whose kernels run to their end once started.
pub fn fit(
    prepared: Prepared,
    cancel: &dyn Fn() -> bool,
    report: &dyn Fn(Stage, Event),
) -> Result<Fitted, Refusal> {
    let Prepared {
        request,
        request_sha256,
        base,
        exact: held,
    } = prepared;
    let start = |stage| {
        if cancel() {
            return Err(Refusal::Cancelled(stage));
        }
        report(stage, Event::Start(Mark::Start));
        Ok(())
    };
    let done = |stage, v| report(stage, Event::Done(Mark::Done, v));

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

    start(Stage::Readout)?;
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
    .map_err(Refusal::of(Stage::Readout))?;
    let head_outcome = outcome(&head);
    let shape = vec![blank.width() + 1, blank.v1()];
    drop(blank);
    model
        .arrays
        .insert("w".into(), Array::new(shape, head.parameters));
    model.provenance = json!({
        "writer": WRITER, "sources": sources, "request_sha256": request_sha256,
        "settings": recorded(json!({"model": request.model, "min_count": request.min_count, "embedding": e, "relevance": r,
            "read": request.read, "readout": f})),
        "readout_rows": {"rule": READOUT_ROWS, "sentences": base.readout.iter().map(Vec::len).sum::<usize>(),
            "documents": base.readout.len()},
        "readout": decimals(head_outcome.clone()),
    });
    done(Stage::Readout, head_outcome);

    start(Stage::Mixture)?;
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
    .map_err(Refusal::of(Stage::Mixture))?;
    let (k_base, w) = (weights.parameters[0], weights.parameters[1]);
    let mut mix_outcome = outcome(&weights);
    mix_outcome["k_base"] = json!(k_base);
    mix_outcome["w"] = json!(w);
    mix_outcome["base_alone"] = json!(alone);
    mix_outcome["check"] =
        json!({"objective": check, "base_alone": check_alone, "positions": checked});
    let provenance = BTreeMap::from([
        (
            exact::NAME.into(),
            section(
                &sources,
                json!({"settings": recorded(m),
                    "counted": {"rule": MEMORY_DOCUMENTS, "documents": docs.len()}}),
            ),
        ),
        (
            mixed::NAME.into(),
            section(
                &json!([request.heldout.record()]),
                json!({"settings": recorded(x), "fit": decimals(mix_outcome.clone())}),
            ),
        ),
        (
            crate::sections::COMPOSITION.into(),
            section(&sources, Value::Null),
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
        composition: COMPOSITION.to_vec(),
        exact_prefix: held.prefix,
        ..Default::default()
    };
    if cancel() {
        return Err(Refusal::Cancelled(Stage::Mixture));
    }
    Ok(Fitted {
        model,
        sections,
        provenance,
        population: request.population(),
    })
}

impl Fitted {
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
        Ok(write_native(
            &self.model,
            &self.sections,
            policies(),
            &self.provenance,
            &[],
            &hashes,
            by,
            out,
            created,
        )?)
    }
}
