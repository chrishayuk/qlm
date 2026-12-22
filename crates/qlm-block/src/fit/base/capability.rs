//! Cumulative training of executable model data from typed examples.
//! No text binding or automatic invocation is implied by library membership.
use super::{Refusal, Stage};
use crate::sections::{replace_native, EntryPoint};
use crate::{ModelLibrary, Sections};
use qlm_format::{Checkpoint, NativeHashes};
use qlm_program::graph::{Memory, Operation, StepBound};
use qlm_store::Reg;
use qlm_synth::{enumerate, json::parse_request};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub parent: PathBuf,
    pub parent_id: String,
    pub search: Value,
}

pub struct Fitted {
    parent: Checkpoint,
    library: ModelLibrary,
    pub(super) record: Value,
}

pub(super) fn fit(r: Request, cancel: &(dyn Fn() -> bool + Sync)) -> Result<Fitted, Refusal> {
    let bad = Refusal::Capability;
    let parent = Checkpoint::open(&r.parent)?;
    if parent.id != r.parent_id {
        return Err(bad("parent id mismatch".into()));
    }
    let sections = Sections::from_checkpoint(&parent)?;
    let mut library = sections
        .capabilities
        .as_ref()
        .map(|m| m.library().clone())
        .unwrap_or_default();
    // A caller supplies observations and limits. Only the frozen parent supplies calls.
    for key in [
        "library",
        "capabilities",
        "select",
        "graph",
        "budget",
        "time_limit_secs",
        "calls",
    ] {
        if r.search.get(key).is_some() {
            return Err(bad(format!("unexpected search field {key}")));
        }
    }
    let req = parse_request(&r.search).map_err(bad)?;
    let (plan, mut meter) = req
        .terms
        .ok_or_else(|| bad("expected bounded terms".into()))?;
    if req.task.vocabulary.read
        || req
            .initial
            .iter()
            .chain(&req.pool)
            .any(|e| !e.memory.is_empty() || e.inputs.is_empty())
    {
        return Err(bad("expected explicit inputs and no memory".into()));
    }
    let operations = library
        .entries()
        .map(|(id, _)| library.get(id))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| bad(format!("{e:?}")))?;
    let stop = AtomicBool::new(false);
    let outcome = std::thread::scope(|scope| {
        let job = scope.spawn(|| {
            enumerate::acquire(
                &req.task,
                &operations,
                &req.initial,
                &req.pool,
                plan,
                &mut meter,
                Some(&stop),
            )
        });
        while !job.is_finished() {
            if cancel() {
                stop.store(true, Ordering::Relaxed);
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        job.join().expect("acquisition worker")
    })
    .map_err(|e| bad(format!("{e:?}")))?;
    if stop.load(Ordering::Relaxed) || cancel() {
        return Err(Refusal::Cancelled(Stage::Capability));
    }
    let p = outcome
        .program
        .ok_or_else(|| bad(format!("search stopped: {:?}", outcome.status)))?;
    let max = req
        .initial
        .iter()
        .chain(&req.pool)
        .map(|e| e.budget)
        .max()
        .unwrap();
    let op = Operation {
        graph: p.graph,
        data: p.frame.data,
        constants: p
            .frame
            .constants
            .into_iter()
            .map(qlm_alu::Value::int)
            .collect(),
        inputs: req.initial[0].inputs.iter().map(|&(i, _)| Reg(i)).collect(),
        outputs: vec![Reg(req.task.output)],
        memory: Memory::None,
        steps: StepBound {
            base: max,
            per_unit: 0,
            max,
        },
    };
    let before = library.len();
    let id = library.insert(&op).map_err(|e| bad(format!("{e:?}")))?;
    let mut model = ModelLibrary::new(library).map_err(bad)?;
    if let Some(old) = sections.capabilities {
        model = model
            .with_provenance(old.provenances().clone())
            .map_err(bad)?;
    }
    let dependencies = op
        .graph
        .operations
        .iter()
        .map(|o| qlm_program::capability::id(o).map(|x| x.to_string()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| bad(format!("{e:?}")))?;
    let record = json!({"id":id.to_string(),"parent":parent.id,"before":before,"after":model.len(),"dependencies":dependencies,
       "search_sha256":qlm_format::sha256_hex(r.search.to_string().as_bytes()),"examples":req.initial.len()+req.pool.len(),
       "expansions":meter.expansions,"steps":meter.work.used});
    Ok(Fitted {
        parent,
        library: model,
        record,
    })
}

impl Fitted {
    pub(super) fn save(
        &self,
        out: &Path,
        engine: String,
        created: &str,
    ) -> qlm_format::Result<String> {
        let mut history = self
            .parent
            .manifest
            .pointer("/provenance/sections/capabilities/fits")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        history.push(self.record.clone());
        let provenance = json!({"writer":"qlm fit, task capability","sources":[],"fits":history});
        let sections = Sections {
            capabilities: Some(self.library.clone()),
            ..Sections::default()
        };
        let population = qlm_format::sha256_hex(
            json!([self.parent.id, self.record["search_sha256"]])
                .to_string()
                .as_bytes(),
        );
        replace_native(
            &self.parent,
            out,
            &sections,
            &[("capabilities".into(), provenance)].into(),
            &NativeHashes { engine, population },
            EntryPoint::CapabilityTask,
            created,
        )
    }
}
