//! A model that a fit made and that nobody has saved. Every fit ends in one, so they all save alike.
use super::{commit, name_of, of_commit, provenance, save, Opened, Parts, Provenance, Result};
use crate::{Model, Sections};
use knotrail::Pin;
use provenance::Record;
use serde_json::{json, Value};
use std::{collections::BTreeMap, path::Path};

/// Which entry point saved a model. Each passes its own, never one its caller supplied, so a model that a command
/// fitted can be told from one that Python assembled. It records a route. It is no signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryPoint {
    /// `qlm fit` with `"task": "reuse_read"`, and so on for the other two composed reads.
    ReuseTask,
    ClauseTask,
    SelectedTask,
    FitCommand,
    /// The fit command over a finished model.
    RecountCommand,
    AcquireCommand,
    PythonBinding,
    /// `qlm_api::acquisition::save`, the supported library route: it passes the running program's digest itself.
    AcquisitionApi,
    /// The declaration of graph calls over a model with programs.
    GraphCalls,
}

impl EntryPoint {
    pub fn name(self) -> &'static str {
        match self {
            Self::ReuseTask => "qlm fit, task reuse_read",
            Self::ClauseTask => "qlm fit, task clause_read",
            Self::SelectedTask => "qlm fit, task selected_read",
            Self::FitCommand => "qlm fit",
            Self::RecountCommand => "qlm fit with a parent",
            Self::AcquireCommand => "qlm acquire",
            Self::PythonBinding => "qlm.block.write_sections",
            Self::AcquisitionApi => "qlm_api::acquisition::save",
            Self::GraphCalls => "graph composition/1",
        }
    }
}

/// Who saves a model, and when. `engine` is the digest of the running program.
#[derive(Clone, Copy, Debug)]
pub struct Maker<'a> {
    pub by: EntryPoint,
    pub engine: Pin,
    pub created: &'a str,
}

/// The parts of a new model, and what each learned from.
#[derive(Clone, Debug)]
pub struct Made {
    pub model: Model,
    pub sections: Sections,
    pub words: Vec<String>,
    pub records: BTreeMap<String, Record>,
    /// The digest of everything it learned from.
    pub population: Pin,
    pub label: Option<String>,
    pub earlier: Vec<Value>,
}

impl Made {
    /// The model `parent` with nothing changed yet, and `parent` as the last model it was made from.
    pub fn over(parent: &Opened) -> Self {
        let p = &parent.provenance;
        let mut earlier = p.earlier.clone();
        earlier.push(json!({
            "model": parent.model.id, "engine_revision": p.engine_revision, "engine_sha256": name_of(&p.engine),
            "entry_point": p.entry_point, "created": p.created, "population_sha256": name_of(&p.population),
        }));
        Made {
            model: parent.model.clone(),
            sections: parent.sections.clone(),
            words: parent.words.clone(),
            records: p.records.clone(),
            population: p.population,
            label: p.label.clone(),
            earlier,
        }
    }

    /// Records what `part` learned from, in place of what was recorded before.
    pub fn learned(&mut self, part: &str, record: &Value) -> Result<()> {
        self.records.insert(part.into(), Record::of(record)?);
        Ok(())
    }

    /// Publishes it in a new repository and names its revision. Refuses a path that is taken.
    pub fn save(&self, to: &Path, by: Maker<'_>) -> Result<Pin> {
        save(self.parts(&self.provenance(by)), to)
    }

    /// The model that [`Self::save`] would publish with the same arguments, made by the same code, under the same name.
    pub fn unsaved(&self, by: Maker<'_>) -> Result<Opened> {
        of_commit(commit(self.parts(&self.provenance(by)))?)
    }

    fn parts<'a>(&'a self, provenance: &'a Provenance) -> Parts<'a> {
        Parts {
            model: &self.model,
            sections: &self.sections,
            words: &self.words,
            provenance,
        }
    }

    fn provenance(&self, by: Maker<'_>) -> Provenance {
        Provenance {
            engine_revision: qlm_format::ENGINE_REVISION.into(),
            engine: by.engine,
            entry_point: by.by.name().into(),
            created: by.created.into(),
            population: self.population,
            label: self.label.clone(),
            records: self.records.clone(),
            earlier: self.earlier.clone(),
        }
    }
}
