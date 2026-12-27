//! [`write_native`]: a format-3 checkpoint from fitted parts alone (docs/architecture/del4-native-format.md, "Export
//! without a base"). The model's own arrays and config are given as [`NativeModel`], never read from a checkpoint;
//! the sections are assembled by the same code as [`super::write`]'s; the format's rules are checked by
//! [`qlm_format::write_native`] and the model config's by [`crate::model::native_config`].

use super::fields::bad;
use super::write::{assemble, replacement, Assembled, Object, PARENTS};
use super::{Dependency, Sections};
use crate::model::native_config;
use crate::Model;
use qlm_format::native::{NativeHashes, HASHES, POLICIES};
use qlm_format::{Array, Checkpoint, IntArray, Result, VERSION_NATIVE};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The provenance key of the model's own stages (embedding, attention, readout): one object like a section's,
/// `{"writer", "sources": [{"path", "sha256"}]}`.
pub const MODEL_PROVENANCE: &str = "model";
/// The provenance key of the build that wrote a checkpoint.
const ENGINE_REVISION: &str = "engine_revision";

/// The provenance key naming the entry point that wrote the checkpoint.
pub const ENTRY_POINT: &str = "entry_point";

/// Which entry point wrote a checkpoint. Each passes its own, never one its caller supplied, so a model that a command
/// fitted can be told from one that Python assembled. It records a route. It is no signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryPoint {
    /// `qlm fit` with `"task": "reuse_read"`, and so on for the other two composed reads.
    ReuseTask,
    ClauseTask,
    SelectedTask,
    FitCommand,
    /// The fit command over a finished checkpoint.
    RecountCommand,
    AcquireCommand,
    /// The example that writes a supplied program as an occurrence read.
    ProgramExample,
    PythonBinding,
    /// `qlm_api::acquisition::save`, the supported library route: it passes the running program's digest itself.
    AcquisitionApi,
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
            Self::ProgramExample => "program_read example",
            Self::PythonBinding => "qlm.block.write_sections",
            Self::AcquisitionApi => "qlm_api::acquisition::save",
        }
    }
}

/// The model's own parts, as fitted: its vocabulary, arrays, config and their provenance. No section's arrays or
/// config keys, no `requires` and no `policies` (the checkpoint's are given to [`write_native`]).
#[derive(Clone, Debug)]
pub struct NativeModel {
    pub vocab: Vec<String>,
    pub arrays: BTreeMap<String, Array>,
    pub ints: BTreeMap<String, IntArray>,
    pub config: Map<String, Value>,
    /// `{"writer", "sources": [{"path", "sha256"}]}` for the model's own stages.
    pub provenance: Value,
}

fn sourced(p: &Value) -> bool {
    p.get("writer").is_some_and(Value::is_string)
        && p.get("sources").and_then(Value::as_array).is_some_and(|s| {
            s.iter().all(|x| {
                x.get("path").is_some_and(Value::is_string)
                    && x.get("sha256").is_some_and(Value::is_string)
            })
        })
}

/// The shared admission boundary for native acquisition and writing. Check
/// all supplied section names before a consumer can discard a section.
pub(crate) fn check_parts(model: &NativeModel, sections: &Sections) -> Result<()> {
    if let Some(k) = native_config::WRITER_KEYS
        .iter()
        .find(|k| model.config.contains_key(**k))
    {
        return bad(format!("the model config holds {k}, which the writer sets"));
    }
    native_config::check(&model.config)?;
    native_config::check_admitted(&model.config)?;
    // the sections given, by name, before anything else reads them: format 3 admits the reads of NATIVE_READS
    // (their content is checked on the assembled config below)
    let (given, _) = sections.to_parts(&model.vocab)?;
    for (n, _) in given {
        native_config::check_admitted_name(n)?;
    }
    if !sourced(&model.provenance) {
        return bad(format!(
            "provenance of the model ({MODEL_PROVENANCE}): an object with \"writer\" and \"sources\" [{{\"path\", \"sha256\"}}]"
        ));
    }
    Ok(())
}

/// Write a format-3 checkpoint at `out`: `model`, with its `sections` (format 3 admits the base model's language-only
/// stages, the reads of [`super::NATIVE_READS`] and null policies; anything else is refused:
/// [`native_config::check_admitted`]), `policies` as `config.policies`, per-section `provenance` as for [`super::write`], `dependencies`
/// recorded as there, `hashes` (engine binary and acquisition population) recorded with the config's hash, and
/// `entry_point` as `provenance.entry_point`.
///
/// Before anything is written, the model is loaded from these parts ([`Model::from_checkpoint_base_only`]): a
/// part that does not make a model is refused here, not by a later reader. Refuses the format's own refusals
/// ([`qlm_format::NativeRefusal`]), the model config's ([`native_config::check`]), keys the writer sets, model
/// provenance without its writer and sources, and everything [`super::write`] refuses of the sections. Returns the
/// checkpoint id. [`unwritten_native`] assembles the same checkpoint without writing it.
#[allow(clippy::too_many_arguments)]
pub fn write_native(
    model: &NativeModel,
    sections: &Sections,
    policies: Value,
    provenance: &BTreeMap<String, Value>,
    dependencies: &[Dependency],
    hashes: &NativeHashes,
    entry_point: EntryPoint,
    out: impl AsRef<Path>,
    created: &str,
) -> Result<String> {
    let at = out.as_ref().to_path_buf();
    let (a, prov) = native_parts(
        model,
        sections,
        policies,
        provenance,
        dependencies,
        entry_point,
        at,
    )?;
    qlm_format::write_native(
        out,
        &a.floats,
        &a.ints,
        &model.vocab,
        a.config,
        a.data,
        prov,
        hashes,
        created,
    )
}

/// The checkpoint [`write_native`] would write from the same arguments and `created`, assembled by the same code and
/// not written ([`qlm_format::unwritten_native`]): the same manifest and checkpoint id, with an empty `path`. Refuses
/// what [`write_native`] refuses, except an existing output.
#[allow(clippy::too_many_arguments)]
pub fn unwritten_native(
    model: &NativeModel,
    sections: &Sections,
    policies: Value,
    provenance: &BTreeMap<String, Value>,
    dependencies: &[Dependency],
    hashes: &NativeHashes,
    entry_point: EntryPoint,
    created: &str,
) -> Result<Checkpoint> {
    let at = PathBuf::new();
    let (a, prov) = native_parts(
        model,
        sections,
        policies,
        provenance,
        dependencies,
        entry_point,
        at,
    )?;
    qlm_format::unwritten_native(
        a.floats,
        a.ints,
        model.vocab.clone(),
        a.config,
        a.data,
        prov,
        hashes,
        created,
    )
}

/// The checked, assembled parts of [`write_native`] and [`unwritten_native`], and the provenance they record.
/// `at` names the checkpoint in the model loader's refusals.
fn native_parts(
    model: &NativeModel,
    sections: &Sections,
    policies: Value,
    provenance: &BTreeMap<String, Value>,
    dependencies: &[Dependency],
    entry_point: EntryPoint,
    at: PathBuf,
) -> Result<(Assembled, Map<String, Value>)> {
    check_parts(model, sections)?;
    let deps = Dependency::manifest(dependencies)?;
    let parts = model.parts(at, policies);
    let m = Model::from_checkpoint_base_only(&parts)?;
    sections.check()?;
    if !sections.model.is_empty() {
        sections.model.clone().apply(m)?;
    }
    let mut a = assemble(&parts, sections, provenance, |po: &mut Object, secs| {
        po.insert(MODEL_PROVENANCE.into(), model.provenance.clone());
        po.insert(ENTRY_POINT.into(), entry_point.name().into());
        po.insert("sections".into(), Value::Object(secs));
        if let Some(d) = deps {
            po.insert("dependencies".into(), d);
        }
        Ok(())
    })?;
    let Value::Object(prov) = std::mem::take(&mut a.provenance) else {
        return bad("the assembled provenance is not an object");
    };
    // the assembled config carries every section given: a read among them is refused before anything is written
    match &a.config {
        Value::Object(c) => native_config::check_admitted(c)?,
        _ => return bad("the assembled config is not an object"),
    }
    Ok((a, prov))
}

/// Write a native copy of the native checkpoint `parent` with `sections` in place of its own, as [`super::replace`]
/// does. The copy records this build and `hashes` as its own. The parent's engine revision and hashes move to the entry
/// this step adds to `provenance.parents`, under `recorded`, with the name of its entry point. The copy's is `by`.
/// Refuses a parent of another format version.
pub fn replace_native(
    parent: &Checkpoint,
    out: impl AsRef<Path>,
    sections: &Sections,
    provenance: &BTreeMap<String, Value>,
    hashes: &NativeHashes,
    by: EntryPoint,
    created: &str,
) -> Result<String> {
    if parent.format_version() != VERSION_NATIVE {
        return bad(format!(
            "a native copy needs a v{VERSION_NATIVE} parent, not v{}",
            parent.format_version()
        ));
    }
    let a = replacement(parent, sections, provenance, None)?;
    let (Value::Object(config), Value::Object(mut prov)) = (&a.config, a.provenance) else {
        return bad("the assembled config or provenance is not an object");
    };
    native_config::check(config)?;
    native_config::check_admitted(config)?;
    let recorded: Map<String, Value> = [ENGINE_REVISION, HASHES, ENTRY_POINT]
        .iter()
        .filter_map(|&k| prov.remove(k).map(|v| (k.into(), v)))
        .collect();
    if let Some(step) = prov
        .get_mut(PARENTS)
        .and_then(Value::as_array_mut)
        .and_then(|steps| steps.last_mut())
    {
        step["recorded"] = Value::Object(recorded);
    }
    prov.insert(ENTRY_POINT.into(), by.name().into());
    qlm_format::write_native(
        out,
        &a.floats,
        &a.ints,
        &parent.vocab,
        a.config,
        a.data,
        prov,
        hashes,
        created,
    )
}

impl NativeModel {
    /// The model's own parts of a written native checkpoint, without its sections' arrays and keys: what a later
    /// stage needs to write the same model with one more section.
    pub(crate) fn of_checkpoint(ck: &Checkpoint, sections: &Sections) -> Result<Self> {
        let (given, out) = sections.to_parts(&ck.vocab)?;
        let provenance = |k: &str| ck.manifest.get("provenance").and_then(|p| p.get(k));
        let (Some(config), Some(model)) = (
            ck.manifest.get("config").and_then(Value::as_object),
            provenance(MODEL_PROVENANCE),
        ) else {
            return bad("a native checkpoint has a config and its model's provenance");
        };
        let own = |k: &str| {
            !native_config::WRITER_KEYS.contains(&k) && !given.iter().any(|(name, _)| *name == k)
        };
        let keep = |(k, v): (&String, &Value)| own(k).then(|| (k.clone(), v.clone()));
        Ok(Self {
            vocab: ck.vocab.clone(),
            arrays: (ck.arrays.iter())
                .filter(|(k, _)| !out.floats.contains_key(*k))
                .map(|(k, a)| (k.clone(), a.clone()))
                .collect(),
            ints: (ck.ints.iter())
                .filter(|(k, _)| !out.ints.contains_key(*k))
                .map(|(k, a)| (k.clone(), a.clone()))
                .collect(),
            config: config.iter().filter_map(keep).collect(),
            provenance: model.clone(),
        })
    }

    pub(crate) fn parts(&self, path: PathBuf, policies: Value) -> Checkpoint {
        let mut config = self.config.clone();
        config.insert(POLICIES.into(), policies);
        // the model's parts as an unwritten checkpoint, read by the same loader and assembler as a written one
        Checkpoint {
            path,
            id: String::new(),
            manifest: json!({"config": Value::Object(config), "data": {}, "provenance": {}}),
            vocab: self.vocab.clone(),
            arrays: self.arrays.clone(),
            ints: self.ints.clone(),
        }
    }

    /// Load the pre-readout model through the native writer's in-memory loader.
    /// No fitted readout may enter the initial state.
    pub fn before_readout(mut self, policies: Value) -> Result<Model> {
        native_config::check(&self.config)?;
        native_config::check_admitted(&self.config)?;
        if self.arrays.contains_key("w")
            || self.config.get("arm").and_then(Value::as_str) != Some("F1")
        {
            return bad("readout acquisition requires F1 parts without w");
        }
        let Some(d) = self.arrays.get("ein").and_then(|a| a.shape.get(1)).copied() else {
            return bad("readout acquisition needs the embedding table");
        };
        let width = d
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| qlm_format::Error::Format("readout width overflow".into()))?;
        let v = self.vocab.len() + 1;
        let size = width
            .checked_mul(v)
            .ok_or_else(|| qlm_format::Error::Format("readout size overflow".into()))?;
        self.arrays
            .insert("w".into(), Array::new(vec![width, v], vec![0.; size]));
        Model::from_checkpoint_base_only(&self.parts(PathBuf::new(), policies))
    }
}
