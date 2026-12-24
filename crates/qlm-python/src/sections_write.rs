//! `write_sections`: a base checkpoint plus sections, as a new checkpoint (the bindings of
//! qlm_block::sections::write), with its arguments' parsing.

use crate::args::err;
use crate::call::PyLibrary;
use crate::capability_address::PyCapabilityAddress;
use crate::compose::PyComposition;
use crate::exact::PyExactMemory;
use crate::interact::PyInteraction;
use crate::slots::PySlotData;
use crate::spell::PySpellData;
use crate::story_read::PyStoryRead;
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use qlm_block as b;
use qlm_block::sections::{self, CompositionStage};
use std::collections::BTreeMap;
fn stage(s: &str) -> PyResult<CompositionStage> {
    [
        CompositionStage::ExactMemory,
        CompositionStage::MaskTerms,
        CompositionStage::Slots,
        CompositionStage::Spell,
    ]
    .into_iter()
    .find(|x| x.name() == s)
    .ok_or_else(|| PyValueError::new_err(format!("unknown composition stage {s:?}")))
}

fn item<'py, T>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<T>
where
    T: for<'a> FromPyObject<'a, 'py, Error = PyErr>,
{
    let v = d
        .get_item(k)?
        .ok_or_else(|| PyValueError::new_err(format!("missing {k:?}")))?;
    v.extract::<T>()
        .map_err(|e| PyValueError::new_err(format!("{k}: {e}")))
}

fn only(d: &Bound<'_, PyDict>, what: &str, keys: &[&str]) -> PyResult<()> {
    for k in d.keys() {
        let k: String = k.extract()?;
        if !keys.contains(&k.as_str()) {
            return Err(PyValueError::new_err(format!("{what}: unknown key {k:?}")));
        }
    }
    Ok(())
}

/// mixture = {"exact": None | {"kind": "log_linear", "k_base", "w", "floor"}
///                         | {"kind": "linear", "floor", "bias", "coef": [...], "features": [...]},
///            "mask_terms": [{"mask": bool array, "g_unseen", "g_seen", "after_end": id | None}]}
fn story_params(d: &Bound<'_, PyDict>) -> PyResult<b::StoryParams> {
    const KEYS: [&str; 5] = [
        "cache_content",
        "cache_stop",
        "trigger",
        "signed",
        "in_sentence",
    ];
    only(d, "story_params", &KEYS)?;
    Ok(b::StoryParams {
        cache_content: item(d, "cache_content")?,
        cache_stop: item(d, "cache_stop")?,
        trigger: item(d, "trigger")?,
        signed: item(d, "signed")?,
        in_sentence: item(d, "in_sentence")?,
    })
}

fn mixture(d: &Bound<'_, PyDict>) -> PyResult<sections::Mixture> {
    only(d, "mixture", &["exact", "mask_terms"])?;
    let exact = match d.get_item("exact")? {
        None => None,
        Some(e) if e.is_none() => None,
        Some(e) => {
            let e = e.cast::<PyDict>()?;
            let kind: String = item(e, "kind")?;
            Some(match kind.as_str() {
                "log_linear" => {
                    only(e, "mixture.exact", &["kind", "k_base", "w", "floor"])?;
                    b::ExactMix::LogLinear {
                        k_base: item(e, "k_base")?,
                        w: item(e, "w")?,
                        floor: item(e, "floor")?,
                    }
                }
                "linear" => {
                    only(
                        e,
                        "mixture.exact",
                        &["kind", "floor", "bias", "coef", "features"],
                    )?;
                    let names: Vec<String> = item(e, "features")?;
                    b::ExactMix::Linear {
                        floor: item(e, "floor")?,
                        gate: b::Gate {
                            bias: item(e, "bias")?,
                            coef: item(e, "coef")?,
                        },
                        features: names
                            .iter()
                            .map(|n| b::GateFeature::parse(n).map_err(PyValueError::new_err))
                            .collect::<PyResult<_>>()?,
                    }
                }
                k => return Err(PyValueError::new_err(format!("mixture.exact kind {k:?}"))),
            })
        }
    };
    let mut mask_terms = Vec::new();
    if let Some(list) = d.get_item("mask_terms")? {
        for t in list.cast::<PyList>()?.iter() {
            let t = t.cast::<PyDict>()?;
            only(t, "mask term", &["mask", "g_unseen", "g_seen", "after_end"])?;
            let mo = t
                .get_item("mask")?
                .ok_or_else(|| PyValueError::new_err("mask term: missing \"mask\""))?;
            let m: PyReadonlyArray1<'_, bool> = mo
                .extract()
                .map_err(|e| PyValueError::new_err(format!("mask: {e}")))?;
            mask_terms.push(b::MaskTerm {
                mask: m.as_slice().map_err(err)?.to_vec(),
                g_unseen: item(t, "g_unseen")?,
                g_seen: item(t, "g_seen")?,
                after_end: item(t, "after_end")?,
            });
        }
    }
    Ok(sections::Mixture { exact, mask_terms })
}

/// read_policy = {"name": str, "description": JSON (no reals), "params": {name: float array}}
fn read_policy(d: &Bound<'_, PyDict>) -> PyResult<b::ReadPolicySection> {
    only(d, "read_policy", &["name", "description", "params"])?;
    let desc = d
        .get_item("description")?
        .ok_or_else(|| PyValueError::new_err("read_policy: missing \"description\""))?;
    let params = d
        .get_item("params")?
        .ok_or_else(|| PyValueError::new_err("read_policy: missing \"params\""))?;
    let mut out = Vec::new();
    for (k, v) in params.cast::<PyDict>()?.iter() {
        let a: numpy::PyReadonlyArrayDyn<'_, f64> = v
            .extract()
            .map_err(|e| PyValueError::new_err(format!("read_policy param: {e}")))?;
        let a = a.as_array();
        out.push((
            k.extract::<String>()?,
            qlm_format::Array::new(a.shape().to_vec(), a.iter().copied().collect()),
        ));
    }
    Ok(b::ReadPolicySection {
        name: item(d, "name")?,
        description: crate::from_py_json(d.py(), &desc)?,
        params: out,
    })
}

/// read_templates = {"params": {...}, "templates": {...}} (qlm_block::sections::ReadTemplates' JSON)
fn read_templates(d: &Bound<'_, PyDict>) -> PyResult<b::sections::ReadTemplates> {
    b::sections::ReadTemplates::from_json(&crate::from_py_json(d.py(), d.as_any())?).map_err(err)
}

/// steps = {"section": {...}, "arrays": {name: array}}: the steps section in its checkpoint format.
fn steps(d: &Bound<'_, PyDict>) -> PyResult<Vec<b::sections::StepSection>> {
    only(d, "steps", &["section", "arrays"])?;
    let need = |k: &str| {
        d.get_item(k)?
            .ok_or_else(|| PyValueError::new_err(format!("steps: missing {k:?}")))
    };
    let section = crate::from_py_json(d.py(), &need("section")?)?;
    let arrays = need("arrays")?;
    let arrays = arrays
        .cast::<PyDict>()
        .map_err(|_| PyValueError::new_err("steps arrays must be a dict"))?;
    let mut held = std::collections::BTreeMap::new();
    for (k, a) in arrays.iter() {
        let a: numpy::PyReadonlyArrayDyn<'_, f64> = a
            .extract()
            .map_err(|e| PyValueError::new_err(format!("steps array: {e}")))?;
        let a = a.as_array();
        let data: Vec<f64> = a.iter().copied().collect();
        held.insert(k.extract::<String>()?, (a.shape().to_vec(), data));
    }
    let used = std::cell::RefCell::new(std::collections::BTreeSet::new());
    let out = b::sections::steps::from_parts(&section, &|name, shape| {
        used.borrow_mut().insert(name.to_string());
        match held.get(name) {
            Some((s, data)) if s == shape => Ok(data.clone()),
            Some((s, _)) => Err(qlm_format::Error::Format(format!(
                "{name}: shape {s:?}, expected {shape:?}"
            ))),
            None => Err(qlm_format::Error::Format(format!(
                "steps lacks array {name}"
            ))),
        }
    })
    .map_err(err)?;
    match held.keys().find(|k| !used.borrow().contains(*k)) {
        Some(k) => Err(PyValueError::new_err(format!(
            "steps array {k} is not named by the section"
        ))),
        None => Ok(out),
    }
}

/// Write a new checkpoint at `out`: the checkpoint at `base` with sections added, or (with `native` in place of
/// `base`, None) a format-3 checkpoint from a native model's parts and these sections, with no base (see
/// `sections_native` for the dict; `replace`, `label`, `numeric_read` and `numeric_address` need a base). `exact` is a
/// qlm.learn.ExactMemory, and `exact_prefix` the token ids its history starts with at the start of a document (part of
/// the composition section; empty for none); `mixture` a dict (see the module); `slots` qlm.block.SlotData (its data,
/// parameters and tables; without tables, `slots_gamma` is the boost's strength); `spell` a qlm.SpellData with `spell_text` the text layer's name and, optionally,
/// `spell_max_words` the most spelled words a document may remember (the checkpoint's declared budget).
/// `composition` lists the stages innermost first; `provenance` maps each section written to
/// {"writer": str, "sources": [{"path", "sha256"}], ...}. Returns the new checkpoint id.
/// The model sections: `readout_refit` a refitted readout ((D + 1) x V1, replacing the base's),
/// `story_read` a qlm.StoryRead, `interaction` a qlm.Interaction, `story_params` a dict of the
/// five story coefficients (replacing the base's), `readout_rows` readout terms over named rows as
/// `BlockModel.with_readout_rows` takes them. `dependencies` ([{"path", "sha256"}]) is
/// recorded as provenance.dependencies, the frozen manifest of the files the checkpoint was
/// made from (part of its id).
/// `numeric_read` (with replace=True) replaces config.numeric_read.read, resolving ids against the
/// supplied or inherited library. The parent supplies all other numeric data.
/// `numeric_address` (a qlm.block.AddressTable, with `replace`): the parent's numeric read with that address table
/// (native E3), the only section replaced; give the numeric_read provenance.
/// `compose` (a qlm.Composition) persists a whole composition instead of the separate
/// composition sections: its data sections, the numeric read and the composition section
/// with the exact prefix and the slot rules (`spell_text` names its text layer, default
/// "sentences/1"); `read_policy` ({"name", "description", "params": {name: array}}) records a
/// named derivation policy's parameters. `capabilities` (a qlm.capabilities.Library) is written as the
/// `capabilities` section, the model's capability library by content id, with the promotion provenance it records
/// (`Library.provenance`); a composition that has a library writes it itself, and `capabilities` must then be that
/// library (its provenance is added). `capability_address` (a qlm.capabilities.CapabilityAddress) is written as the
/// `capability_address` section; every capability it names must be in the library written.
/// `steps` = {"section": the `steps` section's JSON (qlm_block::sections::steps), "arrays": {name: float64 array}}
/// places distribution steps in the composition's order; every array the section names must be given, with its
/// shape, and no other.
/// With `replace`, `base` may have sections: the ones given take the place of its own, or are added,
/// and everything else is copied unchanged; the copy records its parent and `label`
/// (qlm_block::sections::replace).
#[pyfunction]
#[pyo3(signature = (base, out, created, *, provenance, native=None, composition=Vec::new(), exact=None, exact_prefix=Vec::new(), mixture=None, slots=None, slots_gamma=None, spell=None, spell_text=None, spell_max_words=None, readout_refit=None, story_read=None, interaction=None, story_params=None, readout_rows=None, dependencies=None, compose=None, read_policy=None, read_templates=None, capabilities=None, capability_address=None, steps=None, numeric_address=None, numeric_read=None, replace=false, label=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_sections(
    py: Python<'_>,
    base: Option<&str>,
    out: &str,
    created: &str,
    provenance: &Bound<'_, PyDict>,
    native: Option<&Bound<'_, PyDict>>,
    composition: Vec<String>,
    exact: Option<PyRef<'_, PyExactMemory>>,
    exact_prefix: Vec<u32>,
    mixture: Option<&Bound<'_, PyDict>>,
    slots: Option<PyRef<'_, PySlotData>>,
    slots_gamma: Option<f64>,
    spell: Option<PyRef<'_, PySpellData>>,
    spell_text: Option<String>,
    spell_max_words: Option<u64>,
    readout_refit: Option<PyReadonlyArray2<'_, f64>>,
    story_read: Option<PyRef<'_, PyStoryRead>>,
    interaction: Option<PyRef<'_, PyInteraction>>,
    story_params: Option<&Bound<'_, PyDict>>,
    readout_rows: Option<&Bound<'_, PyDict>>,
    dependencies: Option<Vec<Bound<'_, PyDict>>>,
    compose: Option<PyRef<'_, PyComposition>>,
    read_policy: Option<&Bound<'_, PyDict>>,
    read_templates: Option<&Bound<'_, PyDict>>,
    capabilities: Option<PyRef<'_, PyLibrary>>,
    capability_address: Option<PyRef<'_, PyCapabilityAddress>>,
    steps: Option<&Bound<'_, PyDict>>,
    numeric_address: Option<PyRef<'_, crate::address_table::PyAddressTable>>,
    numeric_read: Option<&Bound<'_, PyDict>>,
    replace: bool,
    label: Option<&str>,
) -> PyResult<String> {
    // exactly one target: a base to add sections to (format 1 or 2), or a native model's parts (format 3)
    let target =
        match (base, native) {
            (Some(b), None) => Target::Base(qlm_format::Checkpoint::open(b).map_err(err)?),
            (None, Some(n)) => Target::Native(Box::new(crate::sections_native::parse(py, n)?)),
            _ => return Err(PyValueError::new_err(
                "give exactly one of base (a checkpoint path) and native (a native model's parts)",
            )),
        };
    let vocab = target.vocab().to_vec();
    let model = b::ModelSections {
        readout: readout_refit
            .map(|w| -> PyResult<b::Readout> {
                let (r, c) = w.as_array().dim();
                if r < 2 {
                    return Err(PyValueError::new_err("readout_refit is (D + 1) x V1"));
                }
                Ok(b::Readout {
                    din: r - 1,
                    v1: c,
                    w: crate::args::slice2(&w, "readout_refit")?.to_vec(),
                })
            })
            .transpose()?,
        story_read: story_read.map(|r| r.inner.clone()),
        interaction: interaction.map(|x| x.inner.clone()),
        story_params: story_params.map(self::story_params).transpose()?,
        readout_rows: readout_rows
            .map(|d| crate::readout::readout_rows(d, vocab.len() + 1))
            .transpose()?,
    };
    let deps = dependencies
        .unwrap_or_default()
        .iter()
        .map(|d| -> PyResult<sections::Dependency> {
            only(d, "a dependency", &["path", "sha256"])?;
            Ok(sections::Dependency {
                path: item(d, "path")?,
                sha256: item(d, "sha256")?,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let slots = match (slots, slots_gamma) {
        (None, None) => None,
        (None, Some(_)) => return Err(PyValueError::new_err("slots_gamma without slots")),
        (Some(s), g) => {
            let read = match (s.tables.as_ref(), g) {
                (Some(t), None) => b::SlotRead::Learned(std::sync::Arc::new(
                    t.clone().resolve().map_err(PyValueError::new_err)?,
                )),
                (None, Some(gamma)) => b::SlotRead::Boost { gamma },
                _ => {
                    return Err(PyValueError::new_err(
                        "slots: either tables (the learned read) or slots_gamma (the boost)",
                    ))
                }
            };
            Some(b::SlotSection {
                config: s.config.clone(),
                end: s.end,
                read,
            })
        }
    };
    let spell = match (spell, spell_text.clone()) {
        (None, None) => None,
        (None, Some(_)) if compose.is_some() => None,
        (Some(s), Some(text)) => Some(b::SpellSection {
            vocab: s.inner.vocab().clone(),
            ngram: std::sync::Arc::new(s.inner.ngram().clone()),
            params: s.inner.params(),
            text,
            max_words: spell_max_words,
        }),
        _ => return Err(PyValueError::new_err("spell and spell_text come together")),
    };
    let read_policy = read_policy.map(self::read_policy).transpose()?;
    let read_templates = read_templates.map(self::read_templates).transpose()?;
    let mut s = match compose {
        Some(c) => {
            let separate = exact.is_some()
                || !exact_prefix.is_empty()
                || mixture.is_some()
                || slots.is_some()
                || spell.is_some()
                || !composition.is_empty();
            if separate {
                return Err(PyValueError::new_err(
                    "compose persists the whole composition: no separate composition sections",
                ));
            }
            let text = spell_text.unwrap_or_else(|| "sentences/1".into());
            let mut s = c.inner.to_sections(&vocab, &text).map_err(err)?;
            s.model = model;
            s.read_policy = read_policy;
            s.read_templates = read_templates;
            s
        }
        None => b::Sections {
            occurrences: None,
            clauses: None,
            selected: None,
            exact: exact.map(|e| std::sync::Arc::clone(&e.inner)),
            mixture: mixture.map(self::mixture).transpose()?,
            slots,
            spell,
            numeric: None,
            read_policy,
            read_templates,
            capabilities: None,
            execution_contracts: None,
            capability_address: None,
            composition: composition
                .iter()
                .map(|x| stage(x))
                .collect::<PyResult<_>>()?,
            exact_prefix,
            slot_rules: None,
            steps: Vec::new(),
            model,
        },
    };
    if let Some(d) = steps {
        s.steps = self::steps(d)?;
    }
    if let Some(l) = capabilities {
        let records = l.provenance_records().clone();
        let l = match s.capabilities.take() {
            Some(had) if had.library() != l.library() => {
                return Err(PyValueError::new_err(
                    "capabilities: the composition has another library",
                ))
            }
            Some(had) => had,
            None => b::ModelLibrary::new(l.library().clone()).map_err(PyValueError::new_err)?,
        };
        let mut all = l.provenances().clone();
        all.extend(records);
        s.capabilities = Some(l.with_provenance(all).map_err(PyValueError::new_err)?);
    }
    s.capability_address = capability_address.map(|a| a.inner.clone());
    if (numeric_read.is_some() || numeric_address.is_some() || replace || label.is_some())
        && matches!(target, Target::Native(_))
    {
        return Err(PyValueError::new_err(
            "native: a new checkpoint has no parent (no replace, label, numeric_read or numeric_address)",
        ));
    }
    if let Some(read) = numeric_read {
        let ck = target.base()?;
        if !replace || s.numeric.is_some() || numeric_address.is_some() {
            return Err(PyValueError::new_err(
                "numeric_read requires replace=True without compose or numeric_address",
            ));
        }
        let parent = b::Sections::from_checkpoint(ck).map_err(err)?;
        let mut section = parent
            .numeric
            .ok_or_else(|| PyValueError::new_err("parent has no numeric read"))?;
        let library = s.capabilities.as_ref().or(parent.capabilities.as_ref());
        let config = crate::from_py_json(py, read)?;
        section.config =
            b::compose::NumericReadConfig::from_json_with(&config, library).map_err(err)?;
        s.numeric = Some(section);
    }
    // native E3: the parent's numeric read with this address table (only that section is replaced)
    if let Some(t) = numeric_address {
        let ck = target.base()?;
        if !replace || s.numeric.is_some() {
            return Err(PyValueError::new_err(
                "numeric_address replaces the parent's numeric read: with replace=True and no other numeric read",
            ));
        }
        // the class table covers the parent's whole id space (V1 = vocabulary + END), as the loader requires
        let v1 = ck.vocab.len() + 1;
        if t.inner.classes.len() != v1 {
            return Err(PyValueError::new_err(format!(
                "numeric_address: the class table has {} entries, the parent's id space {v1}",
                t.inner.classes.len()
            )));
        }
        let parent = b::Sections::from_checkpoint(ck).map_err(err)?;
        let mut n = (parent.numeric).ok_or_else(|| {
            PyValueError::new_err("numeric_address: the parent has no numeric read")
        })?;
        n.data.address = Some(t.inner.clone());
        s.numeric = Some(n);
    }
    let mut prov = BTreeMap::new();
    for (k, v) in provenance.iter() {
        prov.insert(k.extract::<String>()?, crate::from_py_json(py, &v)?);
    }
    if replace && !deps.is_empty() {
        return Err(PyValueError::new_err(
            "replace keeps the parent's dependencies: give the new files as the sections' sources",
        ));
    }
    if !replace && label.is_some() {
        return Err(PyValueError::new_err("label goes with replace"));
    }
    let by = sections::EntryPoint::PythonBinding;
    py.detach(|| match (&target, replace) {
        (Target::Base(ck), true) => sections::replace(ck, out, &s, &prov, label, by, created),
        (Target::Base(ck), false) => sections::write(ck, out, &s, &prov, &deps, by, created),
        (Target::Native(n), _) => sections::write_native(
            &n.model,
            &s,
            n.policies.clone(),
            &prov,
            &deps,
            &n.hashes,
            by,
            out,
            created,
        ),
    })
    .map_err(err)
}

/// Where `write_sections` writes.
enum Target {
    /// Sections added to this checkpoint (format 1 or 2).
    Base(qlm_format::Checkpoint),
    /// A format-3 checkpoint from these parts, with no base.
    Native(Box<crate::sections_native::NativeArgs>),
}

impl Target {
    fn vocab(&self) -> &[String] {
        match self {
            Target::Base(ck) => &ck.vocab,
            Target::Native(n) => &n.model.vocab,
        }
    }

    /// The base checkpoint, for the arguments that edit one.
    fn base(&self) -> PyResult<&qlm_format::Checkpoint> {
        match self {
            Target::Base(ck) => Ok(ck),
            Target::Native(_) => Err(PyValueError::new_err("native: no parent checkpoint")),
        }
    }
}
