//! Bindings for checkpoint sections (qlm_block::sections): `write_sections` (a base checkpoint
//! plus sections, as a new checkpoint), `CheckpointSections` (the sections of a checkpoint,
//! and sessions built from them) and `open_checkpoint` (the model and its sections from one
//! verified open).

use crate::args::err;
use crate::block::PyBlockModel;
use crate::exact::PyExactMemory;
use crate::interact::PyInteraction;
use crate::slots::{PySlotSession, PySlotTables};
use crate::span_copy::PySpanCopySession;
use crate::spell::{PyCharNgram, PySpellSession, PySpellVocab};
use crate::story_read::PyStoryRead;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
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
        CompositionStage::SpanCopy,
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

/// Write a new checkpoint at `out`: the checkpoint at `base` with sections added. `exact` is a
/// qlm.ExactMemory; `mixture` a dict (see the module); `slots` a qlm.SlotSession (its data,
/// parameters and tables; without tables, `slots_gamma` is the boost's strength); `span_copy`
/// a qlm.SpanCopySession; `spell` a qlm.SpellSession with `spell_text` the text layer's name.
/// `composition` lists the stages innermost first; `provenance` maps each section written to
/// {"writer": str, "sources": [{"path", "sha256"}], ...}. Returns the new checkpoint id.
/// The model sections: `readout_refit` a refitted readout ((D + 1) x V1, replacing the base's),
/// `story_read` a qlm.StoryRead, `interaction` a qlm.Interaction, `story_params` a dict of the
/// five story coefficients (replacing the base's). `dependencies` ([{"path", "sha256"}]) is
/// recorded as provenance.dependencies, the frozen manifest of the files the checkpoint was
/// made from (part of its id).
#[pyfunction]
#[pyo3(signature = (base, out, created, *, provenance, composition=Vec::new(), exact=None, mixture=None, slots=None, slots_gamma=None, span_copy=None, spell=None, spell_text=None, readout_refit=None, story_read=None, interaction=None, story_params=None, dependencies=None))]
#[allow(clippy::too_many_arguments)]
fn write_sections(
    py: Python<'_>,
    base: &str,
    out: &str,
    created: &str,
    provenance: &Bound<'_, PyDict>,
    composition: Vec<String>,
    exact: Option<PyRef<'_, PyExactMemory>>,
    mixture: Option<&Bound<'_, PyDict>>,
    slots: Option<PyRef<'_, PySlotSession>>,
    slots_gamma: Option<f64>,
    span_copy: Option<PyRef<'_, PySpanCopySession>>,
    spell: Option<PyRef<'_, PySpellSession>>,
    spell_text: Option<String>,
    readout_refit: Option<PyReadonlyArray2<'_, f64>>,
    story_read: Option<PyRef<'_, PyStoryRead>>,
    interaction: Option<PyRef<'_, PyInteraction>>,
    story_params: Option<&Bound<'_, PyDict>>,
    dependencies: Option<Vec<Bound<'_, PyDict>>>,
) -> PyResult<String> {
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
            let s = &s.inner;
            let read = match (s.tables(), g) {
                (Some(t), None) => b::SlotRead::Learned(Box::new(t.clone())),
                (None, Some(gamma)) => b::SlotRead::Boost { gamma },
                _ => {
                    return Err(PyValueError::new_err(
                        "slots: either tables (the learned read) or slots_gamma (the boost)",
                    ))
                }
            };
            Some(b::SlotSection {
                config: s.config().clone(),
                end: s.end(),
                read,
            })
        }
    };
    let spell = match (spell, spell_text) {
        (None, None) => None,
        (Some(s), Some(text)) => Some(b::SpellSection {
            vocab: s.inner.vocab().clone(),
            ngram: s.inner.ngram().clone(),
            params: s.inner.params(),
            text,
        }),
        _ => return Err(PyValueError::new_err("spell and spell_text come together")),
    };
    let s = b::Sections {
        exact: exact.map(|e| (*e.inner).clone()),
        mixture: mixture.map(self::mixture).transpose()?,
        slots,
        span_copy: span_copy.map(|c| c.inner.config().clone()),
        spell,
        composition: composition
            .iter()
            .map(|x| stage(x))
            .collect::<PyResult<_>>()?,
        model,
    };
    let mut prov = BTreeMap::new();
    for (k, v) in provenance.iter() {
        prov.insert(k.extract::<String>()?, crate::from_py_json(py, &v)?);
    }
    let ck = qlm_format::Checkpoint::open(base).map_err(err)?;
    py.detach(|| sections::write(&ck, out, &s, &prov, &deps, created))
        .map_err(err)
}

/// The sections of a checkpoint (opened and verified): `composition` (stage names, innermost
/// first; empty without sections), the sections' config objects (`config(name)`), their
/// provenance, and the mechanisms built from them.
#[pyclass(name = "CheckpointSections", module = "qlm", frozen)]
pub struct PyCheckpointSections {
    s: b::Sections,
    id: String,
    config: serde_json::Value,
    provenance: serde_json::Value,
}

fn absent(name: &str) -> PyErr {
    PyValueError::new_err(format!("the checkpoint has no {name} section"))
}

#[pymethods]
impl PyCheckpointSections {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        py.detach(|| -> qlm_format::Result<_> {
            let ck = qlm_format::Checkpoint::open(path)?;
            Self::of(&ck)
        })
        .map_err(err)
    }

    /// Names of the model sections present (parts of the base model: readout_refit,
    /// story_read, interaction, story_params), which `qlm.load`'s engine model already applies.
    #[getter]
    fn model_sections(&self) -> Vec<&'static str> {
        let m = &self.s.model;
        sections::MODEL_FEATURES
            .iter()
            .map(|(n, _)| *n)
            .filter(|n| match *n {
                "readout_refit" => m.readout.is_some(),
                "story_read" => m.story_read.is_some(),
                "interaction" => m.interaction.is_some(),
                _ => m.story_params.is_some(),
            })
            .collect()
    }

    /// The frozen dependency manifest (`provenance.dependencies`: [{"path", "sha256"}]), or None.
    #[getter]
    fn dependencies(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.provenance
            .get("dependencies")
            .map(|v| crate::to_py_json(py, v))
            .transpose()
    }

    /// The refitted readout ((D + 1) x V1).
    fn readout_refit<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let r = self
            .s
            .model
            .readout
            .as_ref()
            .ok_or_else(|| absent("readout_refit"))?;
        crate::heads::arr(py, r.w.clone(), r.din + 1, r.v1)
    }

    /// The story read (a qlm.StoryRead).
    fn story_read(&self) -> PyResult<PyStoryRead> {
        let r = self.s.model.story_read.clone();
        Ok(PyStoryRead {
            inner: r.ok_or_else(|| absent("story_read"))?,
        })
    }

    /// The interaction block (a qlm.Interaction).
    fn interaction(&self) -> PyResult<PyInteraction> {
        let x = self.s.model.interaction.clone();
        Ok(PyInteraction {
            inner: x.ok_or_else(|| absent("interaction"))?,
        })
    }

    /// The replacing story coefficients (a dict), or None.
    #[getter]
    fn story_params<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(p) = self.s.model.story_params else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("cache_content", p.cache_content)?;
        d.set_item("cache_stop", p.cache_stop)?;
        d.set_item("trigger", p.trigger)?;
        d.set_item("signed", p.signed)?;
        d.set_item("in_sentence", p.in_sentence)?;
        Ok(Some(d))
    }

    #[getter]
    fn id(&self) -> String {
        self.id.clone()
    }
    #[getter]
    fn is_empty(&self) -> bool {
        self.s.is_empty()
    }
    /// Stage names, innermost first.
    #[getter]
    fn composition(&self) -> Vec<&'static str> {
        self.s.composition.iter().map(|x| x.name()).collect()
    }
    /// A section's config object, or None.
    fn config(&self, py: Python<'_>, name: &str) -> PyResult<Option<Py<PyAny>>> {
        match self.config.get(name) {
            Some(v)
                if sections::FEATURES
                    .iter()
                    .chain(sections::MODEL_FEATURES)
                    .any(|(n, _)| *n == name) =>
            {
                Ok(Some(crate::to_py_json(py, v)?))
            }
            _ => Ok(None),
        }
    }
    /// A section's provenance (`provenance.sections.<name>`), or None.
    fn provenance(&self, py: Python<'_>, name: &str) -> PyResult<Option<Py<PyAny>>> {
        self.provenance
            .get("sections")
            .and_then(|s| s.get(name))
            .map(|v| crate::to_py_json(py, v))
            .transpose()
    }

    /// The exact memory (a copy of its tables).
    fn exact_memory(&self) -> PyResult<PyExactMemory> {
        let m = self.s.exact.clone().ok_or_else(|| absent("exact_memory"))?;
        Ok(PyExactMemory {
            inner: std::sync::Arc::new(m),
        })
    }

    /// The exact memory's composition with base log-probabilities after `history`.
    fn exact_compose<'py>(
        &self,
        py: Python<'py>,
        base_lp: PyReadonlyArray1<'_, f64>,
        history: Vec<u32>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let m = self
            .s
            .exact
            .as_ref()
            .ok_or_else(|| absent("exact_memory"))?;
        let mix = self
            .s
            .mixture
            .as_ref()
            .and_then(|x| x.exact.as_ref())
            .ok_or_else(|| absent("mixture.exact"))?;
        let p = m.dist(&history).map_err(err)?;
        let lp = base_lp.as_slice().map_err(err)?;
        Ok(mix
            .apply(lp, &p, m, &history)
            .map_err(err)?
            .into_pyarray(py))
    }

    /// The mask terms applied in order to lp, given the tokens seen (`seen[t]`).
    fn mask_terms<'py>(
        &self,
        py: Python<'py>,
        lp: PyReadonlyArray1<'_, f64>,
        seen: PyReadonlyArray1<'_, bool>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let m = self.s.mixture.as_ref().ok_or_else(|| absent("mixture"))?;
        let seen = seen.as_slice().map_err(err)?;
        let mut out = lp.as_slice().map_err(err)?.to_vec();
        for t in &m.mask_terms {
            out = t.apply(&out, seen).map_err(err)?;
        }
        Ok(out.into_pyarray(py))
    }

    /// The mask terms' data: [(mask, g_unseen, g_seen, after_end)].
    #[allow(clippy::type_complexity)]
    fn mask_term_data<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Vec<(Bound<'py, PyArray1<bool>>, f64, f64, Option<u32>)>> {
        let m = self.s.mixture.as_ref().ok_or_else(|| absent("mixture"))?;
        Ok(m.mask_terms
            .iter()
            .map(|t| {
                (
                    t.mask.clone().into_pyarray(py),
                    t.g_unseen,
                    t.g_seen,
                    t.after_end,
                )
            })
            .collect())
    }

    /// The slot memory's data: (slot_of, value, addressable, end).
    #[allow(clippy::type_complexity)]
    fn slot_data<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        Bound<'py, PyArray1<u32>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<bool>>,
        u32,
    )> {
        let s = self.s.slots.as_ref().ok_or_else(|| absent("slots"))?;
        let c = &s.config;
        Ok((
            c.slot_of.clone().into_pyarray(py),
            c.value.clone().into_pyarray(py),
            c.addressable.clone().into_pyarray(py),
            s.end,
        ))
    }

    /// The slot memory's learned read tables (None for the boost read).
    fn slot_tables(&self) -> PyResult<Option<PySlotTables>> {
        let s = self.s.slots.as_ref().ok_or_else(|| absent("slots"))?;
        Ok(match &s.read {
            b::SlotRead::Learned(t) => Some(PySlotTables {
                inner: (**t).clone(),
            }),
            b::SlotRead::Boost { .. } => None,
        })
    }

    /// A slot session over at most `max_tokens` tokens.
    fn slot_session(&self, max_tokens: usize) -> PyResult<PySlotSession> {
        let s = self.s.slots.as_ref().ok_or_else(|| absent("slots"))?;
        let t = match &s.read {
            b::SlotRead::Learned(t) => Some((**t).clone()),
            b::SlotRead::Boost { .. } => None,
        };
        Ok(PySlotSession {
            inner: b::SlotSession::new(s.config.clone(), t, s.end, max_tokens).map_err(err)?,
        })
    }

    /// The span copy channel's data: (salience, query, skip).
    #[allow(clippy::type_complexity)]
    fn span_copy_data<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<bool>>,
    )> {
        let c = self
            .s
            .span_copy
            .as_ref()
            .ok_or_else(|| absent("span_copy"))?;
        Ok((
            c.salience.clone().into_pyarray(py),
            c.query.clone().into_pyarray(py),
            c.skip.clone().into_pyarray(py),
        ))
    }

    /// A span copy session over at most `max_tokens` tokens.
    fn span_copy_session(&self, max_tokens: usize) -> PyResult<PySpanCopySession> {
        let c = self
            .s
            .span_copy
            .clone()
            .ok_or_else(|| absent("span_copy"))?;
        Ok(PySpanCopySession {
            inner: b::SpanCopySession::new(c, max_tokens).map_err(err)?,
        })
    }

    /// The open vocabulary's token extension.
    fn spell_vocab(&self) -> PyResult<PySpellVocab> {
        let s = self.s.spell.as_ref().ok_or_else(|| absent("spell"))?;
        Ok(PySpellVocab {
            inner: s.vocab.clone(),
        })
    }

    /// The character n-gram.
    fn char_ngram(&self) -> PyResult<PyCharNgram> {
        let s = self.s.spell.as_ref().ok_or_else(|| absent("spell"))?;
        Ok(PyCharNgram {
            inner: s.ngram.clone(),
            vocab: s.vocab.clone(),
        })
    }

    /// A spelling session (one document).
    fn spell_session(&self) -> PyResult<PySpellSession> {
        let s = self.s.spell.as_ref().ok_or_else(|| absent("spell"))?;
        Ok(PySpellSession {
            inner: b::SpellSession::new(s.vocab.clone(), s.ngram.clone(), s.params).map_err(err)?,
        })
    }
}

impl PyCheckpointSections {
    fn of(ck: &qlm_format::Checkpoint) -> qlm_format::Result<Self> {
        Ok(PyCheckpointSections {
            s: b::Sections::from_checkpoint(ck)?,
            id: ck.id.clone(),
            config: ck.manifest.get("config").cloned().unwrap_or_default(),
            provenance: ck.provenance().clone(),
        })
    }
}

/// A checkpoint opened and verified once: (its model, a qlm.BlockModel with its model sections
/// applied; its sections, a qlm.CheckpointSections, or None without any). The sections are read
/// first and the checkpoint's integer tables (used by sections only) are released before the
/// model is built.
#[pyfunction]
#[pyo3(signature = (path, sparse=false))]
fn open_checkpoint(
    py: Python<'_>,
    path: &str,
    sparse: bool,
) -> PyResult<(PyBlockModel, Option<PyCheckpointSections>)> {
    let (model, manifest, secs) = py
        .detach(|| -> qlm_format::Result<_> {
            let mut ck = qlm_format::Checkpoint::open(path)?;
            let secs = PyCheckpointSections::of(&ck)?;
            ck.ints.clear();
            let mut m = b::Model::from_checkpoint(&ck)?;
            if sparse {
                m = m.with_sparse_embeddings();
            }
            Ok((m, std::mem::take(&mut ck.manifest), secs))
        })
        .map_err(err)?;
    let secs = (!secs.s.is_empty()).then_some(secs);
    Ok((PyBlockModel::of(model, manifest), secs))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCheckpointSections>()?;
    m.add_function(wrap_pyfunction!(open_checkpoint, m)?)?;
    m.add_function(wrap_pyfunction!(write_sections, m)?)?;
    Ok(())
}
