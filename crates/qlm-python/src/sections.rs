//! Bindings for checkpoint sections (qlm_block::sections): `write_sections` (a base checkpoint
//! plus sections, as a new checkpoint; in `sections_write`), `CheckpointSections` (the sections of a checkpoint,
//! and sessions built from them) and `open_checkpoint` (the model and its sections from one
//! verified open; `open_model`, the same with the checkpoint's text layer).

use crate::args::err;
use crate::block::PyBlockModel;
use crate::call::PyLibrary;
use crate::capability_address::PyCapabilityAddress;
use crate::compose::PyComposition;
use crate::exact::PyExactMemory;
use crate::interact::PyInteraction;
use crate::slots::{PySlotSession, PySlotTables};
use crate::spell::{PyCharNgram, PySpellSession, PySpellVocab};
use crate::story_read::PyStoryRead;
use crate::text::PyTextLayer;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use qlm_block as b;
use qlm_block::sections;

/// The sections of a checkpoint (opened and verified): `composition` (stage names, innermost
/// first; empty without sections), the sections' config objects (`config(name)`), their
/// provenance, and the mechanisms built from them.
#[pyclass(name = "CheckpointSections", module = "qlm", frozen)]
pub struct PyCheckpointSections {
    s: b::Sections,
    vocab: Vec<String>,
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

    /// The model's capability library (section `capabilities`; every content id verified on load), as a
    /// qlm.capabilities.Library, or None without the section.
    #[getter]
    fn capabilities(&self) -> Option<PyLibrary> {
        (self.s.capabilities.as_ref()).map(PyLibrary::from_model_library)
    }

    /// The checkpoint's fitted capability address (section `capability_address`; its content id verified on load),
    /// as a qlm.capabilities.CapabilityAddress, or None without the section.
    #[getter]
    fn capability_address(&self) -> Option<PyCapabilityAddress> {
        (self.s.capability_address.clone()).map(|inner| PyCapabilityAddress { inner })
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

    /// The exact memory (its tables shared with the sections, not copied).
    fn exact_memory(&self) -> PyResult<PyExactMemory> {
        let m = self.s.exact.clone().ok_or_else(|| absent("exact_memory"))?;
        Ok(PyExactMemory { inner: m })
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

    /// A slot session over at most `max_tokens` tokens, keeping the versions the checkpoint's slot rules declare
    /// (refused without them).
    fn slot_session(&self, max_tokens: usize) -> PyResult<PySlotSession> {
        let s = self.s.slots.as_ref().ok_or_else(|| absent("slots"))?;
        let t = match &s.read {
            b::SlotRead::Learned(t) => Some((**t).clone()),
            b::SlotRead::Boost { .. } => None,
        };
        let rules =
            (self.s.slot_rules.as_ref()).ok_or_else(|| err(b::compose::MISSING_MAX_VERSIONS))?;
        Ok(PySlotSession {
            inner: b::SlotSession::new(
                s.config.clone(),
                t,
                s.end,
                max_tokens,
                (rules.max_versions, rules.identity),
            )
            .map_err(err)?,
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
            inner: (*s.ngram).clone(),
            vocab: s.vocab.clone(),
        })
    }

    /// A spelling session (one document).
    /// The composition the sections describe (`qlm.Composition`; its sessions run over the
    /// checkpoint's model). Needs a complete composition section (stage order, exact prefix,
    /// slot rules). The data are copied from the sections.
    fn composed(&self, py: Python<'_>) -> PyResult<PyComposition> {
        let (s, v) = (self.s.clone(), &self.vocab);
        let c = py
            .detach(|| b::Composition::from_sections(s, v))
            .map_err(PyValueError::new_err)?
            .of_checkpoint(&self.id());
        Ok(PyComposition {
            inner: std::sync::Arc::new(c),
        })
    }

    /// Compare independently built open-vocabulary stages in the checkpoint vocabulary.
    /// Composition::to_sections excludes the model and policy sections. The
    /// caller must check those separately. No session or parameter export.
    fn _same_stages(&self, py: Python<'_>, other: &PyComposition) -> PyResult<bool> {
        let loaded = self.composed(py)?;
        let text = &self.s.spell.as_ref().ok_or_else(|| absent("spell"))?.text;
        let stages = |c: &PyComposition| c.inner.to_sections(&self.vocab, text).map_err(err);
        Ok(stages(&loaded)? == stages(other)?)
    }

    /// The read policy section: {"name", "description", "params": {name: array}}, or None.
    fn read_policy<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(p) = &self.s.read_policy else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("name", &p.name)?;
        d.set_item("description", crate::to_py_json(py, &p.description)?)?;
        let ps = PyDict::new(py);
        for (n, a) in &p.params {
            let x = numpy::ndarray::ArrayD::from_shape_vec(a.shape.clone(), a.data.clone())
                .map_err(err)?;
            ps.set_item(n, x.into_pyarray(py))?;
        }
        d.set_item("params", ps)?;
        Ok(Some(d))
    }

    /// The read templates section's JSON (the engine then runs the read policy itself), or None.
    fn read_templates(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        (self.s.read_templates.as_ref())
            .map(|t| crate::to_py_json(py, &t.to_json().map_err(err)?))
            .transpose()
    }

    fn spell_session(&self, max_tokens: usize) -> PyResult<PySpellSession> {
        let s = self.s.spell.as_ref().ok_or_else(|| absent("spell"))?;
        Ok(PySpellSession {
            inner: b::SpellSession::shared(
                s.vocab.clone(),
                std::sync::Arc::clone(&s.ngram),
                s.params,
                max_tokens,
                s.max_words.map(usize::try_from).transpose().map_err(err)?,
            )
            .map_err(err)?,
        })
    }
}

impl PyCheckpointSections {
    fn of(ck: &qlm_format::Checkpoint) -> qlm_format::Result<Self> {
        Ok(PyCheckpointSections {
            s: b::Sections::from_checkpoint(ck)?,
            vocab: ck.vocab.clone(),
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
    // The text layer is not built here: a checkpoint opens whatever its spell section's text.
    let (model, secs, _) = open(py, path, sparse, false)?;
    Ok((model, secs))
}

/// `open_checkpoint` with the checkpoint's text layer: (model, sections or None, a
/// qlm.TextLayer over the verified vocabulary, open when the checkpoint has a spell section).
#[pyfunction]
#[pyo3(signature = (path, sparse=false))]
fn open_model(
    py: Python<'_>,
    path: &str,
    sparse: bool,
) -> PyResult<(PyBlockModel, Option<PyCheckpointSections>, PyTextLayer)> {
    let (model, secs, text) = open(py, path, sparse, true)?;
    let inner = text.expect("built when asked for");
    Ok((model, secs, PyTextLayer { inner }))
}

type Opened = (
    PyBlockModel,
    Option<PyCheckpointSections>,
    Option<b::TextLayer>,
);

fn open(py: Python<'_>, path: &str, sparse: bool, with_text: bool) -> PyResult<Opened> {
    let (model, manifest, secs, text) = py
        .detach(|| -> qlm_format::Result<_> {
            let mut ck = qlm_format::Checkpoint::open(path)?;
            let mut secs = PyCheckpointSections::of(&ck)?;
            let text = with_text
                .then(|| b::TextLayer::for_sections(ck.vocab.clone(), &secs.s))
                .transpose()
                .map_err(qlm_format::Error::Format)?;
            ck.ints.clear();
            let empty = secs.s.is_empty();
            // the model sections, read once with the others, build the model. The readout terms move into it: the
            // sections' accessors never read them (`model_sections` lists the other four), so they are not held
            // twice. The other model sections stay readable through the sections' accessors.
            let rows = secs.s.model.readout_rows.take();
            let ms = b::sections::ModelSections {
                readout_rows: rows,
                ..secs.s.model.clone()
            };
            // the composition sections are returned beside the model (`secs`), for the composed
            // session to run; the base model alone does not read them
            let mut m = b::Model::from_checkpoint_base_only_with(&ck, ms)?;
            if sparse {
                m = m.with_sparse_embeddings();
            }
            Ok((
                m,
                std::mem::take(&mut ck.manifest),
                (!empty).then_some(secs),
                text,
            ))
        })
        .map_err(err)?;
    Ok((PyBlockModel::of(model, manifest), secs, text))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCheckpointSections>()?;
    m.add_function(wrap_pyfunction!(open_checkpoint, m)?)?;
    m.add_function(wrap_pyfunction!(open_model, m)?)?;
    m.add_function(wrap_pyfunction!(crate::sections_write::write_sections, m)?)?;
    Ok(())
}
