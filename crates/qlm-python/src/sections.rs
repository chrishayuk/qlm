//! Bindings for checkpoint sections (qlm_block::sections): `write_sections` (a native
//! checkpoint from its parts; in `sections_write`), `CheckpointSections` (the sections of a checkpoint,
//! and sessions built from them) and `open_checkpoint` (the model and its sections from one
//! verified open; `open_model`, the same with the checkpoint's text layer).

use crate::args::err;
use crate::block::PyBlockModel;
use crate::call::PyLibrary;
use crate::capability_address::PyCapabilityAddress;
use crate::compose::PyComposition;
use crate::spell::PySpellVocab;
use crate::text::PyTextLayer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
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

    /// The frozen dependency manifest (`provenance.dependencies`: [{"path", "sha256"}]), or None.
    #[getter]
    fn dependencies(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.provenance
            .get("dependencies")
            .map(|v| crate::to_py_json(py, v))
            .transpose()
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
    /// Stage names, innermost first.
    #[getter]
    fn composition(&self) -> Vec<&'static str> {
        self.s.composition.iter().map(|x| x.name()).collect()
    }
    /// A section's config object, or None.
    fn config(&self, py: Python<'_>, name: &str) -> PyResult<Option<Py<PyAny>>> {
        match self.config.get(name) {
            Some(v) if sections::FEATURES.iter().any(|(n, _)| *n == name) => {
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

    /// The open vocabulary's token extension.
    fn spell_vocab(&self) -> PyResult<PySpellVocab> {
        let s = self.s.spell.as_ref().ok_or_else(|| absent("spell"))?;
        Ok(PySpellVocab {
            inner: s.vocab.clone(),
        })
    }

    /// The composition the sections describe (`qlm.transitional.Composition`; its sessions run over the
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

/// A checkpoint opened and verified once: (its model, a qlm.block.BlockModel with its model sections
/// applied; its sections, a qlm.block.CheckpointSections, or None without any). The sections are read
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
/// qlm.block.TextLayer over the verified vocabulary, open when the checkpoint has a spell section).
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
            let secs = PyCheckpointSections::of(&ck)?;
            let text = with_text
                .then(|| b::TextLayer::for_sections(ck.vocab.clone(), &secs.s))
                .transpose()
                .map_err(qlm_format::Error::Format)?;
            ck.ints.clear();
            let empty = secs.s.is_empty();
            // the composition sections are returned beside the model (`secs`), for the composed
            // session to run; the base model alone does not read them
            let mut m = b::Model::from_checkpoint_base_only(&ck)?;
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
