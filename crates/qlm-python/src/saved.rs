//! `SavedModel`: one revision of a saved model, opened and verified once: its base model, its parts, its text layer and
//! where it comes from. Python opens models. The Rust fits make them.

use crate::args::err;
use crate::block::PyBlockModel;
use crate::call::PyLibrary;
use crate::capability_address::PyCapabilityAddress;
use crate::compose::PyComposition;
use crate::text::PyTextLayer;
use pyo3::prelude::*;
use qlm_block as b;
use qlm_block::saved::{self, Provenance};
use std::sync::Arc;

#[pyclass(name = "SavedModel", module = "qlm", frozen)]
pub struct PySavedModel {
    model: Arc<b::Model>,
    sections: b::Sections,
    text: b::TextLayer,
    provenance: Provenance,
}

#[pymethods]
impl PySavedModel {
    /// Opens `PATH` at its newest revision, or `PATH@REVISION`. Every byte is verified, and nothing is written.
    #[new]
    fn new(py: Python<'_>, place: &str) -> PyResult<Self> {
        py.detach(|| -> saved::Result<_> {
            let whole = saved::find(place)?;
            Ok(PySavedModel {
                text: b::TextLayer::for_sections(whole.words, &whole.sections)?,
                model: Arc::new(whole.model),
                sections: whole.sections,
                provenance: whole.provenance,
            })
        })
        .map_err(err)
    }

    /// The revision's name, which covers everything in it.
    #[getter]
    fn id(&self) -> String {
        self.model.id.clone()
    }
    /// The parts above the base model.
    #[getter]
    fn parts(&self) -> Vec<&'static str> {
        saved::parts(&self.sections).into_iter().collect()
    }
    /// The stages of the composition, innermost first.
    #[getter]
    fn stages(&self) -> Vec<&'static str> {
        self.sections.composition.iter().map(|s| s.name()).collect()
    }
    /// Where the model comes from: what made it, what each part learned from and measured, and the models before it.
    #[getter]
    fn provenance(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::to_py_json(py, &self.provenance.to_json())
    }

    /// The base model alone (a `qlm.block.BlockModel`): the parts above it do not run.
    #[getter]
    fn base(&self) -> PyBlockModel {
        PyBlockModel {
            inner: self.model.clone(),
        }
    }
    /// Text to ids and back over the model's words.
    #[getter]
    fn text(&self) -> PyTextLayer {
        PyTextLayer {
            inner: self.text.clone(),
        }
    }
    /// The library of acquired programs (a `qlm.capabilities.Library`), or None.
    #[getter]
    fn capabilities(&self) -> Option<PyLibrary> {
        (self.sections.capabilities.as_ref()).map(PyLibrary::from_model_library)
    }
    /// The fitted address of the programs (a `qlm.capabilities.CapabilityAddress`), or None.
    #[getter]
    fn capability_address(&self) -> Option<PyCapabilityAddress> {
        (self.sections.capability_address.clone()).map(|inner| PyCapabilityAddress { inner })
    }

    /// The model's whole composition (a `qlm.block.Composition`), whose sessions run every part.
    fn composition(&self, py: Python<'_>) -> PyResult<PyComposition> {
        let sections = self.sections.clone();
        let whole = py
            .detach(|| b::Composition::from_sections(sections, self.text.vocab()))
            .map_err(err)?;
        Ok(PyComposition {
            inner: Arc::new(whole.of_checkpoint(&self.model.id)),
        })
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySavedModel>()
}
