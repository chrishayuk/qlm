//! Bindings for checkpoint sections (qlm_block::sections): `write_sections` (a base checkpoint
//! plus sections, as a new checkpoint) and `CheckpointSections` (the sections of a checkpoint,
//! and sessions built from them).

use crate::args::err;
use crate::exact::PyExactMemory;
use crate::slots::{PySlotSession, PySlotTables};
use crate::span_copy::PySpanCopySession;
use crate::spell::{PyCharNgram, PySpellSession, PySpellVocab};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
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
#[pyfunction]
#[pyo3(signature = (base, out, created, *, provenance, composition, exact=None, mixture=None, slots=None, slots_gamma=None, span_copy=None, spell=None, spell_text=None))]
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
) -> PyResult<String> {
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
    };
    let mut prov = BTreeMap::new();
    for (k, v) in provenance.iter() {
        prov.insert(k.extract::<String>()?, crate::from_py_json(py, &v)?);
    }
    let ck = qlm_format::Checkpoint::open(base).map_err(err)?;
    py.detach(|| sections::write(&ck, out, &s, &prov, created))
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
        let (s, id, config, provenance) = py
            .detach(|| -> qlm_format::Result<_> {
                let ck = qlm_format::Checkpoint::open(path)?;
                let s = b::Sections::from_checkpoint(&ck)?;
                let config = ck.manifest.get("config").cloned().unwrap_or_default();
                let prov = ck.provenance().clone();
                Ok((s, ck.id, config, prov))
            })
            .map_err(err)?;
        Ok(PyCheckpointSections {
            s,
            id,
            config,
            provenance,
        })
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

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCheckpointSections>()?;
    m.add_function(wrap_pyfunction!(write_sections, m)?)?;
    Ok(())
}
