//! Bindings for the native composition (qlm_block::compose): `Composition` (configuration and
//! data, shared by its sessions) and `ComposedSession` (one document over a `BlockModel`'s story
//! session, the stages and the open vocabulary).
//!
//! Python supplies data (tables, masks, coefficients) and the configuration; every prediction
//! is computed by the engine.

use crate::args::{err, parse_policy};
use crate::block::PyBlockModel;
use crate::exact::PyExactMemory;
use crate::slots::PySlotTables;
use crate::spell::PyCharNgram;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_block as b;
use qlm_block::compose::{ComposeConfig, ComposeData, Composition, SlotData};
use std::sync::Arc;

fn ids(v: &[i64], what: &str) -> PyResult<Vec<u32>> {
    v.iter()
        .map(|&t| {
            u32::try_from(t)
                .map_err(|_| PyValueError::new_err(format!("{what}: id {t} out of range")))
        })
        .collect()
}

/// A composition: its configuration (a dict, the JSON form of
/// `qlm_block::compose::ComposeConfig`) and the data of each configured stage:
/// - `exact`: an `ExactMemory` (stage `exact_log_linear`);
/// - `evidence_mask`: a bool array over the base vocabulary (stage `mask_evidence`);
/// - `slot_of`, `slot_value`, `slot_addressable`, `slot_tables`: the slot classes, the content
///   (value) and entity (addressable) masks and the learned read's `SlotTables` (stage `slots`);
/// - `char_ngram`: a `CharNgram` over the configured alphabet (the open vocabulary).
#[pyclass(name = "Composition", module = "qlm", frozen)]
pub struct PyComposition {
    inner: Arc<Composition>,
}

#[pymethods]
impl PyComposition {
    #[new]
    #[pyo3(signature = (config, v1, *, exact=None, evidence_mask=None, slot_of=None,
        slot_value=None, slot_addressable=None, slot_tables=None, char_ngram=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        config: &Bound<'_, PyAny>,
        v1: usize,
        exact: Option<PyRef<'_, PyExactMemory>>,
        evidence_mask: Option<PyReadonlyArray1<'_, bool>>,
        slot_of: Option<PyReadonlyArray1<'_, i64>>,
        slot_value: Option<PyReadonlyArray1<'_, bool>>,
        slot_addressable: Option<PyReadonlyArray1<'_, bool>>,
        slot_tables: Option<PyRef<'_, PySlotTables>>,
        char_ngram: Option<PyRef<'_, PyCharNgram>>,
    ) -> PyResult<Self> {
        let cfg = ComposeConfig::from_json(&crate::from_py_json(py, config)?).map_err(err)?;
        let slots =
            match (slot_of, slot_value, slot_addressable, slot_tables) {
                (None, None, None, None) => None,
                (Some(c), Some(v), Some(a), Some(t)) => Some(SlotData {
                    slots: b::SlotConfig {
                        slot_of: ids(c.as_slice().map_err(err)?, "slot_of")?,
                        value: v.as_slice().map_err(err)?.to_vec(),
                        addressable: a.as_slice().map_err(err)?.to_vec(),
                        // the read parameters come from the stage's configuration
                        recency: 0.0,
                        rho: 0.0,
                        carry: false,
                        consume: false,
                    },
                    tables: Arc::new(t.inner.clone()),
                }),
                _ => return Err(PyValueError::new_err(
                    "the slot stage needs slot_of, slot_value, slot_addressable and slot_tables",
                )),
            };
        let data = ComposeData {
            exact: exact.map(|e| e.inner.clone()),
            evidence_mask: evidence_mask
                .map(|m| m.as_slice().map(|s| Arc::new(s.to_vec())))
                .transpose()
                .map_err(err)?,
            slots,
            char_ngram: char_ngram.map(|n| Arc::new(n.inner.clone())),
        };
        Ok(PyComposition {
            inner: Arc::new(Composition::new(cfg, data, v1).map_err(err)?),
        })
    }

    /// The configuration (its JSON form).
    #[getter]
    fn config(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::to_py_json(py, &self.inner.config().to_json())
    }

    /// Size of the base vocabulary.
    #[getter]
    fn v1(&self) -> usize {
        self.inner.v1()
    }

    /// Size of the vocabulary the sessions predict (extended with the open vocabulary).
    #[getter]
    fn n_vocab(&self) -> usize {
        self.inner.vocab().map_or(self.inner.v1(), |v| v.len())
    }

    /// A document over `model`'s story session (policy as `BlockModel.story_session`), at most
    /// `max_tokens` ids.
    #[pyo3(signature = (model, max_tokens, policy=None))]
    fn session(
        &self,
        model: &PyBlockModel,
        max_tokens: usize,
        policy: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyComposedSession> {
        let pol = parse_policy(policy, model.inner.address.q1)?;
        Ok(PyComposedSession {
            inner: self
                .inner
                .session(model.inner.clone(), pol, max_tokens)
                .map_err(err)?,
        })
    }
}

/// One document through a composition: `next_log_probs` over the session's vocabulary,
/// `push` (scored) and `push_unscored` (a prompt) of ids of that vocabulary.
#[pyclass(name = "ComposedSession", module = "qlm", unsendable)]
pub struct PyComposedSession {
    inner: b::ComposedSession<Arc<b::Model>>,
}

#[pymethods]
impl PyComposedSession {
    fn next_log_probs<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self.inner.next_log_probs().map_err(err)?.into_pyarray(py))
    }

    /// The stack's distribution over the base vocabulary at the current position (before the
    /// open vocabulary).
    fn base_log_probs<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self.inner.base_log_probs().map_err(err)?.into_pyarray(py))
    }

    /// Push an id; returns its log-probability (nats).
    fn push(&mut self, tok: i64) -> PyResult<f64> {
        let t = ids(&[tok], "token")?[0];
        self.inner.push(t).map_err(err)
    }

    fn push_unscored(&mut self, tok: i64) -> PyResult<()> {
        let t = ids(&[tok], "token")?[0];
        self.inner.push_unscored(t).map_err(err)
    }

    /// Greedy continuation: up to `n` ids, each the most probable (lowest id on ties), pushed.
    fn greedy(&mut self, n: usize) -> PyResult<Vec<u32>> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let lp = self.inner.next_log_probs().map_err(err)?;
            let mut best = 0;
            for (i, &x) in lp.iter().enumerate() {
                if x > lp[best] {
                    best = i;
                }
            }
            self.inner.push_unscored(best as u32).map_err(err)?;
            out.push(best as u32);
        }
        Ok(out)
    }

    /// True inside a spelled word.
    #[getter]
    fn spelling(&self) -> bool {
        self.inner.spelling()
    }
    #[getter]
    fn n_vocab(&self) -> usize {
        self.inner.n_vocab()
    }
    /// Ids pushed so far.
    #[getter]
    fn pushed(&self) -> usize {
        self.inner.pushed()
    }
    /// The stages' kinds in stack order ("spell" last when the open vocabulary is on).
    #[getter]
    fn stages(&self) -> Vec<&'static str> {
        self.inner.stage_kinds()
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyComposition>()?;
    m.add_class::<PyComposedSession>()?;
    Ok(())
}
