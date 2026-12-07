//! Bindings for the span copy channel (qlm_block::span_copy): `SpanCopySession`.

use crate::args::err;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_block as b;

/// A copy channel over the document's earlier spans (sentences): the current span's tokens
/// (those of the `query` mask, weighted by `salience`) address the stored spans by overlap;
/// `hops` successive reads, read h weighted rho**h; `gate` (None, or the gate of a single
/// matched span) enables the sharpness gate on the first read, and then `later_reads` is
/// required: "renormalised" (the reference: each later read sums to 1 whatever the gate,
/// discontinuous at gate 0) or "scaled" (each later read sums to the first read's mass,
/// continuous); the scores re-weight `lp`
/// within the remembered tokens (apply="zerosum") or log-linearly (apply="loglinear") with
/// strength gamma (gamma + (gamma_hi - gamma) * gate with gamma_hi). Spans close at `end` and
/// are stored without the `skip` tokens.
#[pyclass(name = "SpanCopySession", module = "qlm", unsendable)]
pub struct PySpanCopySession {
    pub(crate) inner: b::SpanCopySession,
}

#[pymethods]
impl PySpanCopySession {
    #[new]
    #[pyo3(signature = (salience, query, skip, end, max_tokens, *, hops, rho, recency, gate, gamma, exclude_prefix, carry, apply, gamma_hi=None, later_reads=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        salience: PyReadonlyArray1<'_, f64>,
        query: PyReadonlyArray1<'_, bool>,
        skip: PyReadonlyArray1<'_, bool>,
        end: u32,
        max_tokens: usize,
        hops: usize,
        rho: f64,
        recency: f64,
        gate: Option<f64>,
        gamma: f64,
        exclude_prefix: bool,
        carry: bool,
        apply: &str,
        gamma_hi: Option<f64>,
        later_reads: Option<&str>,
    ) -> PyResult<Self> {
        let later = match later_reads {
            Some("renormalised") => Some(b::LaterReads::Renormalised),
            Some("scaled") => Some(b::LaterReads::Scaled),
            None => None,
            Some(x) => {
                return Err(PyValueError::new_err(format!(
                    "later_reads {x:?}: 'renormalised' or 'scaled'"
                )))
            }
        };
        let apply = match apply {
            "zerosum" => b::Apply::ZeroSum,
            "loglinear" => b::Apply::LogLinear,
            x => {
                return Err(PyValueError::new_err(format!(
                    "apply {x:?}: 'zerosum' or 'loglinear'"
                )))
            }
        };
        let cfg = b::SpanCopyConfig {
            salience: salience.as_slice().map_err(err)?.to_vec(),
            query: query.as_slice().map_err(err)?.to_vec(),
            skip: skip.as_slice().map_err(err)?.to_vec(),
            end,
            read: b::SpanReadConfig {
                hops,
                rho,
                recency,
                gate: match (gate, later) {
                    (Some(single), Some(later)) => b::FirstGate::Sharpness { single, later },
                    (None, None) => b::FirstGate::Off,
                    (Some(_), None) => {
                        return Err(PyValueError::new_err(
                            "a gate needs later_reads ('renormalised' or 'scaled')",
                        ))
                    }
                    (None, Some(_)) => {
                        return Err(PyValueError::new_err("later_reads without a gate"))
                    }
                },
            },
            gamma,
            gamma_hi,
            exclude_prefix,
            carry,
            apply,
        };
        Ok(PySpanCopySession {
            inner: b::SpanCopySession::new(cfg, max_tokens).map_err(err)?,
        })
    }

    /// The channel applied to lp.
    fn next_log_probs<'py>(
        &self,
        py: Python<'py>,
        lp: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self
            .inner
            .next_log_probs(lp.as_slice().map_err(err)?)
            .into_pyarray(py))
    }

    /// ([(token, score)], gate) of the next read, or None when nothing is addressed.
    fn scores(&self) -> Option<(Vec<(u32, f64)>, f64)> {
        self.inner.scores().map(|c| (c.scores, c.gate))
    }

    fn push(&mut self, tok: u32) -> PyResult<()> {
        self.inner.push(tok).map_err(err)
    }

    /// The stored spans, oldest first.
    #[getter]
    fn spans(&self) -> Vec<Vec<u32>> {
        self.inner.spans().to_vec()
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySpanCopySession>()
}
