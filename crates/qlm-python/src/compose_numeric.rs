//! The numeric read's pieces of a `Composition` from Python: its data (lexicon, gates,
//! comparison, answer table, the base words) and the pluggable derivation policy, a Python
//! callable `factory(text) -> policy(level, items)` (items as `qlm.derive`'s policy receives
//! them).

use crate::compare::{PyAnswerTable, PyComparison, PyCountedGate};
use crate::quantity::{derivation_list, PyQuantityLexicon};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_block as b;
use qlm_block::compose::{BooleanData, NumericData, ReadPolicy};
use std::ops::Range;
use std::sync::Arc;

/// A Python policy factory: `begin(text)` calls `factory(text)`, whose result scores the levels.
pub(crate) struct PyReadPolicy {
    factory: Py<PyAny>,
    current: Option<Py<PyAny>>,
}

impl PyReadPolicy {
    pub(crate) fn new(factory: Py<PyAny>) -> Self {
        PyReadPolicy {
            factory,
            current: None,
        }
    }
}

impl ReadPolicy for PyReadPolicy {
    fn begin(&mut self, text: &str) -> Result<(), String> {
        Python::attach(|py| {
            let p = self.factory.call1(py, (text,)).map_err(|e| e.to_string())?;
            self.current = Some(p);
            Ok(())
        })
    }

    fn score(
        &mut self,
        _: &b::QuantityState,
        items: &[b::Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, String> {
        let f = self.current.as_ref().ok_or("score before begin")?;
        let level = items[new.start].level;
        Python::attach(|py| {
            let list = derivation_list(py, items, new.clone())?;
            f.call1(py, (level, list))?.extract::<Vec<f64>>(py)
        })
        .map_err(|e| e.to_string())
    }
}

/// The numeric read's data from its Python objects (all or none of the Boolean read's).
pub(crate) fn numeric_data(
    lexicon: Option<PyRef<'_, PyQuantityLexicon>>,
    value_gate: Option<PyRef<'_, PyCountedGate>>,
    bool_gate: Option<PyRef<'_, PyCountedGate>>,
    comparison: Option<PyRef<'_, PyComparison>>,
    answer_table: Option<PyRef<'_, PyAnswerTable>>,
) -> PyResult<Option<NumericData>> {
    let boolean = match (bool_gate, comparison, answer_table) {
        (None, None, None) => None,
        (Some(g), Some(c), Some(t)) => Some(BooleanData {
            gate: Arc::new(g.inner.clone()),
            comparison: Arc::new(c.inner.clone()),
            table: Arc::new(t.inner.clone()),
        }),
        _ => {
            return Err(PyValueError::new_err(
                "the Boolean read needs bool_gate, comparison and answer_table",
            ))
        }
    };
    match (lexicon, value_gate) {
        (None, None) if boolean.is_none() => Ok(None),
        (Some(l), Some(g)) => Ok(Some(NumericData {
            lexicon: Arc::new(l.inner.clone()),
            value_gate: Arc::new(g.inner.clone()),
            boolean,
        })),
        _ => Err(PyValueError::new_err(
            "the numeric read needs quantity_lexicon and value_gate",
        )),
    }
}
