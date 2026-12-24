//! Numeric read data and inspection for composed sessions. The checkpoint
//! supplies the derivation scorer through the normal Rust session builder.

use crate::compare::{PyAnswerTable, PyComparison, PyCountedGate};
use crate::quantity::PyQuantityLexicon;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use qlm_block as b;
use qlm_block::compose::{BooleanData, NumericData};
use std::sync::Arc;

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
            address: None,
            lexicon: Arc::new(l.inner.clone()),
            end_prior: b::compose::EndPrior::new(g.inner.params().a, g.inner.params().b)
                .map_err(PyValueError::new_err)?,
            value_gate: Arc::new(g.inner.clone()),
            boolean,
        })),
        _ => Err(PyValueError::new_err(
            "the numeric read needs quantity_lexicon and value_gate",
        )),
    }
}

fn node<'py>(py: Python<'py>, n: &b::compose::Node) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match n {
        b::compose::Node::Record {
            index,
            value,
            sentence,
            position,
        } => {
            d.set_item("record", index)?;
            d.set_item("value", value)?;
            d.set_item("sentence", sentence)?;
            d.set_item("position", position)?;
        }
        b::compose::Node::Apply {
            op,
            value,
            level,
            args,
        } => {
            d.set_item("op", op.name())?;
            d.set_item("value", value)?;
            d.set_item("level", level)?;
            let a: Vec<Bound<'py, PyDict>> =
                args.iter().map(|x| node(py, x)).collect::<PyResult<_>>()?;
            d.set_item("args", a)?;
        }
    }
    Ok(d)
}

/// A value trace as a dict (see `ComposedSession.trace`).
pub(crate) fn trace_dict<'py>(
    py: Python<'py>,
    t: &b::compose::ValueTrace,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("position", t.position)?;
    d.set_item("value", &t.value)?;
    d.set_item("lam", t.lam)?;
    d.set_item("p_value", t.p_value())?;
    d.set_item("posterior", t.posterior.clone())?;
    let r = &t.read;
    d.set_item("frame", &r.frame)?;
    let recs: Vec<Bound<'py, PyDict>> = (r.state.records.iter())
        .map(|x| {
            let e = PyDict::new(py);
            e.set_item("value", x.value.to_string())?;
            e.set_item("sentence", x.sentence)?;
            e.set_item("position", x.position)?;
            e.set_item("word", x.word)?;
            Ok(e)
        })
        .collect::<PyResult<_>>()?;
    d.set_item("records", recs)?;
    let ds = &r.derivations;
    let items: Vec<Bound<'py, PyDict>> = (ds.items.iter().zip(&ds.probs))
        .map(|(x, p)| {
            let e = PyDict::new(py);
            e.set_item("value", x.value.to_string())?;
            e.set_item("level", x.level)?;
            e.set_item("op", x.op.as_ref().map(|o| o.name()))?;
            let ops: Vec<(&str, usize)> = (x.operands.iter())
                .map(|o| match o {
                    b::Operand::Record(i) => ("record", *i),
                    b::Operand::Derived(i) => ("derivation", *i),
                })
                .collect();
            e.set_item("operands", ops)?;
            e.set_item("p", p)?;
            Ok(e)
        })
        .collect::<PyResult<_>>()?;
    d.set_item("derivations", items)?;
    d.set_item("support", t.support.clone())?;
    match t.top() {
        Some(n) => {
            let x = node(py, &n)?;
            x.set_item("expression", n.expression())?;
            d.set_item("top", x)?;
        }
        None => d.set_item("top", py.None())?,
    }
    Ok(d)
}
