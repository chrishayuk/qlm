//! Promotion of a cycle template into an acquired capability (`qlm_synth::compose::from_template`, R12):
//! `promote_template(template, constants, library, cases, *, domain, work, store_bits, result_bits, work_bits,
//! max_steps)`.
//!
//! `template` is exactly the list `run_cycle` returns as a chain's `template`; `constants` the values of the cycle's
//! constant nodes, in order (integers); `library` a `qlm.capabilities.Library` holding the step capabilities, which
//! the promoted capability is inserted into; `cases` the caller's verification cases `[{"inputs": [...], "output":
//! v}, ...]`: fresh, domain-correct inputs and the outputs of the caller's own reference (a functional test, not a
//! proof; the engine never makes cases). Every bound is required. Returns `{id, new, entry, provenance}` (`entry`:
//! JSON text, as `Invocable` takes it); raises ValueError naming the refusal, the library then unchanged. The provenance is
//! recorded in the library (`Library.provenance(id)`) when the capability is new, and also when it was already there
//! (`new` False) without a record; an existing record is kept.

use crate::call::PyLibrary;
use crate::{from_py_json, to_py_json};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use qlm_alu::{Alu, Limits, Value};
use qlm_program::template::Template;
use qlm_synth::budget::Meter;
use qlm_synth::compose::json::{cases_from_json, provenance_json};
use qlm_synth::compose::{from_template, CallBounds, VerifyPlan};

fn err(s: impl Into<String>) -> PyErr {
    PyValueError::new_err(s.into())
}

/// Compiles, verifies on `cases` and admits an invoke-only cycle template (see the module documentation).
#[pyfunction]
#[pyo3(signature = (template, constants, library, cases, *, domain, work, store_bits, result_bits, work_bits, max_steps))]
#[allow(clippy::too_many_arguments)]
fn promote_template<'py>(
    py: Python<'py>,
    template: &Bound<'py, PyAny>,
    constants: Vec<i64>,
    library: &mut PyLibrary,
    cases: &Bound<'py, PyAny>,
    domain: String,
    work: u64,
    store_bits: u64,
    result_bits: u64,
    work_bits: u64,
    max_steps: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let template = Template::from_json(&from_py_json(py, template)?).map_err(err)?;
    let plan = VerifyPlan {
        cases: cases_from_json(&from_py_json(py, cases)?).map_err(err)?,
        domain,
    };
    let constants: Vec<Value> = constants.into_iter().map(Value::int).collect();
    let alu = Alu::new(Limits::bounded(result_bits, work_bits));
    let bounds = CallBounds { work, store_bits };
    let mut meter = Meter::new(u64::MAX, max_steps);
    let (lib, records) = library.parts_mut();
    let p = from_template(&template, &constants, lib, &plan, &alu, bounds, &mut meter)
        .map_err(|r| err(r.to_string()))?;
    let provenance = provenance_json(&p.provenance);
    // recorded for a new capability, and for an existing one that has no record yet (an identical program added
    // directly, or loaded without provenance); an existing record is kept
    records.entry(p.id).or_insert_with(|| provenance.clone());
    let entry = qlm_synth::json::operation_json(&p.operation).map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("id", p.id.to_string())?;
    d.set_item("new", p.new)?;
    d.set_item("entry", entry.to_string())?;
    d.set_item("provenance", to_py_json(py, &provenance)?)?;
    d.set_item("steps", meter.work.used)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(promote_template, m)?)?;
    Ok(())
}
