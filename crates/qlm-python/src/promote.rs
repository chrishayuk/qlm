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

use crate::call::{id, operation, PyLibrary};
use crate::{from_py_json, to_py_json};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use qlm_alu::{Alu, Limits, Value};
use qlm_program::template::Template;
use qlm_synth::budget::Meter;
use qlm_synth::compose::json::{cases_from_json, provenance_json};
use qlm_synth::compose::{from_program, Acquisition};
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
    let (lib, _) = library.parts_mut();
    let p = from_template(&template, &constants, lib, &plan, &alu, bounds, &mut meter)
        .map_err(|r| err(r.to_string()))?;
    let provenance = provenance_json(&p.provenance);
    finish(
        py,
        library,
        p.id,
        p.new,
        &p.operation,
        provenance,
        meter.work.used,
    )
}

/// Verify an acquired program under explicit limits. The search history and domain
/// are caller declarations. Only execution of the supplied cases is certified here.
#[pyfunction]
#[pyo3(signature=(entry,library,cases,*,acquisition,domain,work,store_bits,result_bits,work_bits,max_steps))]
#[allow(clippy::too_many_arguments)]
fn promote_program<'py>(
    py: Python<'py>,
    entry: &str,
    library: &mut PyLibrary,
    cases: &Bound<'py, PyAny>,
    acquisition: &Bound<'py, PyDict>,
    domain: String,
    work: u64,
    store_bits: u64,
    result_bits: u64,
    work_bits: u64,
    max_steps: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let field = |k: &str| {
        acquisition
            .get_item(k)?
            .ok_or_else(|| err(format!("missing acquisition field {k}")))
    };
    let source = Acquisition {
        request: id(&field("request")?.extract::<String>()?)?,
        search: field("search")?.extract()?,
        steps: field("steps")?.extract()?,
        max_steps: field("max_steps")?.extract()?,
        claim: field("claim")?.extract()?,
    };
    if acquisition.len() != 5 {
        return Err(err("unknown acquisition field"));
    }
    let op = operation(entry)?;
    let plan = VerifyPlan {
        cases: cases_from_json(&from_py_json(py, cases)?).map_err(err)?,
        domain,
    };
    let mut meter = Meter::new(0, max_steps);
    let p = from_program(
        &op,
        &source,
        library.parts_mut().0,
        &plan,
        &Alu::new(Limits::bounded(result_bits, work_bits)),
        CallBounds { work, store_bits },
        &mut meter,
    )
    .map_err(|e| err(e.to_string()))?;
    finish(
        py,
        library,
        p.id,
        p.new,
        &p.operation,
        p.provenance,
        meter.work.used,
    )
}

fn finish<'py>(
    py: Python<'py>,
    library: &mut PyLibrary,
    key: qlm_program::capability::Id,
    new: bool,
    op: &qlm_program::graph::Operation,
    provenance: serde_json::Value,
    steps: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let records = library.parts_mut().1;
    // recorded for a new capability, and for an existing one that has no record yet (an identical program added
    // directly, or loaded without provenance); an existing record is kept
    records.entry(key).or_insert_with(|| provenance.clone());
    let entry = qlm_synth::json::operation_json(op).map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("id", key.to_string())?;
    d.set_item("new", new)?;
    d.set_item("entry", entry.to_string())?;
    d.set_item("provenance", to_py_json(py, &provenance)?)?;
    d.set_item("steps", steps)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(promote_template, m)?)?;
    m.add_function(wrap_pyfunction!(promote_program, m)?)?;
    Ok(())
}
