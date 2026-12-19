//! Graph acquisition bindings. All observations and estimates stay in Rust.
use crate::{args::err, block::PyBlockModel, exact::PyExactMemory};
use numpy::{ndarray::Array2, IntoPyArray};
use pyo3::{prelude::*, types::PyDict};
use qlm_block::{
    compose::ExactMixConfig,
    fit::{corpus, native},
};
use serde_json::json;

type Documents = Vec<Vec<Vec<u32>>>;

fn limits(py: Python<'_>, settings: &Bound<'_, PyDict>) -> PyResult<native::Limits> {
    serde_json::from_value(crate::from_py_json(py, settings)?).map_err(err)
}

fn cancelled() -> bool {
    Python::attach(|py| py.check_signals().is_err())
}

#[pyfunction]
fn native_readout(
    py: Python<'_>,
    parts: &Bound<'_, PyDict>,
    documents: Documents,
    penalties: [f64; 2],
    settings: &Bound<'_, PyDict>,
) -> PyResult<Py<PyAny>> {
    let args = crate::sections_native::parse(py, parts)?;
    let limits = limits(py, settings)?;
    let m = args.model.before_readout(args.policies).map_err(err)?;
    let estimate = py
        .detach(|| native::readout(&m, &documents, penalties, limits, &cancelled))
        .map_err(|e| err(format!("readout acquisition: {e:?}")))?;
    let report = crate::to_py_json(
        py,
        &json!({"nll":estimate.loss,"iterations":estimate.iterations,"positions":estimate.positions,"converged":true}),
    )?;
    let w = Array2::from_shape_vec((m.width() + 1, m.v1()), estimate.parameters)
        .map_err(err)?
        .into_pyarray(py);
    Ok((w, report).into_pyobject(py)?.unbind().into_any())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn native_mixture(
    py: Python<'_>,
    model: &PyBlockModel,
    memory: &PyExactMemory,
    train: Documents,
    check: Documents,
    start: [f64; 2],
    floor: f64,
    prefix: Vec<u32>,
    settings: &Bound<'_, PyDict>,
) -> PyResult<Py<PyAny>> {
    let limits = limits(py, settings)?;
    let params = ExactMixConfig {
        k_base: start[0],
        w: start[1],
        floor,
        prefix,
    };
    let (estimate, baseline, nll, control) = py
        .detach(|| {
            native::mixture(
                &model.inner,
                memory.inner.clone(),
                params,
                &train,
                &check,
                limits,
                &cancelled,
            )
        })
        .map_err(|e| err(format!("mixture acquisition: {e:?}")))?;
    crate::to_py_json(
        py,
        &json!([{"k_base":estimate.parameters[0],"w":estimate.parameters[1],"nll":estimate.loss,"iterations":estimate.iterations,"positions":estimate.positions,"nll_base_alone":baseline,"converged":true},
        {"nll":nll,"nll_base_alone":control,"positions":check.iter().flatten().map(|s|s.len()+1).sum::<usize>()}]),
    )
}

#[pyfunction]
#[pyo3(signature=(statistics, readout, stats_limit, readout_limit))]
fn readout_corpus(
    py: Python<'_>,
    statistics: corpus::Source,
    readout: corpus::Source,
    stats_limit: Option<usize>,
    readout_limit: usize,
) -> PyResult<Py<PyAny>> {
    let r = py
        .detach(|| {
            corpus::readout(
                &statistics,
                &readout,
                stats_limit,
                readout_limit,
                &cancelled,
            )
        })
        .map_err(|e| err(format!("readout corpus: {e:?}")))?;
    Ok((r.vocab, r.statistics, r.readout)
        .into_pyobject(py)?
        .unbind()
        .into_any())
}

#[pyfunction]
fn exact_corpus(
    py: Python<'_>,
    statistics: corpus::Source,
    readout: corpus::Source,
    heldout: corpus::Source,
    positions: usize,
) -> PyResult<Py<PyAny>> {
    let r = py
        .detach(|| corpus::exact(&statistics, &readout, &heldout, positions, &cancelled))
        .map_err(|e| err(format!("exact corpus: {e:?}")))?;
    Ok((r.vocab, r.memory, r.prefix, r.train, r.check)
        .into_pyobject(py)?
        .unbind()
        .into_any())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(readout_corpus, m)?)?;
    m.add_function(wrap_pyfunction!(exact_corpus, m)?)?;
    m.add_function(wrap_pyfunction!(native_readout, m)?)?;
    m.add_function(wrap_pyfunction!(native_mixture, m)?)?;
    Ok(())
}
