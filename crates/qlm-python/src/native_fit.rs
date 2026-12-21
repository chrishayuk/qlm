//! Graph acquisition bindings. All observations and estimates stay in Rust.
use crate::{args::err, block::PyBlockModel, exact::PyExactMemory};
use numpy::{ndarray::Array2, IntoPyArray};
use pyo3::{prelude::*, types::PyDict};
use qlm_block::{
    compose::ExactMixConfig,
    fit::{corpus, native},
};
use serde_json::json;

pyo3::create_exception!(qlm.learn, CorpusError, pyo3::exceptions::PyValueError);
pyo3::create_exception!(qlm.learn, CorpusIoError, CorpusError);
pyo3::create_exception!(qlm.learn, DigestMismatch, CorpusError);
pyo3::create_exception!(qlm.learn, InvalidManifest, CorpusError);
pyo3::create_exception!(qlm.learn, InvalidCorpusText, CorpusError);
pyo3::create_exception!(qlm.learn, StoryAlignmentError, CorpusError);
pyo3::create_exception!(qlm.learn, InvalidStoryId, CorpusError);
pyo3::create_exception!(qlm.learn, StoryOrderError, CorpusError);
pyo3::create_exception!(qlm.learn, StoryOverlap, CorpusError);
pyo3::create_exception!(qlm.learn, EmptyCorpus, CorpusError);
pyo3::create_exception!(qlm.learn, MissingUnknown, CorpusError);
pyo3::create_exception!(qlm.learn, CorpusLimit, CorpusError);
pyo3::create_exception!(qlm.learn, CorpusCancelled, CorpusError);

fn corpus_error(reason: corpus::Refusal) -> PyErr {
    use corpus::Refusal::*;
    match reason {
        Io(path) => CorpusIoError::new_err(path),
        Digest(path) => DigestMismatch::new_err(path),
        Manifest(reason) => InvalidManifest::new_err(reason),
        InvalidText(path) => InvalidCorpusText::new_err(path),
        Alignment => StoryAlignmentError::new_err("Alignment"),
        InvalidId(row) => InvalidStoryId::new_err(row),
        OutOfOrder(row) => StoryOrderError::new_err(row),
        Overlap(id) => StoryOverlap::new_err(id),
        Empty => EmptyCorpus::new_err("Empty"),
        UnsupportedCharacter(c) => {
            crate::spell::encode_error(qlm_block::spell::EncodeError::UnsupportedCharacter(c))
        }
        MissingUnknown => self::MissingUnknown::new_err("MissingUnknown"),
        Limit => CorpusLimit::new_err("Limit"),
        Cancelled => CorpusCancelled::new_err("Cancelled"),
    }
}

type Documents = Vec<Vec<Vec<u32>>>;

fn limits(py: Python<'_>, settings: &Bound<'_, PyDict>) -> PyResult<native::Limits> {
    serde_json::from_value(crate::from_py_json(py, settings)?).map_err(err)
}

fn cancelled() -> bool {
    Python::attach(|py| py.check_signals().is_err())
}

fn report(estimate: &native::Estimate) -> serde_json::Value {
    json!({
        "nll":estimate.loss,
        "iterations":estimate.iterations,
        "positions":estimate.positions,
        "criterion":estimate.criterion,
        "gradient_inf":estimate.gradient_inf,
        "ends":estimate.ends,
        "converged":estimate.criterion.converged(),
    })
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
        .detach(|| native::readout(&m, &documents, penalties, limits, &cancelled, &|_| ()))
        .map_err(|e| err(format!("readout acquisition: {e:?}")))?;
    let report = crate::to_py_json(py, &report(&estimate))?;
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
    let (estimate, baseline, nll, control, check_positions) = py
        .detach(|| {
            native::mixture(
                &model.inner,
                memory.inner.clone(),
                params,
                &train,
                &check,
                limits,
                &cancelled,
                &|_| (),
            )
        })
        .map_err(|e| err(format!("mixture acquisition: {e:?}")))?;
    let mut fitted = report(&estimate);
    fitted["k_base"] = json!(estimate.parameters[0]);
    fitted["w"] = json!(estimate.parameters[1]);
    fitted["nll_base_alone"] = json!(baseline);
    let validation = json!({"nll":nll,"nll_base_alone":control,"positions":check_positions});
    crate::to_py_json(py, &json!([fitted, validation]))
}

/// This binding serves the frozen drivers, whose vocabulary held every statistics word.
const EVERY_WORD: usize = 1;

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
                EVERY_WORD,
                stats_limit,
                readout_limit,
                &cancelled,
            )
        })
        .map_err(corpus_error)?;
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
        .detach(|| {
            corpus::exact(
                &statistics,
                &readout,
                &heldout,
                EVERY_WORD,
                positions,
                &cancelled,
            )
        })
        .map_err(corpus_error)?;
    Ok((r.vocab, r.memory, r.prefix, r.train, r.check)
        .into_pyobject(py)?
        .unbind()
        .into_any())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("CorpusError", m.py().get_type::<CorpusError>())?;
    m.add("CorpusIoError", m.py().get_type::<CorpusIoError>())?;
    m.add("DigestMismatch", m.py().get_type::<DigestMismatch>())?;
    m.add("InvalidManifest", m.py().get_type::<InvalidManifest>())?;
    m.add("InvalidCorpusText", m.py().get_type::<InvalidCorpusText>())?;
    m.add(
        "StoryAlignmentError",
        m.py().get_type::<StoryAlignmentError>(),
    )?;
    m.add("InvalidStoryId", m.py().get_type::<InvalidStoryId>())?;
    m.add("StoryOrderError", m.py().get_type::<StoryOrderError>())?;
    m.add("StoryOverlap", m.py().get_type::<StoryOverlap>())?;
    m.add("EmptyCorpus", m.py().get_type::<EmptyCorpus>())?;
    m.add("MissingUnknown", m.py().get_type::<MissingUnknown>())?;
    m.add("CorpusLimit", m.py().get_type::<CorpusLimit>())?;
    m.add("CorpusCancelled", m.py().get_type::<CorpusCancelled>())?;
    m.add_function(wrap_pyfunction!(readout_corpus, m)?)?;
    m.add_function(wrap_pyfunction!(exact_corpus, m)?)?;
    m.add_function(wrap_pyfunction!(native_readout, m)?)?;
    m.add_function(wrap_pyfunction!(native_mixture, m)?)?;
    Ok(())
}
