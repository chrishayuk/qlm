//! Bindings for further heads and contextual values (qlm_block::heads) and their read credit
//! (qlm_block::fit::reads): getters, replacements of learned tables (the value half of
//! cooperative value/readout fitting) and `read_grads`.

use crate::args::{err, slice2};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use qlm_block as b;

pub(crate) fn arr<'py>(
    py: Python<'py>,
    data: Vec<f64>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    Ok(numpy::ndarray::Array2::from_shape_vec((rows, cols), data)
        .map_err(err)?
        .into_pyarray(py))
}

fn table(a: &PyReadonlyArray2<'_, f64>, shape: (usize, usize), what: &str) -> PyResult<Vec<f64>> {
    if a.as_array().dim() != shape {
        return Err(PyValueError::new_err(format!(
            "{what} must be {} x {}",
            shape.0, shape.1
        )));
    }
    let data = slice2(a, what)?.to_vec();
    if data.iter().any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err(format!("{what} must be finite")));
    }
    Ok(data)
}

/// A summary of the read mechanism: {"context": din x d or None, "heads": [{"values", "context"}]}.
pub(crate) fn heads<'py>(py: Python<'py>, m: &b::Model) -> PyResult<Bound<'py, PyDict>> {
    let (rows, d, din) = (m.embed.rows(), m.d(), m.first_pass_width());
    let out = PyDict::new(py);
    match &m.context {
        Some(c) => out.set_item("context", arr(py, c.u.clone(), din, d)?)?,
        None => out.set_item("context", py.None())?,
    }
    let list = PyList::empty(py);
    for h in &m.heads {
        let e = PyDict::new(py);
        e.set_item(
            "values",
            arr(
                py,
                (0..rows).flat_map(|r| h.values.row(r)).collect(),
                rows,
                d,
            )?,
        )?;
        match &h.context {
            Some(c) => e.set_item("context", arr(py, c.u.clone(), din, d)?)?,
            None => e.set_item("context", py.None())?,
        }
        list.append(e)?;
    }
    out.set_item("heads", list)?;
    out.set_item("first_pass_width", din)?;
    Ok(out)
}

/// The model with the primary context map replaced (din x d), or removed with None.
pub(crate) fn with_context(
    m: &b::Model,
    u: Option<PyReadonlyArray2<'_, f64>>,
) -> PyResult<b::Model> {
    let mut out = m.clone();
    out.context = match u {
        None => None,
        Some(u) => {
            if m.memory.is_some() || !m.arm.attention {
                return Err(PyValueError::new_err(
                    "contextual values need attention and no memory stage",
                ));
            }
            let (din, d) = (m.first_pass_width(), m.d());
            Some(
                b::ContextValue::new(din, d, table(&u, (din, d), "the context map")?)
                    .map_err(err)?,
            )
        }
    };
    Ok(out)
}

/// The model with further head `i`'s value table and (optionally) context map replaced.
pub(crate) fn with_head(
    m: &b::Model,
    i: usize,
    values: Option<PyReadonlyArray2<'_, f64>>,
    context: Option<PyReadonlyArray2<'_, f64>>,
) -> PyResult<b::Model> {
    if i >= m.heads.len() {
        return Err(PyValueError::new_err(format!(
            "head {i} of {}",
            m.heads.len()
        )));
    }
    let (rows, d, din) = (m.embed.rows(), m.d(), m.first_pass_width());
    let mut out = m.clone();
    if let Some(v) = values {
        out.heads[i].values =
            b::Embeddings::dense(d, table(&v, (rows, d), "a head's value table")?);
    }
    if let Some(u) = context {
        if out.heads[i].context.is_none() {
            return Err(PyValueError::new_err(format!(
                "head {i} has no context map"
            )));
        }
        out.heads[i].context = Some(
            b::ContextValue::new(din, d, table(&u, (din, d), "the context map")?).map_err(err)?,
        );
    }
    Ok(out)
}

/// Gradients of the read parameters from read credit g (positions x d).
pub(crate) fn read_grads<'py>(
    py: Python<'py>,
    m: &b::Model,
    seqs: Vec<Vec<usize>>,
    g: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let n: usize = seqs.iter().map(Vec::len).sum();
    let gd = table(&g, (n, m.d()), "the read credit")?;
    for s in &seqs {
        if s.iter().any(|&t| t > m.v) {
            return Err(PyValueError::new_err("a token out of range"));
        }
    }
    let r = py
        .detach(|| m.read_grads(&seqs, &gd))
        .map_err(PyValueError::new_err)?;
    let (rows, d, din) = (m.embed.rows(), m.d(), m.first_pass_width());
    let out = PyDict::new(py);
    out.set_item("values", arr(py, r.values, rows, d)?)?;
    match r.context {
        Some(c) => out.set_item("context", arr(py, c, din, d)?)?,
        None => out.set_item("context", py.None())?,
    }
    let list = PyList::empty(py);
    for (v, c) in r.heads {
        let e = PyDict::new(py);
        e.set_item("values", arr(py, v, rows, d)?)?;
        match c {
            Some(c) => e.set_item("context", arr(py, c, din, d)?)?,
            None => e.set_item("context", py.None())?,
        }
        list.append(e)?;
    }
    out.set_item("heads", list)?;
    Ok(out)
}
