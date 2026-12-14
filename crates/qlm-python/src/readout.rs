//! Bindings for the linear-softmax readout's objective and gradients
//! (`qlm_block::readout::linear`): `linear_nll`, `linear_nll_grad`, `linear_nll_grad_input`,
//! `linear_nll_grad_l2`, `linear_grouped_nll_grad_l2`, `linear_grouped_tied_nll_grad`; and its
//! forward map for given states: `linear_logits`, `linear_log_probs`.

use crate::args::{err, slice2};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_block::readout::linear;

/// The soft-tied readout objective over grouped classes (see
/// qlm_block::readout::linear::grouped_tied_nll_grad): theta (D + 1) x G in (optionally
/// sqrt(mult)-rescaled) coordinates, mult G multiplicities, lam_rows D per-row penalties, lam_b
/// the bias penalty, prior D x G (or None for none), beta the prior's scale. y targets in 0..G.
/// Returns (objective, gradient with respect to theta, derivative with respect to beta).
#[pyfunction]
#[pyo3(signature = (x, y, theta, mult, lam_rows, lam_b, prior, beta, rescale))]
#[allow(clippy::too_many_arguments)]
pub fn linear_grouped_tied_nll_grad<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, i64>,
    theta: PyReadonlyArray2<'py, f64>,
    mult: PyReadonlyArray1<'py, f64>,
    lam_rows: PyReadonlyArray1<'py, f64>,
    lam_b: f64,
    prior: Option<PyReadonlyArray2<'py, f64>>,
    beta: f64,
    rescale: bool,
) -> PyResult<(f64, Bound<'py, PyArray2<f64>>, f64)> {
    let (n, dd) = x.as_array().dim();
    let (wr, v) = theta.as_array().dim();
    if wr != dd + 1
        || y.as_array().len() != n
        || mult.as_array().len() != v
        || lam_rows.as_array().len() != dd
    {
        return Err(PyValueError::new_err(
            "shapes: X N x D, y N, theta (D + 1) x G, mult G, lam_rows D",
        ));
    }
    if let Some(p) = &prior {
        if p.as_array().dim() != (dd, v) {
            return Err(PyValueError::new_err("shapes: prior D x G"));
        }
    }
    let lr: Vec<f64> = lam_rows.as_array().iter().cloned().collect();
    if !(lam_b >= 0.0 && lr.iter().all(|&l| l >= 0.0)) {
        return Err(PyValueError::new_err("penalties must be non-negative"));
    }
    if !beta.is_finite() {
        return Err(PyValueError::new_err("beta must be finite"));
    }
    let xs = slice2(&x, "X")?;
    let ts = slice2(&theta, "theta")?;
    let ps: &[f64] = match &prior {
        Some(p) => slice2(p, "prior")?,
        None => &[],
    };
    let ms: Vec<f64> = mult.as_array().iter().cloned().collect();
    if ms.iter().any(|&m| m.is_nan() || m < 1.0) {
        return Err(PyValueError::new_err("multiplicities must be >= 1"));
    }
    let ys: Vec<usize> = y
        .as_slice()
        .map_err(err)?
        .iter()
        .map(|&t| t as usize)
        .collect();
    if ys.iter().any(|&t| t >= v) {
        return Err(PyValueError::new_err("a target is out of range"));
    }
    let (f, g, gb) = py.detach(|| {
        linear::grouped_tied_nll_grad(xs, &ys, dd, ts, v, &ms, &lr, lam_b, ps, beta, rescale)
    });
    Ok((
        f,
        numpy::ndarray::Array2::from_shape_vec((dd + 1, v), g)
            .map_err(err)?
            .into_pyarray(py),
        gb,
    ))
}

/// The penalised readout objective over grouped classes (see qlm_block::readout::linear::grouped_nll_grad_l2):
/// theta (D + 1) x G in (optionally sqrt(mult)-rescaled) coordinates, mult G multiplicities,
/// y targets in 0..G. Returns the objective and its gradient with respect to theta.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn linear_grouped_nll_grad_l2<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, i64>,
    theta: PyReadonlyArray2<'py, f64>,
    mult: PyReadonlyArray1<'py, f64>,
    lam_w: f64,
    lam_b: f64,
    rescale: bool,
) -> PyResult<(f64, Bound<'py, PyArray2<f64>>)> {
    let (n, dd) = x.as_array().dim();
    let (wr, v) = theta.as_array().dim();
    if wr != dd + 1 || y.as_array().len() != n || mult.as_array().len() != v {
        return Err(PyValueError::new_err(
            "shapes: X N x D, y N, theta (D + 1) x G, mult G",
        ));
    }
    if !(lam_w >= 0.0 && lam_b >= 0.0) {
        return Err(PyValueError::new_err("penalties must be non-negative"));
    }
    let xs = slice2(&x, "X")?;
    let ts = slice2(&theta, "theta")?;
    let ms: Vec<f64> = mult.as_array().iter().cloned().collect();
    if ms.iter().any(|&m| m.is_nan() || m < 1.0) {
        return Err(PyValueError::new_err("multiplicities must be >= 1"));
    }
    let ys: Vec<usize> = y
        .as_slice()
        .map_err(err)?
        .iter()
        .map(|&t| t as usize)
        .collect();
    if ys.iter().any(|&t| t >= v) {
        return Err(PyValueError::new_err("a target is out of range"));
    }
    let (f, g) =
        py.detach(|| linear::grouped_nll_grad_l2(xs, &ys, dd, ts, v, &ms, lam_w, lam_b, rescale));
    Ok((
        f,
        numpy::ndarray::Array2::from_shape_vec((dd + 1, v), g)
            .map_err(err)?
            .into_pyarray(py),
    ))
}

/// The L2-penalised readout objective: mean NLL (nats) + lam_w/2 ||W[:D]||^2 + lam_b/2 ||W[D]||^2,
/// and its gradient, (D + 1) x V.
#[pyfunction]
pub fn linear_nll_grad_l2<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, i64>,
    w: PyReadonlyArray2<'py, f64>,
    lam_w: f64,
    lam_b: f64,
) -> PyResult<(f64, Bound<'py, PyArray2<f64>>)> {
    let (n, dd) = x.as_array().dim();
    let (wr, v) = w.as_array().dim();
    if wr != dd + 1 || y.as_array().len() != n {
        return Err(PyValueError::new_err("shapes: X N x D, y N, W (D + 1) x V"));
    }
    if !(lam_w >= 0.0 && lam_b >= 0.0) {
        return Err(PyValueError::new_err("penalties must be non-negative"));
    }
    let xs = slice2(&x, "X")?;
    let ws = slice2(&w, "W")?;
    let ys: Vec<usize> = y
        .as_slice()
        .map_err(err)?
        .iter()
        .map(|&t| t as usize)
        .collect();
    if ys.iter().any(|&t| t >= v) {
        return Err(PyValueError::new_err("a target is out of range"));
    }
    let (f, g) = py.detach(|| linear::nll_grad_l2(xs, &ys, dd, ws, v, lam_w, lam_b));
    Ok((
        f,
        numpy::ndarray::Array2::from_shape_vec((dd + 1, v), g)
            .map_err(err)?
            .into_pyarray(py),
    ))
}

/// Mean negative log-likelihood (nats) and gradient of the linear-softmax readout
/// softmax(X W[:-1] + W[-1]); X is N x D, y N targets, W (D + 1) x V. Deterministic.
#[pyfunction]
pub fn linear_nll_grad<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, i64>,
    w: PyReadonlyArray2<'py, f64>,
) -> PyResult<(f64, Bound<'py, PyArray2<f64>>)> {
    let (n, dd) = x.as_array().dim();
    let (wr, v) = w.as_array().dim();
    if wr != dd + 1 || y.as_array().len() != n {
        return Err(PyValueError::new_err("shapes: X N x D, y N, W (D + 1) x V"));
    }
    let xs = slice2(&x, "X")?;
    let ws = slice2(&w, "W")?;
    let ys: Vec<usize> = y
        .as_slice()
        .map_err(err)?
        .iter()
        .map(|&t| t as usize)
        .collect();
    if ys.iter().any(|&t| t >= v) {
        return Err(PyValueError::new_err("a target is out of range"));
    }
    let (f, g) = py.detach(|| linear::nll_grad(xs, &ys, dd, ws, v));
    Ok((
        f,
        numpy::ndarray::Array2::from_shape_vec((dd + 1, v), g)
            .map_err(err)?
            .into_pyarray(py),
    ))
}

/// Mean negative log-likelihood (nats) of the linear-softmax readout and its gradient with
/// respect to the input columns c0..c1 of X (N x (c1 - c0)), the readout W fixed. Deterministic.
#[pyfunction]
pub fn linear_nll_grad_input<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, i64>,
    w: PyReadonlyArray2<'py, f64>,
    c0: usize,
    c1: usize,
) -> PyResult<(f64, Bound<'py, PyArray2<f64>>)> {
    let (n, dd) = x.as_array().dim();
    let (wr, v) = w.as_array().dim();
    if wr != dd + 1 || y.as_array().len() != n {
        return Err(PyValueError::new_err("shapes: X N x D, y N, W (D + 1) x V"));
    }
    if c0 > c1 || c1 > dd {
        return Err(PyValueError::new_err("columns: need c0 <= c1 <= D"));
    }
    let xs = slice2(&x, "X")?;
    let ws = slice2(&w, "W")?;
    let ys: Vec<usize> = y
        .as_slice()
        .map_err(err)?
        .iter()
        .map(|&t| t as usize)
        .collect();
    if ys.iter().any(|&t| t >= v) {
        return Err(PyValueError::new_err("a target is out of range"));
    }
    let (f, g) = py.detach(|| linear::nll_grad_input(xs, &ys, dd, ws, v, c0, c1));
    Ok((
        f,
        numpy::ndarray::Array2::from_shape_vec((n, c1 - c0), g)
            .map_err(err)?
            .into_pyarray(py),
    ))
}

/// Mean negative log-likelihood (nats) of the linear-softmax readout, without the gradient.
#[pyfunction]
pub fn linear_nll<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, i64>,
    w: PyReadonlyArray2<'py, f64>,
) -> PyResult<f64> {
    let (n, dd) = x.as_array().dim();
    let (wr, v) = w.as_array().dim();
    if wr != dd + 1 || y.as_array().len() != n {
        return Err(PyValueError::new_err("shapes: X N x D, y N, W (D + 1) x V"));
    }
    let xs = slice2(&x, "X")?;
    let ws = slice2(&w, "W")?;
    let ys: Vec<usize> = y
        .as_slice()
        .map_err(err)?
        .iter()
        .map(|&t| t as usize)
        .collect();
    if ys.iter().any(|&t| t >= v) {
        return Err(PyValueError::new_err("a target is out of range"));
    }
    Ok(py.detach(|| linear::nll(xs, &ys, dd, ws, v)))
}

/// Logits X W[..D] + W[D] for N states (X N x D, W (D + 1) x V), by the engine's readout kernel
/// (`qlm_block::readout::linear::logits_into`, the one `BlockModel` decodes with); with
/// `log_probs`, each row minus its log-sum-exp. Rows are independent: computed in parallel
/// blocks, identical to one sequential pass.
fn decode<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    w: PyReadonlyArray2<'py, f64>,
    log_probs: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    use rayon::prelude::*;
    let (n, dd) = x.as_array().dim();
    let (wr, v) = w.as_array().dim();
    if wr != dd + 1 || v == 0 {
        return Err(PyValueError::new_err(
            "shapes: X N x D, W (D + 1) x V with V >= 1",
        ));
    }
    let (xs, ws) = (slice2(&x, "X")?, slice2(&w, "W")?);
    let mut out = vec![0.0; n * v];
    const BLOCK: usize = 256;
    py.detach(|| {
        out.par_chunks_mut(BLOCK * v)
            .enumerate()
            .for_each(|(bi, o)| {
                let (r0, rows) = (bi * BLOCK, o.len() / v);
                linear::logits_into(&xs[r0 * dd..(r0 + rows) * dd], rows, dd, ws, v, o);
                if log_probs {
                    for row in o.chunks_mut(v) {
                        let s = qlm_block::readout::logsumexp(row);
                        row.iter_mut().for_each(|z| *z -= s);
                    }
                }
            })
    });
    Ok(numpy::ndarray::Array2::from_shape_vec((n, v), out)
        .map_err(err)?
        .into_pyarray(py))
}

/// The readout's logits for given states: X (N x D), W ((D + 1) x V, last row the bias) -> N x V.
#[pyfunction]
pub fn linear_logits<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    w: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    decode(py, x, w, false)
}

/// The readout's log-probabilities (log-softmax of `linear_logits`) for given states -> N x V.
#[pyfunction]
pub fn linear_log_probs<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    w: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    decode(py, x, w, true)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(linear_logits, m)?)?;
    m.add_function(wrap_pyfunction!(linear_log_probs, m)?)?;
    m.add_function(wrap_pyfunction!(linear_nll_grad, m)?)?;
    m.add_function(wrap_pyfunction!(linear_nll_grad_l2, m)?)?;
    m.add_function(wrap_pyfunction!(linear_grouped_nll_grad_l2, m)?)?;
    m.add_function(wrap_pyfunction!(linear_grouped_tied_nll_grad, m)?)?;
    m.add_function(wrap_pyfunction!(linear_nll, m)?)?;
    m.add_function(wrap_pyfunction!(linear_nll_grad_input, m)?)?;
    Ok(())
}

/// Readout terms over named rows (`qlm_block::readout::rows`) from
/// {"before": token, "tables": {name: rows x width float64}, "terms": [{"parts": [(table, offset), ...],
/// "w": width x V1 float64, optionally "target_filter": "unseen_in_story"}]}: tables in the dict's order, terms
/// in list order.
pub(crate) fn readout_rows(
    d: &Bound<'_, pyo3::types::PyDict>,
    v1: usize,
) -> PyResult<qlm_block::readout::rows::ReadoutRows> {
    use qlm_block::readout::rows::{
        OriginWeights, ReadoutRows, RowPart, RowTable, RowTerm, Targets,
    };
    for k in d.keys() {
        let k: String = k.extract()?;
        if !["before", "tables", "terms"].contains(&k.as_str()) {
            return Err(PyValueError::new_err(format!(
                "readout_rows: unknown key {k:?}"
            )));
        }
    }
    let get = |k: &str| {
        d.get_item(k)?
            .ok_or_else(|| PyValueError::new_err(format!("readout_rows: missing {k:?}")))
    };
    let before: usize = get("before")?.extract()?;
    let mut tables = Vec::new();
    let tabs = get("tables")?;
    let tabs = (tabs.cast::<pyo3::types::PyDict>()).map_err(|_| {
        PyValueError::new_err("readout_rows: \"tables\" is a dict of name to array")
    })?;
    for (name, a) in tabs.iter() {
        let name: String = name.extract()?;
        let a: PyReadonlyArray2<'_, f64> = a.extract()?;
        let (rows, width) = a.as_array().dim();
        let data = slice2(&a, &name)?.to_vec();
        tables.push(RowTable {
            name,
            rows,
            width,
            data,
        });
    }
    let mut terms = Vec::new();
    for (i, t) in get("terms")?.try_iter()?.enumerate() {
        let t = t?;
        let t = (t.cast::<pyo3::types::PyDict>())
            .map_err(|_| PyValueError::new_err(format!("readout_rows term {i}: a dict")))?;
        let parts = (t.get_item("parts")?).ok_or_else(|| {
            PyValueError::new_err(format!("readout_rows term {i}: missing \"parts\""))
        })?;
        let w: PyReadonlyArray2<'_, f64> = (t.get_item("w")?)
            .ok_or_else(|| PyValueError::new_err(format!("readout_rows term {i}: missing \"w\"")))?
            .extract()?;
        let table_of = |name: &str| {
            (tables.iter().position(|t| t.name == name)).ok_or_else(|| {
                PyValueError::new_err(format!("readout_rows term {i}: no table {name:?}"))
            })
        };
        // a part: (name, offset) for a lookup, or {"decayed_mean": name, "min_offset": k, "decays": [...]}, with
        // optionally "origins": [names] or "origin_weight": {name: weight} (every mode and "unstated")
        let parts = (parts.try_iter()?)
            .map(|p| {
                let p = p?;
                if let Ok(d) = p.cast::<pyo3::types::PyDict>() {
                    if let Some(k) = (d.keys().iter())
                        .map(|k| k.extract::<String>().unwrap_or_default())
                        .find(|k| {
                            ![
                                "decayed_mean",
                                "min_offset",
                                "decays",
                                "origins",
                                "origin_weight",
                            ]
                            .contains(&k.as_str())
                        })
                    {
                        return Err(PyValueError::new_err(format!(
                            "readout_rows term {i}: unknown part key {k:?}"
                        )));
                    }
                    let need = |k: &str| {
                        d.get_item(k)?.ok_or_else(|| {
                            PyValueError::new_err(format!("readout_rows term {i}: missing {k:?}"))
                        })
                    };
                    let name: String = need("decayed_mean")?.extract()?;
                    let bad =
                        |e: String| PyValueError::new_err(format!("readout_rows term {i}: {e}"));
                    let origins = match (d.get_item("origins")?, d.get_item("origin_weight")?) {
                        (None, None) => None,
                        (Some(_), Some(_)) => {
                            return Err(bad("both origins and origin_weight".into()))
                        }
                        (Some(o), None) => {
                            let names: Vec<String> = o.extract()?;
                            let names: Vec<&str> = names.iter().map(String::as_str).collect();
                            Some(OriginWeights::only(&names).map_err(bad)?)
                        }
                        (None, Some(o)) => {
                            let w: std::collections::BTreeMap<String, f64> = o.extract()?;
                            let w: Vec<(&str, f64)> =
                                w.iter().map(|(k, &x)| (k.as_str(), x)).collect();
                            Some(OriginWeights::weighted(&w).map_err(bad)?)
                        }
                    };
                    Ok(RowPart::DecayedMean {
                        table: table_of(&name)?,
                        min_offset: need("min_offset")?.extract()?,
                        decays: need("decays")?.extract()?,
                        origins,
                    })
                } else {
                    let (name, offset): (String, usize) = p.extract()?;
                    Ok(RowPart::Lookup {
                        table: table_of(&name)?,
                        offset,
                    })
                }
            })
            .collect::<PyResult<Vec<_>>>()?;
        // engine requirement 34: a term reaching only the outcomes not yet in the story
        let target = match t.get_item("target_filter")? {
            None => Targets::default(),
            Some(f) => {
                // a name, or a list of names ANDed
                let v = match f.extract::<String>() {
                    Ok(n) => serde_json::json!(n),
                    Err(_) => serde_json::json!(f.extract::<Vec<String>>()?),
                };
                Targets::of_json(&v)
                    .map_err(|e| PyValueError::new_err(format!("readout_rows term {i}: {e}")))?
            }
        };
        // the recency brake: the term adds nothing at the last k pushed ids
        let exclude_recent = match t.get_item("exclude_recent")? {
            None => 0,
            Some(k) => match k.extract::<usize>()? {
                0 => {
                    return Err(PyValueError::new_err(format!(
                        "readout_rows term {i}: exclude_recent must be a positive count"
                    )))
                }
                k => k,
            },
        };
        terms.push(RowTerm {
            parts,
            w: slice2(&w, "w")?.to_vec(),
            target,
            exclude_recent,
        });
    }
    ReadoutRows::new(before, tables, terms, v1).map_err(err)
}
