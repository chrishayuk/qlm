//! Bindings for the linear-softmax readout's objective and gradient (`qlm_block::readout::linear`): `linear_nll_grad`,
//! `linear_nll_grad_l2`, for checking the engine's fit against an independent reference; and its forward map for given
//! states: `linear_logits`, `linear_log_probs`.

use crate::args::{err, slice2};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_block::readout::linear;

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
                        let s = qlm_block::maths::logsumexp(row);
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
    Ok(())
}
