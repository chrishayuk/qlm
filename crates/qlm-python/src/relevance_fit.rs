//! Bindings for the least-squares relevance fit (`qlm_block::fit::relevance`): `relevance_inputs` (ein and eq1 from an
//! embedding), `relevance_baseline_map` (A) and `relevance_fit` (M and the band biases). Every setting is the caller's.

use crate::args::err;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;
use qlm_block::fit::relevance::{baseline_map, inputs, relevance, InputSpec, Inputs};
use qlm_wgraph::linalg::Matrix;

fn matrix(a: &PyReadonlyArray2<'_, f64>) -> PyResult<Matrix> {
    let v = a.as_array();
    let (r, c) = v.dim();
    Matrix::new(r, c, v.iter().copied().collect()).map_err(|e| err(format!("{e:?}")))
}

fn array<'py>(py: Python<'py>, m: &Matrix) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a = numpy::ndarray::Array2::from_shape_vec((m.rows(), m.cols()), m.data().to_vec())
        .map_err(err)?;
    Ok(a.into_pyarray(py))
}

fn tables(ein: &PyReadonlyArray2<'_, f64>, eq1: &PyReadonlyArray2<'_, f64>) -> PyResult<Inputs> {
    Ok(Inputs {
        ein: matrix(ein)?,
        eq1: matrix(eq1)?,
    })
}

/// `(ein, eq1)` from the embedding `e` (V x d) and the sentences' first words: ein (V + 2) x d (rows normalised
/// with floor `norm_floor`, then END zeros, then START), eq1 (V + 2) x (dq + 1).
#[pyfunction]
#[pyo3(signature = (e, sentences, dq, norm_floor))]
pub fn relevance_inputs<'py>(
    py: Python<'py>,
    e: PyReadonlyArray2<'py, f64>,
    sentences: Vec<Vec<usize>>,
    dq: usize,
    norm_floor: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let e = matrix(&e)?;
    let inp = py
        .detach(|| inputs(&e, &sentences, InputSpec { dq, norm_floor }))
        .map_err(err)?;
    Ok((array(py, &inp.ein)?, array(py, &inp.eq1)?))
}

/// The baseline map A ((d + 1) x d): the ridge regression of ein(next) on [ein(cur); 1], ridge
/// `ridge_scale * trace / (d + 1)`.
#[pyfunction]
#[pyo3(signature = (ein, eq1, sentences, ridge_scale))]
pub fn relevance_baseline_map<'py>(
    py: Python<'py>,
    ein: PyReadonlyArray2<'py, f64>,
    eq1: PyReadonlyArray2<'py, f64>,
    sentences: Vec<Vec<usize>>,
    ridge_scale: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let inp = tables(&ein, &eq1)?;
    let a = py
        .detach(|| baseline_map(&inp, &sentences, ridge_scale))
        .map_err(err)?;
    array(py, &a)
}

/// `(m, bb)`: M ((dq + 1) x (dq + 1)) and the 4 band biases, by ridge least squares over every (node, earlier node)
/// pair, with `bands` the three distance thresholds and ridge `ridge_scale * trace / P`.
#[pyfunction]
#[pyo3(signature = (ein, eq1, a, sentences, bands, ridge_scale))]
pub fn relevance_fit<'py>(
    py: Python<'py>,
    ein: PyReadonlyArray2<'py, f64>,
    eq1: PyReadonlyArray2<'py, f64>,
    a: PyReadonlyArray2<'py, f64>,
    sentences: Vec<Vec<usize>>,
    bands: [usize; 3],
    ridge_scale: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>)> {
    let inp = tables(&ein, &eq1)?;
    let a = matrix(&a)?;
    let r = py
        .detach(|| relevance(&inp, &a, &sentences, bands, ridge_scale))
        .map_err(err)?;
    Ok((array(py, &r.m)?, r.bb.to_vec().into_pyarray(py)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(relevance_inputs, m)?)?;
    m.add_function(wrap_pyfunction!(relevance_baseline_map, m)?)?;
    m.add_function(wrap_pyfunction!(relevance_fit, m)?)?;
    Ok(())
}
