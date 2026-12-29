//! Bindings for the static word-embedding fit (`qlm_block::fit::embed`): `embed_ppmi` (the PPMI matrix, as CSR
//! parts) and `embed_svd` (its `U · √S` embedding under a declared budget). Every budget is the caller's; nothing
//! has a default.

use crate::args::err;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::prelude::*;
use qlm_block::fit::embed::{embedding, ppmi, PpmiSpec};
use qlm_block::fit::factorise::{Csr, SvdBudget};

type CsrParts<'py> = (
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray1<f64>>,
    (usize, usize),
);

/// The PPMI matrix of `sentences` (lists of word ids below `v`) with context `offsets` and smoothing `alpha`:
/// `(indptr, indices, data, (rows, cols))`, scipy's CSR layout with each row's columns increasing.
#[pyfunction]
#[pyo3(signature = (sentences, v, offsets, alpha))]
pub fn embed_ppmi<'py>(
    py: Python<'py>,
    sentences: Vec<Vec<usize>>,
    v: usize,
    offsets: Vec<i64>,
    alpha: f64,
) -> PyResult<CsrParts<'py>> {
    let p = ppmi(&sentences, v, &PpmiSpec { offsets, alpha }).map_err(err)?;
    let as_u64 = |x: &[usize]| x.iter().map(|&i| i as u64).collect::<Vec<u64>>();
    Ok((
        as_u64(p.indptr()).into_pyarray(py),
        as_u64(p.indices()).into_pyarray(py),
        p.data().to_vec().into_pyarray(py),
        (p.rows(), p.cols()),
    ))
}

/// The `rows × dims` embedding `U · √S` of the CSR matrix `(indptr, indices, data, (rows, cols))` by the
/// deterministic truncated SVD with the declared budget (oversample, power_iters, seed, max_sweeps).
#[pyfunction]
#[pyo3(signature = (indptr, indices, data, shape, dims, oversample, power_iters, seed, max_sweeps))]
#[allow(clippy::too_many_arguments)]
pub fn embed_svd<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, u64>,
    indices: PyReadonlyArray1<'py, u64>,
    data: PyReadonlyArray1<'py, f64>,
    shape: (usize, usize),
    dims: usize,
    oversample: usize,
    power_iters: usize,
    seed: u64,
    max_sweeps: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    // checked: a u64 offset or index that a usize cannot hold is refused, never truncated
    let us = |a: &PyReadonlyArray1<'py, u64>, what: &str| {
        (a.as_array().iter())
            .map(|&x| {
                usize::try_from(x).map_err(|_| err(format!("{what} {x} does not fit a usize")))
            })
            .collect::<PyResult<Vec<_>>>()
    };
    let p = Csr::new(
        shape.0,
        shape.1,
        us(&indptr, "indptr")?,
        us(&indices, "indices")?,
        data.as_array().to_vec(),
    )
    .map_err(err)?;
    let budget = SvdBudget {
        oversample,
        power_iters,
        seed,
        max_sweeps,
    };
    let e = embedding(&p, dims, &budget).map_err(err)?;
    let arr = numpy::ndarray::Array2::from_shape_vec((e.rows(), e.cols()), e.data().to_vec())
        .map_err(err)?;
    Ok(arr.into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(embed_ppmi, m)?)?;
    m.add_function(wrap_pyfunction!(embed_svd, m)?)?;
    Ok(())
}
