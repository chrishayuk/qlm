//! Bindings for the HMM of contextual roles (`qlm_block::hmm`): `Hmm`.

use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_block::hmm;

/// A discrete HMM of contextual roles (QLM-BLOCK-001 S1): pi (K), A (K x K), E (K x V1).
/// Same semantics as q-lm/v5/hmm.py; parity to 1e-12 relative (numpy sums in BLAS order).
#[pyclass(name = "Hmm", module = "qlm")]
struct PyHmm {
    inner: hmm::Hmm,
}

#[pymethods]
impl PyHmm {
    #[new]
    fn new(
        pi: PyReadonlyArray1<'_, f64>,
        a: PyReadonlyArray2<'_, f64>,
        e: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Self> {
        let (pi, a, e) = (pi.as_array(), a.as_array(), e.as_array());
        let (k, v1) = (e.shape()[0], e.shape()[1]);
        if pi.len() != k || a.shape() != [k, k] {
            return Err(PyValueError::new_err("shapes: pi (K), A (K, K), E (K, V1)"));
        }
        Ok(PyHmm {
            inner: hmm::Hmm::new(
                k,
                v1,
                pi.to_vec(),
                a.iter().copied().collect(),
                e.iter().copied().collect(),
            ),
        })
    }

    /// Role posteriors after each token (T x K) and each token's probability.
    fn forward<'py>(
        &self,
        py: Python<'py>,
        ids: Vec<usize>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<f64>)> {
        let f = self.inner.forward(&ids);
        let k = self.inner.k;
        let flat: Vec<f64> = f.posteriors.into_iter().flatten().collect();
        let arr = numpy::ndarray::Array2::from_shape_vec((ids.len(), k), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((arr.into_pyarray(py), f.probs))
    }

    /// P(next | sentence prefix) over all V1 tokens.
    fn full_dist<'py>(&self, py: Python<'py>, prefix: Vec<usize>) -> Bound<'py, PyArray1<f64>> {
        self.inner.full_dist(&prefix).into_pyarray(py)
    }

    fn log_likelihood(&self, py: Python<'_>, sents: Vec<Vec<usize>>) -> f64 {
        let h = &self.inner;
        py.detach(|| h.log_likelihood(&sents))
    }

    /// `iters` Baum-Welch iterations, parallel over sentence chunks; returns each iteration's
    /// training log-likelihood (natural log, before its update).
    #[pyo3(signature = (sents, iters, chunk=64))]
    fn baum_welch(
        &mut self,
        py: Python<'_>,
        sents: Vec<Vec<usize>>,
        iters: usize,
        chunk: usize,
    ) -> Vec<f64> {
        let h = &mut self.inner;
        py.detach(|| {
            (0..iters)
                .map(|_| h.baum_welch_step(&sents, chunk))
                .collect()
        })
    }

    #[getter]
    fn pi<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.pi.clone().into_pyarray(py)
    }
    #[getter]
    fn a<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let k = self.inner.k;
        Ok(
            numpy::ndarray::Array2::from_shape_vec((k, k), self.inner.a.clone())
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
        )
    }
    #[getter]
    fn e<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (k, v1) = (self.inner.k, self.inner.v1);
        Ok(
            numpy::ndarray::Array2::from_shape_vec((k, v1), self.inner.e.clone())
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
        )
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHmm>()?;
    Ok(())
}
