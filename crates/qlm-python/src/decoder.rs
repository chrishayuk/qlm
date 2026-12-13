//! Bindings for the signed decoder (`qlm_wgraph::decoder`): `Decoder`.

use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use qlm_wgraph::decoder as qd;

type FeatTuple<'py> = (
    f64,
    i64,
    i64,
    Option<PyReadonlyArray1<'py, f64>>,
    Option<PyReadonlyArray1<'py, f64>>,
    Option<PyReadonlyArray1<'py, i64>>,
    Option<PyReadonlyArray1<'py, f64>>,
);

fn to_feature(t: FeatTuple<'_>) -> qd::Feature {
    let (cst, base, map, table, dense, oi, ov) = t;
    let mut overrides: Vec<(u32, f64)> = match (oi, ov) {
        (Some(i), Some(v)) => i
            .as_array()
            .iter()
            .zip(v.as_array().iter())
            .map(|(&a, &b)| (a as u32, b))
            .collect(),
        _ => Vec::new(),
    };
    overrides.sort_by_key(|o| o.0);
    qd::Feature {
        cst,
        base: (base >= 0).then_some(base as u32),
        map: (map >= 0).then_some(map as u32),
        table: table.map(|t| t.as_array().to_vec()).unwrap_or_default(),
        dense: dense.map(|d| d.as_array().to_vec()),
        overrides,
    }
}

/// A signed log-linear decoder over structured evidence features (qlm_wgraph::decoder).
///
/// A feature is (cst, base_id, map_id, table, dense, override_tokens, override_values); use -1
/// and None for absent parts. Its value for token y is dense[y] if given, else the override if
/// y has one, else cst + base[y] + table[map[y]].
#[pyclass(name = "Decoder", module = "qlm", unsendable)]
struct PyDecoder {
    inner: qd::Dataset,
}

#[pymethods]
impl PyDecoder {
    #[new]
    fn new(v1: usize) -> Self {
        PyDecoder {
            inner: qd::Dataset {
                v1,
                reg: qd::Registry::default(),
                positions: Vec::new(),
            },
        }
    }

    fn register_base(&mut self, v: PyReadonlyArray1<'_, f64>) -> usize {
        self.inner.reg.bases.push(v.as_array().to_vec());
        self.inner.reg.bases.len() - 1
    }

    fn register_map(&mut self, m: PyReadonlyArray1<'_, i64>) -> usize {
        self.inner
            .reg
            .maps
            .push(m.as_array().iter().map(|&x| x as u32).collect());
        self.inner.reg.maps.len() - 1
    }

    fn add_position(&mut self, y: usize, bucket: usize, feats: Vec<FeatTuple<'_>>) {
        let feats = feats.into_iter().map(to_feature).collect();
        self.inner.positions.push(qd::Position {
            feats,
            y: y as u32,
            bucket,
        });
    }

    /// (positions, log-likelihood (natural), gradient, Hessian) for weights w, over one bucket or all.
    #[pyo3(signature = (w, bucket=None, chunk=64))]
    fn stats<'py>(
        &self,
        py: Python<'py>,
        w: Vec<f64>,
        bucket: Option<usize>,
        chunk: usize,
    ) -> PyResult<(
        usize,
        f64,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray2<f64>>,
    )> {
        let d = &self.inner;
        d.check_width(w.len(), bucket)
            .map_err(PyValueError::new_err)?;
        let st = py.detach(|| d.stats(&w, bucket, chunk));
        let j = w.len();
        let h = numpy::ndarray::Array2::from_shape_vec((j, j), st.hess)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((st.n, st.ll, st.grad.into_pyarray(py), h.into_pyarray(py)))
    }

    /// Fit one bucket by damped Newton from w0; returns (weights, iteration log as dicts).
    #[pyo3(signature = (bucket, w0, max_iters=25, tol=1e-7, grad_tol=0.0, l2=0.0, chunk=64, nonneg=false, kkt_tol=1e-6))]
    #[allow(clippy::too_many_arguments)]
    fn fit_bucket<'py>(
        &self,
        py: Python<'py>,
        bucket: usize,
        w0: Vec<f64>,
        max_iters: usize,
        tol: f64,
        grad_tol: f64,
        l2: f64,
        chunk: usize,
        nonneg: bool,
        kkt_tol: f64,
    ) -> PyResult<(Vec<f64>, Vec<Bound<'py, PyDict>>)> {
        let d = &self.inner;
        d.check_width(w0.len(), Some(bucket))
            .map_err(PyValueError::new_err)?;
        let opt = qd::FitOptions {
            max_iters,
            tol,
            grad_tol,
            l2,
            chunk,
            nonneg,
            kkt_tol,
        };
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let (w, log) = py.detach(|| d.fit_bucket(bucket, &w0, &opt, &cancel, |_| {}));
        let mut out = Vec::new();
        for r in log {
            let dct = PyDict::new(py);
            dct.set_item("bucket", r.bucket)?;
            dct.set_item("iteration", r.iteration)?;
            dct.set_item("ll_per_position", r.ll_per_position)?;
            dct.set_item("grad_norm", r.grad_norm)?;
            dct.set_item("kkt", r.kkt)?;
            dct.set_item("step", r.step)?;
            out.push(dct);
        }
        Ok((w, out))
    }

    /// The next-token distribution for one position's features under weights w.
    fn distribution<'py>(
        &self,
        py: Python<'py>,
        feats: Vec<FeatTuple<'_>>,
        w: Vec<f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        let f: Vec<qd::Feature> = feats.into_iter().map(to_feature).collect();
        qd::Dataset::distribution(&self.inner.reg, self.inner.v1, &f, &w).into_pyarray(py)
    }

    #[getter]
    fn positions(&self) -> usize {
        self.inner.positions.len()
    }

    #[getter]
    fn bytes(&self) -> usize {
        self.inner.bytes()
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDecoder>()?;
    Ok(())
}
