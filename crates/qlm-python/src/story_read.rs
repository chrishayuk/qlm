//! Bindings for the story read (qlm_block::story::StoryRead): `StoryRead` (cross-sentence attention) and
//! `BlockModel.with_story_read`.

use crate::args::{err, slice2};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_block as b;

/// A story read: positions read the words of the story's last `window` sentences with weights
/// softmax((s1 Q) . (e(w) K)) and values VP[w]. values: rows x d (the embedding's shape);
/// q: first-pass width x rank; k: d x rank. Zero q and k read uniformly.
/// Distance parts (optional; any given makes the read distance-aware, the others default to
/// zero; index d - 1 holds distance d, 1 = the previous sentence): value_maps M (window x d x d,
/// the value is VP[w] (I + M_d)), query_bias U (first-pass width x window) and bias beta
/// (window), which add s1 . U[:, d] + beta[d] to the scores.
#[pyclass(name = "StoryRead", module = "qlm", skip_from_py_object)]
#[derive(Clone)]
pub struct PyStoryRead {
    pub(crate) inner: b::StoryRead,
}

#[pymethods]
impl PyStoryRead {
    #[new]
    #[pyo3(signature = (values, q, k, window=1, value_maps=None, query_bias=None, bias=None))]
    fn new(
        values: PyReadonlyArray2<'_, f64>,
        q: PyReadonlyArray2<'_, f64>,
        k: PyReadonlyArray2<'_, f64>,
        window: usize,
        value_maps: Option<PyReadonlyArray3<'_, f64>>,
        query_bias: Option<PyReadonlyArray2<'_, f64>>,
        bias: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<Self> {
        let (_, d) = values.as_array().dim();
        let (din, rank) = q.as_array().dim();
        if k.as_array().dim() != (d, rank) {
            return Err(PyValueError::new_err(
                "values are rows x d, q is din x rank and k is d x rank",
            ));
        }
        let distance = if value_maps.is_some() || query_bias.is_some() || bias.is_some() {
            let mut dp = b::DistanceParts::zeros(window, d, din);
            if let Some(m) = &value_maps {
                if m.as_array().dim() != (window, d, d) {
                    return Err(PyValueError::new_err("value_maps is window x d x d"));
                }
                dp.value_maps = m.as_array().iter().copied().collect();
            }
            if let Some(u) = &query_bias {
                if u.as_array().dim() != (din, window) {
                    return Err(PyValueError::new_err("query_bias is din x window"));
                }
                dp.query_bias = u.as_array().iter().copied().collect();
            }
            if let Some(be) = &bias {
                dp.bias = be.as_array().to_vec();
            }
            Some(dp)
        } else {
            None
        };
        let inner = b::StoryRead::new(b::StoryReadParts {
            window,
            d,
            din,
            rank,
            values: slice2(&values, "values")?.to_vec(),
            q: slice2(&q, "q")?.to_vec(),
            k: slice2(&k, "k")?.to_vec(),
            distance,
        })
        .map_err(err)?;
        Ok(PyStoryRead { inner })
    }

    #[getter]
    fn window(&self) -> usize {
        self.inner.window()
    }

    /// Whether the read has distance parts.
    #[getter]
    fn distance_aware(&self) -> bool {
        self.inner.parts().distance.is_some()
    }
}

/// The model with a story read, or without one (None).
pub(crate) fn with_story_read(
    m: &b::Model,
    read: Option<PyRef<'_, PyStoryRead>>,
) -> PyResult<b::Model> {
    m.clone()
        .with_story_read(read.map(|r| r.inner.clone()))
        .map_err(PyValueError::new_err)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStoryRead>()
}
