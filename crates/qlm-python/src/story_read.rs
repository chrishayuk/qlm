//! Bindings for the story read (qlm_block::story::StoryRead, qlm_block::fit::story_read):
//! `StoryRead` (cross-sentence attention: reads over a corpus and their credit),
//! `StoryCandidates` (a corpus's candidates, computed once), `BlockModel.with_story_read` and
//! `BlockModel.first_pass_states`.

use crate::args::{err, slice2};
use crate::block::PyBlockModel;
use crate::heads::arr;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use qlm_block as b;

/// Per sentence of a corpus (sentences in order, one story id each, a story's sentences
/// consecutive), the words its positions read: those below `end` of the preceding `window`
/// sentences of its story.
#[pyclass(name = "StoryCandidates", module = "qlm")]
pub struct PyStoryCandidates {
    inner: b::StoryCandidates,
}

#[pymethods]
impl PyStoryCandidates {
    #[new]
    fn new(
        seqs: Vec<Vec<usize>>,
        stories: Vec<usize>,
        window: usize,
        end: usize,
    ) -> PyResult<Self> {
        Ok(PyStoryCandidates {
            inner: b::StoryCandidates::of(&seqs, &stories, window, end).map_err(err)?,
        })
    }
    #[getter]
    fn positions(&self) -> usize {
        self.inner.positions()
    }
    #[getter]
    fn sentences(&self) -> usize {
        self.inner.sentences()
    }
    #[getter]
    fn candidates(&self) -> usize {
        self.inner.candidates()
    }
}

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

    /// Every position's story read (positions x d) from first-pass states (positions x din,
    /// BlockModel.first_pass_states) and the corpus's candidates; `model` gives the embedding.
    fn reads<'py>(
        &self,
        py: Python<'py>,
        model: PyRef<'py, PyBlockModel>,
        first: PyReadonlyArray2<'_, f64>,
        candidates: PyRef<'py, PyStoryCandidates>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (m, c) = (model.inner.clone(), &candidates.inner);
        let f = slice2(&first, "first-pass states")?;
        let out = py
            .detach(|| self.inner.reads(&m.embed, f, c))
            .map_err(err)?;
        arr(py, out, c.positions(), self.inner.parts().d)
    }

    /// Whether the read has distance parts.
    #[getter]
    fn distance_aware(&self) -> bool {
        self.inner.parts().distance.is_some()
    }

    /// Credit {"values", "q", "k"} from read credit g (positions x d); for a distance-aware read
    /// also {"value_maps" (window x d x d), "query_bias" (din x window), "bias" (window)}.
    fn grads<'py>(
        &self,
        py: Python<'py>,
        model: PyRef<'py, PyBlockModel>,
        first: PyReadonlyArray2<'_, f64>,
        candidates: PyRef<'py, PyStoryCandidates>,
        g: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (m, c) = (model.inner.clone(), &candidates.inner);
        let f = slice2(&first, "first-pass states")?;
        let gd = slice2(&g, "the read credit")?;
        let r = py
            .detach(|| self.inner.grads(&m.embed, f, c, gd))
            .map_err(err)?;
        let p = self.inner.parts();
        let out = PyDict::new(py);
        out.set_item("values", arr(py, r.values, self.inner.rows(), p.d)?)?;
        out.set_item("q", arr(py, r.q, p.din, p.rank)?)?;
        out.set_item("k", arr(py, r.k, p.d, p.rank)?)?;
        if let Some(dg) = r.distance {
            let m = numpy::ndarray::Array3::from_shape_vec((p.window, p.d, p.d), dg.value_maps)
                .map_err(err)?;
            out.set_item("value_maps", m.into_pyarray(py))?;
            out.set_item("query_bias", arr(py, dg.query_bias, p.din, p.window)?)?;
            out.set_item("bias", dg.bias.into_pyarray(py))?;
        }
        Ok(out)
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

/// Every position's first-pass state (positions x first-pass width).
pub(crate) fn first_pass_states<'py>(
    py: Python<'py>,
    m: &b::Model,
    seqs: Vec<Vec<usize>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let n: usize = seqs.iter().map(Vec::len).sum();
    let out = py
        .detach(|| m.first_pass_states(&seqs))
        .map_err(PyValueError::new_err)?;
    arr(py, out, n, m.first_pass_width())
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStoryCandidates>()?;
    m.add_class::<PyStoryRead>()
}
