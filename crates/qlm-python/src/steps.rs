//! The block's computational steps, one call each, on a loaded `BlockModel` (the engine is the
//! only implementation; the `qlm` Python package composes these into the forward pass):
//! `tokenize`, `pull`, `softmax`, `address_vectors`, `band`, `content_scores`, `distance_scores`,
//! `query_distance_scores`, `weigh`, `read`, `logits`, `nearest`, and `explain` (the engine's
//! account of one prediction, optionally under an intervened route).

use crate::args::err;
use crate::block::PyBlockModel;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use qlm_block as b;

fn vec1(a: &PyReadonlyArray1<'_, f64>, what: &str) -> PyResult<Vec<f64>> {
    let v = a
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{what} must be contiguous")))?;
    if v.iter().any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err(format!("{what} must be finite")));
    }
    Ok(v.to_vec())
}

fn need_len(v: &[f64], n: usize, what: &str) -> PyResult<()> {
    if v.len() != n {
        return Err(PyValueError::new_err(format!(
            "{what} has {} entries, not {n}",
            v.len()
        )));
    }
    Ok(())
}

/// The tokens of `text` under `segmentation` (a `segmentation` section's JSON), or ts_prep's tokenizer (`text/1`, the
/// segmentation of every checkpoint without the section): lowercase words, numbers and single other characters. A
/// checkpoint's own segmentation is `Model.words`.
#[pyfunction]
#[pyo3(signature = (text, segmentation=None))]
fn tokenize(
    py: Python<'_>,
    text: &str,
    segmentation: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<String>> {
    Ok(match segmentation {
        Some(d) => {
            let s = crate::text::segmentation_of(py, d)?;
            qlm_format::text::tokenize_with(&s.segmentation, text)
        }
        None => qlm_format::text::tokenize(text),
    })
}

/// Download (or re-verify) published checkpoint `name` into `dir`; returns (path, checkpoint
/// id, licence, attribution). The registry is the published one unless given.
#[pyfunction]
#[pyo3(signature = (name, dir, registry=None))]
fn pull(
    name: &str,
    dir: &str,
    registry: Option<&str>,
) -> PyResult<(String, String, String, String)> {
    let reg = registry.unwrap_or(qlm_format::pull::REGISTRY);
    let (p, e) = qlm_format::pull::pull(name, std::path::Path::new(dir), reg).map_err(err)?;
    Ok((
        p.display().to_string(),
        e.checkpoint_id,
        e.licence,
        e.attribution,
    ))
}

/// exp(z - logsumexp(z)).
#[pyfunction]
fn softmax<'py>(
    py: Python<'py>,
    z: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(b::softmax(&vec1(&z, "z")?).into_pyarray(py))
}

/// The addressing vectors (queries and keys), one row per token: tokens x q1.
#[pyfunction]
fn address_vectors<'py>(
    py: Python<'py>,
    model: &PyBlockModel,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a = &model.inner.address;
    numpy::ndarray::Array2::from_shape_vec((a.eq1.len() / a.q1, a.q1), a.eq1.clone())
        .map(|x| x.into_pyarray(py))
        .map_err(err)
}

/// The input embedding of a token (the current word's block of the state).
#[pyfunction]
fn embedding<'py>(
    py: Python<'py>,
    model: &PyBlockModel,
    token: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if token >= model.inner.embed.rows() {
        return Err(PyValueError::new_err("token out of range"));
    }
    Ok(model.inner.embed.row(token).into_pyarray(py))
}

/// The distance band of `dist` (the number of words between the current word and the earlier word, plus one).
#[pyfunction]
fn band(model: &PyBlockModel, dist: usize) -> usize {
    model.inner.address.band(dist)
}

/// Content scores `q M k` for a query q (q1) and keys (rows x q1).
#[pyfunction]
fn content_scores<'py>(
    py: Python<'py>,
    model: &PyBlockModel,
    q: PyReadonlyArray1<'_, f64>,
    keys: numpy::PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let m = &model.inner;
    let q = vec1(&q, "q")?;
    need_len(&q, m.address.q1, "q")?;
    let k = keys.as_array();
    if k.ncols() != m.address.q1 {
        return Err(PyValueError::new_err(format!(
            "keys need {} columns",
            m.address.q1
        )));
    }
    let out: Vec<f64> = k
        .rows()
        .into_iter()
        .map(|row| m.relevance.content(&q, &row.to_vec()))
        .collect();
    Ok(out.into_pyarray(py))
}

/// Distance scores for earlier words at these distances (independent of the query).
#[pyfunction]
fn distance_scores<'py>(
    py: Python<'py>,
    model: &PyBlockModel,
    distances: Vec<usize>,
) -> Bound<'py, PyArray1<f64>> {
    let m = &model.inner;
    let out: Vec<f64> = distances
        .iter()
        .map(|&d| m.relevance.distance(m.address.band(d), m.address.q1))
        .collect();
    out.into_pyarray(py)
}

/// Query-dependent distance scores `q . qb[band]` (without qb's constant column).
#[pyfunction]
fn query_distance_scores<'py>(
    py: Python<'py>,
    model: &PyBlockModel,
    q: PyReadonlyArray1<'_, f64>,
    distances: Vec<usize>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let m = &model.inner;
    let q = vec1(&q, "q")?;
    need_len(&q, m.address.q1, "q")?;
    let out: Vec<f64> = distances
        .iter()
        .map(|&d| m.relevance.by_query(&q, m.address.band(d)))
        .collect();
    Ok(out.into_pyarray(py))
}

/// The checkpoint's attention rule applied to candidate scores: one weight per candidate (zero
/// where the rule does not keep it).
#[pyfunction]
fn weigh<'py>(
    py: Python<'py>,
    model: &PyBlockModel,
    scores: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s = vec1(&scores, "scores")?;
    let mut w = vec![0.0; s.len()];
    for (j, x) in model.inner.attention.weigh(&s) {
        w[j] = x;
    }
    Ok(w.into_pyarray(py))
}

/// The read Σ weight · value(token) for tokens and their weights.
#[pyfunction]
fn read<'py>(
    py: Python<'py>,
    model: &PyBlockModel,
    tokens: Vec<usize>,
    weights: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let m = &model.inner;
    let w = vec1(&weights, "weights")?;
    need_len(&w, tokens.len(), "weights")?;
    if tokens.iter().any(|&t| t >= m.value_table().rows()) {
        return Err(PyValueError::new_err("a token is out of range"));
    }
    let route: b::Route = w
        .iter()
        .enumerate()
        .map(|(node, &weight)| b::Slot { node, weight })
        .collect();
    Ok(b::read::read(m.value_table(), &tokens, &route).into_pyarray(py))
}

/// The readout's logits for one state (its width is the model's state width).
#[pyfunction]
fn logits<'py>(
    py: Python<'py>,
    model: &PyBlockModel,
    state: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let m = &model.inner;
    let x = vec1(&state, "state")?;
    need_len(&x, m.width(), "state")?;
    Ok(m.readout.logits(&x, 1).into_pyarray(py))
}

/// The `k` words whose values are closest to `v` by cosine: [(token, cosine)].
#[pyfunction]
fn nearest(
    model: &PyBlockModel,
    v: PyReadonlyArray1<'_, f64>,
    k: usize,
) -> PyResult<Vec<(usize, f64)>> {
    let v = vec1(&v, "v")?;
    need_len(&v, model.inner.value_table().d(), "v")?;
    Ok(model.inner.nearest_values(&v, k))
}

/// The engine's account of the prediction after `prefix` (token ids): per earlier word its
/// content, distance and by-query scores, score and weight; the current word's vector, the
/// read, role columns, and logits with and without the read. `route` ([(position, weight)],
/// positions 0-based) replaces the engine's route (an intervention).
#[pyfunction]
#[pyo3(signature = (model, prefix, route=None))]
fn explain<'py>(
    py: Python<'py>,
    model: &PyBlockModel,
    prefix: Vec<usize>,
    route: Option<Vec<(usize, f64)>>,
) -> PyResult<Bound<'py, PyDict>> {
    let m = &model.inner;
    if prefix.iter().any(|&t| t >= m.v) {
        return Err(PyValueError::new_err(
            "prefix tokens must be words (below END)",
        ));
    }
    let e = match &route {
        None => m.explain(&prefix),
        Some(r) => m.explain_with_route(
            &prefix,
            &r.iter()
                .map(|&(node, weight)| b::Slot { node, weight })
                .collect(),
        ),
    }
    .map_err(err)?;
    let o = PyDict::new(py);
    let c = &e.candidates;
    o.set_item("positions", c.iter().map(|x| x.node).collect::<Vec<_>>())?;
    o.set_item("tokens", c.iter().map(|x| x.token).collect::<Vec<_>>())?;
    o.set_item("distances", c.iter().map(|x| x.dist).collect::<Vec<_>>())?;
    o.set_item(
        "content",
        c.iter()
            .map(|x| x.content)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    o.set_item(
        "distance",
        c.iter()
            .map(|x| x.distance)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    o.set_item(
        "by_query",
        c.iter()
            .map(|x| x.by_query)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    o.set_item(
        "scores",
        c.iter()
            .map(|x| x.score)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    o.set_item(
        "weights",
        c.iter()
            .map(|x| x.weight)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    o.set_item("query", e.query)?;
    o.set_item("current", e.current.clone().into_pyarray(py))?;
    o.set_item("read", e.read.clone().into_pyarray(py))?;
    o.set_item("roles", e.roles.clone().into_pyarray(py))?;
    o.set_item(
        "roles_without_read",
        e.roles_without_read.clone().into_pyarray(py),
    )?;
    o.set_item("logits", e.logits.clone().into_pyarray(py))?;
    o.set_item(
        "logits_without_read",
        e.logits_without_read.clone().into_pyarray(py),
    )?;
    o.set_item("entropy_bits", e.entropy_bits)?;
    o.set_item("effective_reads", e.effective_reads)?;
    Ok(o)
}

/// Each word's logit after `prefix`, split by where it comes from: {"current", "read", "bias",
/// and for role blocks "roles" (one value per block, in state order)}; the parts sum to the logit.
/// `route` as in `explain`.
#[pyfunction]
#[pyo3(signature = (model, prefix, tokens, route=None))]
fn logit_parts<'py>(
    py: Python<'py>,
    model: &PyBlockModel,
    prefix: Vec<usize>,
    tokens: Vec<usize>,
    route: Option<Vec<(usize, f64)>>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let m = &model.inner;
    if prefix.iter().chain(&tokens).any(|&t| t >= m.v1()) {
        return Err(PyValueError::new_err("token out of range"));
    }
    let e = match &route {
        None => m.explain(&prefix),
        Some(r) => m.explain_with_route(
            &prefix,
            &r.iter()
                .map(|&(node, weight)| b::Slot { node, weight })
                .collect(),
        ),
    }
    .map_err(err)?;
    tokens
        .iter()
        .map(|&c| {
            let [cur, rd, bias] = e.contributions(m, c);
            let o = PyDict::new(py);
            o.set_item("current", cur)?;
            o.set_item("read", rd)?;
            o.set_item("bias", bias)?;
            o.set_item("roles", e.role_contributions(m, c))?;
            o.set_item("logit", e.logits[c])?;
            Ok(o)
        })
        .collect()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    for f in [
        wrap_pyfunction!(tokenize, m)?,
        wrap_pyfunction!(pull, m)?,
        wrap_pyfunction!(softmax, m)?,
        wrap_pyfunction!(address_vectors, m)?,
        wrap_pyfunction!(band, m)?,
        wrap_pyfunction!(embedding, m)?,
        wrap_pyfunction!(content_scores, m)?,
        wrap_pyfunction!(distance_scores, m)?,
        wrap_pyfunction!(query_distance_scores, m)?,
        wrap_pyfunction!(weigh, m)?,
        wrap_pyfunction!(read, m)?,
        wrap_pyfunction!(logits, m)?,
        wrap_pyfunction!(nearest, m)?,
        wrap_pyfunction!(explain, m)?,
        wrap_pyfunction!(logit_parts, m)?,
    ] {
        m.add_function(f)?;
    }
    Ok(())
}
