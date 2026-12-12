//! Streamed story features (`BlockModel.story_features`) and a story session's inspected
//! position (`StorySession.inspect`): `qlm_block::story_features`, `qlm_block::Inspection`.

use crate::args::err;
use numpy::{Element, IntoPyArray, PyArray1, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyIterator};
use qlm_block as b;
use rayon::prelude::*;
use std::sync::Arc;

/// Batches of story features: an iterator of dicts of arrays, stories whole and in order, at most
/// `max_rows` rows each. Created by `BlockModel.story_features`.
#[pyclass(name = "StoryFeatures", module = "qlm", unsendable)]
pub struct PyStoryFeatures {
    model: Arc<b::Model>,
    policy: b::Policy,
    stories: Py<PyIterator>,
    max_rows: usize,
    double: bool,
    pool: rayon::ThreadPool,
    /// A story taken from the iterator that did not fit the last batch.
    held: Option<Vec<usize>>,
    /// Stories already returned (the next batch's first story index).
    done: usize,
    /// An error met after stories that were good: raised once they have been returned.
    failed: Option<PyErr>,
    /// The stories have ended or failed: nothing more is taken.
    over: bool,
}

impl PyStoryFeatures {
    pub(crate) fn new(
        model: Arc<b::Model>,
        stories: &Bound<'_, PyAny>,
        max_rows: usize,
        threads: usize,
        dtype: &str,
        policy: b::Policy,
    ) -> PyResult<Self> {
        if max_rows == 0 || threads == 0 {
            return Err(PyValueError::new_err(
                "max_rows and threads must be positive",
            ));
        }
        if !model.arm.attention || matches!(policy, b::Policy::Explicit(_)) {
            return Err(PyValueError::new_err(
                "story features need a model with attention and a threshold or matched policy",
            ));
        }
        let double = match dtype {
            "float32" => false,
            "float64" => true,
            other => {
                return Err(PyValueError::new_err(format!(
                    "dtype {other:?}: float32 or float64"
                )))
            }
        };
        Ok(PyStoryFeatures {
            model,
            policy,
            stories: stories.try_iter()?.unbind(),
            max_rows,
            double,
            pool: (rayon::ThreadPoolBuilder::new().num_threads(threads).build()).map_err(err)?,
            held: None,
            done: 0,
            failed: None,
            over: false,
        })
    }

    /// The next stories that fit in one batch; empty at the end. A batch holds at most `max_rows`
    /// rows and as many stories (a story may be empty). An error ends the stream, after the good
    /// stories before it have been returned.
    fn take(&mut self, py: Python<'_>) -> PyResult<Vec<Vec<usize>>> {
        let (mut out, mut rows) = (Vec::new(), 0);
        while !self.over && out.len() < self.max_rows {
            match self.story(py, self.done + out.len()) {
                Ok(Some(s)) if rows + s.len() > self.max_rows => {
                    self.held = Some(s);
                    break;
                }
                Ok(Some(s)) => {
                    rows += s.len();
                    out.push(s);
                }
                Ok(None) => self.over = true,
                Err(e) => (self.over, self.failed) = (true, Some(e)),
            }
        }
        match self.failed.take() {
            Some(e) if out.is_empty() => Err(e),
            e => {
                self.failed = e;
                Ok(out)
            }
        }
    }

    /// The next story, checked; `index` is its place in the stream. `None`: there are no more.
    fn story(&mut self, py: Python<'_>, index: usize) -> PyResult<Option<Vec<usize>>> {
        if let Some(s) = self.held.take() {
            return Ok(Some(s));
        }
        let story: Vec<usize> = match self.stories.bind(py).clone().next() {
            None => return Ok(None),
            Some(s) => s?.extract()?,
        };
        let end = self.model.end();
        if let Some(t) = story.iter().find(|&&t| t > end) {
            return Err(PyValueError::new_err(format!(
                "story {index}: token {t} out of range (END is {end})"
            )));
        }
        if story.len() > self.max_rows {
            return Err(PyValueError::new_err(format!(
                "story {index} has {} rows, more than max_rows {}",
                story.len(),
                self.max_rows
            )));
        }
        Ok(Some(story))
    }
}

/// One story's rows of every array, in the order of the batch's float arrays, then its indices.
struct Rows<'a, T> {
    floats: Vec<&'a mut [T]>,
    ints: [&'a mut [i64]; 5],
}

fn split<'a, T>(all: &'a mut [T], width: usize, lens: &[usize]) -> Vec<&'a mut [T]> {
    let mut rest = all;
    (lens.iter())
        .map(|n| {
            let (a, b) = std::mem::take(&mut rest).split_at_mut(n * width);
            rest = b;
            a
        })
        .collect()
}

const INTS: [&str; 5] = ["token", "current", "story", "sentence", "position"];

fn batch<'py, T: Element + Copy + Default + Send>(
    py: Python<'py>,
    f: &PyStoryFeatures,
    stories: &[Vec<usize>],
    of: impl Fn(f64) -> T + Sync,
) -> PyResult<Bound<'py, PyDict>> {
    let m = &*f.model;
    let (dd, d) = (m.width(), m.d());
    let sources = m.read_sources();
    let block = m.interaction.is_some();
    let lens: Vec<usize> = stories.iter().map(Vec::len).collect();
    let n: usize = lens.iter().sum();
    // x, base, the interaction block's addition (if any), then one array per read
    let mut widths = vec![dd, dd];
    widths.extend(block.then_some(dd));
    widths.extend(sources.iter().map(|_| d));
    let mut floats: Vec<Vec<T>> = widths.iter().map(|w| vec![T::default(); n * w]).collect();
    let mut ints: [Vec<i64>; 5] = std::array::from_fn(|_| vec![0; n]);
    let mut rows: Vec<Rows<'_, T>> = (lens.iter())
        .map(|_| Rows {
            floats: Vec::with_capacity(widths.len()),
            ints: Default::default(),
        })
        .collect();
    for (a, &w) in floats.iter_mut().zip(&widths) {
        (rows.iter_mut().zip(split(a, w, &lens))).for_each(|(r, s)| r.floats.push(s));
    }
    for (k, a) in ints.iter_mut().enumerate() {
        (rows.iter_mut().zip(split(a, 1, &lens))).for_each(|(r, s)| r.ints[k] = s);
    }
    let limits = b::StoryLimits {
        max_tokens: f.max_rows,
    };
    let (first, pool, policy) = (f.done, &f.pool, &f.policy);
    let put = |to: &mut [T], i: usize, from: &[f64]| {
        let w = from.len();
        (to[i * w..(i + 1) * w].iter_mut().zip(from)).for_each(|(a, &x)| *a = of(x));
    };
    py.detach(|| {
        pool.install(|| {
            rows.par_iter_mut()
                .zip(stories)
                .enumerate()
                .try_for_each(|(k, (out, toks))| {
                    b::story_features(m, toks, policy, limits, |r| {
                        let (i, p) = (r.index, r.reads);
                        put(out.floats[0], i, r.x);
                        put(out.floats[1], i, &p.base);
                        if block {
                            let o: Vec<f64> =
                                r.x.iter().zip(&p.combined).map(|(a, b)| a - b).collect();
                            put(out.floats[2], i, &o);
                        }
                        let at = 2 + usize::from(block);
                        for (a, q) in out.floats[at..].iter_mut().zip(&p.parts) {
                            put(a, i, &q.contribution);
                        }
                        let cur = match r.position {
                            0 => m.start(),
                            _ => toks[i - 1],
                        };
                        let v = [toks[i], cur, first + k, r.sentence, r.position];
                        (out.ints.iter_mut().zip(v)).for_each(|(a, x)| a[i] = x as i64);
                    })
                })
        })
    })
    .map_err(err)?;
    drop(rows);
    let out = PyDict::new(py);
    let reads = PyDict::new(py);
    let mut names = vec!["x".to_string(), "base".to_string()];
    names.extend(block.then(|| "interaction".to_string()));
    let states = names.len();
    names.extend(sources.iter().map(|s| s.to_string()));
    for (i, ((name, a), w)) in names.iter().zip(floats).zip(&widths).enumerate() {
        let a = a.into_pyarray(py).reshape([n, *w])?;
        if i < states { &out } else { &reads }.set_item(name, a)?;
    }
    out.set_item("reads", reads)?;
    for (name, a) in INTS.iter().zip(ints) {
        out.set_item(name, a.into_pyarray(py))?;
    }
    Ok(out)
}

#[pymethods]
impl PyStoryFeatures {
    fn __iter__(s: PyRef<'_, Self>) -> PyRef<'_, Self> {
        s
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let stories = self.take(py)?;
        if stories.is_empty() {
            return Ok(None);
        }
        let out = match self.double {
            true => batch(py, self, &stories, |x| x)?,
            false => batch(py, self, &stories, |x| x as f32)?,
        };
        self.done += stories.len();
        Ok(Some(out))
    }
}

fn floats<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyArray1<f64>> {
    v.to_vec().into_pyarray(py)
}

/// START's slot is -1 in Python.
fn index(i: usize) -> i64 {
    match i {
        b::START_NODE => -1,
        i => i as i64,
    }
}

/// A story session's next position as a dict (see `StorySession.inspect`).
pub(crate) fn inspected<'py>(
    py: Python<'py>,
    s: &b::StorySession<Arc<b::Model>>,
) -> PyResult<Bound<'py, PyDict>> {
    let i = s.inspect();
    let graph = s.token_graph_ref().map(b::TokenGraph::graph);
    let graph = graph.as_ref().map(|g| g.borrow());
    let out = PyDict::new(py);
    out.set_item("position", i.position)?;
    out.set_item("x", floats(py, &i.x))?;
    out.set_item("base", floats(py, &i.reads.base))?;
    out.set_item("combined", floats(py, &i.reads.combined))?;
    let addressing = PyDict::new(py);
    for a in &i.addressed {
        let (o, c) = (PyDict::new(py), &a.candidates);
        let ints = |f: &dyn Fn(&b::InspectedCandidate) -> i64| -> Vec<i64> {
            c.iter().map(f).collect::<Vec<i64>>()
        };
        o.set_item("index", ints(&|c| index(c.index)).into_pyarray(py))?;
        o.set_item("token", ints(&|c| c.token as i64).into_pyarray(py))?;
        let score: Vec<f64> = c.iter().map(|c| c.score).collect();
        o.set_item("score", score.into_pyarray(py))?;
        o.set_item("node", c.iter().map(|c| c.node).collect::<Vec<_>>())?;
        let mode = |c: &b::InspectedCandidate| {
            let p = graph.as_ref()?.provenance(c.node?)?;
            Some(crate::graph_state::mode_name(p.mode))
        };
        o.set_item("provenance", c.iter().map(mode).collect::<Vec<_>>())?;
        addressing.set_item(a.source.to_string(), o)?;
    }
    out.set_item("addressing", addressing)?;
    let reads = PyDict::new(py);
    for p in &i.reads.parts {
        let o = PyDict::new(py);
        o.set_item("addressed_by", p.source.addressed_by().to_string())?;
        let ix: Vec<i64> = p.route.iter().map(|s| index(s.node)).collect();
        o.set_item("index", ix.into_pyarray(py))?;
        let w: Vec<f64> = p.route.iter().map(|s| s.weight).collect();
        o.set_item("weight", w.into_pyarray(py))?;
        o.set_item("retrieved", floats(py, &p.retrieved))?;
        o.set_item("contribution", floats(py, &p.contribution))?;
        reads.set_item(p.source.to_string(), o)?;
    }
    out.set_item("reads", reads)?;
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStoryFeatures>()
}
