//! Python bindings for the general dense combination ([`qlm_wgraph::Combination`]).

use crate::graph::PyGraph;
use crate::graph_dense::{matrix, vector};
use crate::graph_state::{kind as node_kind, provenance, state_err};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_wgraph as g;
use qlm_wgraph::basics::NodeId;

fn projection(input: usize, map: &Bound<'_, PyAny>) -> PyResult<g::Projection> {
    let map = (!map.is_none()).then(|| matrix(map)).transpose()?;
    Ok(g::Projection { input, map })
}

/// The general dense transformation over several inputs, `c + Σ x_i A + Σ ((x_i A) ⊙ (x_j B)) C`,
/// optionally divided by its sum. A recurrent step is one whose input is its previous output.
/// It executes supplied matrices; nothing here learns.
#[pyclass(name = "Combination", module = "qlm.graph", frozen)]
pub struct PyCombination(pub g::Combination);

#[pymethods]
impl PyCombination {
    /// `inputs`: the inputs' widths; `width`: the output's. `linear`: `(i, A)` terms; `products`:
    /// `((i, A), (j, B), C)` terms; a matrix may be None (the vector as it is).
    #[new]
    #[pyo3(signature = (inputs, width, *, linear=Vec::new(), products=Vec::new(), constant=None, to_distribution=false))]
    #[allow(clippy::type_complexity)]
    fn new(
        inputs: Vec<usize>,
        width: usize,
        linear: Vec<(usize, Bound<'_, PyAny>)>,
        products: Vec<(
            (usize, Bound<'_, PyAny>),
            (usize, Bound<'_, PyAny>),
            Bound<'_, PyAny>,
        )>,
        constant: Option<Vec<f64>>,
        to_distribution: bool,
    ) -> PyResult<Self> {
        let mut terms = Vec::with_capacity(linear.len() + products.len());
        for (i, a) in &linear {
            terms.push(g::Term::Linear(projection(*i, a)?));
        }
        for ((i, a), (j, b), c) in &products {
            terms.push(g::Term::Product {
                left: projection(*i, a)?,
                right: projection(*j, b)?,
                out: (!c.is_none()).then(|| matrix(c)).transpose()?,
            });
        }
        g::Combination::new(g::CombinationParts {
            inputs,
            width,
            constant,
            terms,
            to_distribution,
        })
        .map(PyCombination)
        .map_err(state_err)
    }

    /// The result for one vector per input: an array, or a dict `{index: value}` (a sparse vector;
    /// a token is `{token: 1.0}`).
    fn apply(&self, inputs: Vec<Bound<'_, PyAny>>) -> PyResult<Vec<f64>> {
        enum Own {
            Dense(Vec<f64>),
            Sparse(Vec<(usize, f64)>),
        }
        let own: Vec<Own> = (inputs.iter())
            .map(|x| match x.cast::<pyo3::types::PyDict>() {
                Ok(d) => (d.iter())
                    .map(|(i, v)| Ok((i.extract()?, v.extract()?)))
                    .collect::<PyResult<_>>()
                    .map(Own::Sparse),
                Err(_) => vector(x).map(Own::Dense),
            })
            .collect::<PyResult<_>>()?;
        let inputs: Vec<g::Input> = (own.iter())
            .map(|x| match x {
                Own::Dense(v) => g::Input::Dense(v),
                Own::Sparse(v) => g::Input::Sparse(v),
            })
            .collect();
        self.0.apply(&inputs).map_err(state_err)
    }

    /// Multiplications of one application to dense inputs.
    #[getter]
    fn work(&self) -> u64 {
        self.0.work()
    }
}

impl PyGraph {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_combined_(
        &mut self,
        kind: &str,
        c: &PyCombination,
        sources: Vec<(NodeId, String)>,
        out: &str,
        mode: &str,
        op: &str,
        by: Option<&str>,
        rel: &str,
    ) -> PyResult<NodeId> {
        if sources.is_empty() {
            return Err(PyValueError::new_err("a combined node needs its sources"));
        }
        let from = (sources.iter())
            .map(|(n, t)| Ok((*n, self.dense_type(t)?)))
            .collect::<PyResult<Vec<_>>>()?;
        let out = self.dense_type(out)?;
        let (kind, prov) = (node_kind(kind)?, provenance(mode, op, by)?);
        let rel = self.inner.types.id(rel);
        self.inner
            .write_combined(kind, prov, &c.0, &from, rel, out)
            .map_err(state_err)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCombination>()
}
