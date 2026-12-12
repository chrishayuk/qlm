//! **Combining several vectors into one**: the general dense transformation over named inputs.
//!
//! ```text
//!   y = c + Σ  x_i A            linear terms
//!         + Σ ((x_i A) ⊙ (x_j B)) C     products of two projections
//!   y = y / Σ y                 (optional) normalised to a distribution
//! ```
//!
//! An input is a dense vector or a sparse one (a token is the sparse vector with one entry), and
//! a term's two inputs may be the same or different: a state and a read, a query and a value. The
//! same form is one step of a recurrence when an input is the previous output,
//! `s_t = T(s_{t-1}, x_t)`: the caller passes it back, and nothing is stored here. The terms are
//! explicit statistical interactions; there is no activation function, and none is to be added.
//!
//! This module executes. It holds supplied numbers only: what fits them, and what the vectors
//! mean, are the caller's concern. Results are written to the graph, with what they were computed
//! from, by [`Graph::write_combined`].

use crate::basics::{NodeId, TypeId};
use crate::linalg::Matrix;
use crate::state::{NodeKind, Provenance, StateError};
use crate::Graph;

/// One input vector of a [`Combination`].
#[derive(Clone, Copy, Debug)]
pub enum Input<'a> {
    Dense(&'a [f64]),
    /// (index, value) pairs, the rest zero; a repeated index adds.
    Sparse(&'a [(usize, f64)]),
}

/// Input `input` times `map`, or the input itself.
#[derive(Clone, Debug, PartialEq)]
pub struct Projection {
    pub input: usize,
    pub map: Option<Matrix>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Term {
    Linear(Projection),
    /// The element-wise product of two projections of one width, then `out` (or as it is).
    Product {
        left: Projection,
        right: Projection,
        out: Option<Matrix>,
    },
}

/// The parts of a [`Combination`], named.
#[derive(Clone, Debug, PartialEq)]
pub struct CombinationParts {
    /// The inputs' widths, in order.
    pub inputs: Vec<usize>,
    /// The output's width.
    pub width: usize,
    pub constant: Option<Vec<f64>>,
    pub terms: Vec<Term>,
    /// Divide the result by its sum. Refused at a position where an entry is negative or the sum
    /// is not positive.
    pub to_distribution: bool,
}

/// A validated combination (see the module documentation).
#[derive(Clone, Debug, PartialEq)]
pub struct Combination(CombinationParts);

const WIDTHS: StateError = StateError::Malformed("a combination whose widths do not agree");

impl Combination {
    /// Refused: no term and no constant, an input no term reads, an input index out of range, or
    /// widths that do not agree (matrix entries are finite by [`Matrix::new`]).
    pub fn new(p: CombinationParts) -> Result<Self, StateError> {
        let mut read = vec![false; p.inputs.len()];
        let mut width = |x: &Projection| -> Result<usize, StateError> {
            let from = *(p.inputs.get(x.input)).ok_or(StateError::Malformed(
                "a combination term that reads an input it does not have",
            ))?;
            read[x.input] = true;
            match &x.map {
                None => Ok(from),
                Some(m) if m.rows() == from => Ok(m.cols()),
                Some(_) => Err(WIDTHS),
            }
        };
        for t in &p.terms {
            let w = match t {
                Term::Linear(x) => width(x)?,
                Term::Product { left, right, out } => {
                    let (l, r) = (width(left)?, width(right)?);
                    match out {
                        _ if l != r => return Err(WIDTHS),
                        None => l,
                        Some(m) if m.rows() == l => m.cols(),
                        Some(_) => return Err(WIDTHS),
                    }
                }
            };
            if w != p.width {
                return Err(WIDTHS);
            }
        }
        if p.width == 0 || (p.terms.is_empty() && p.constant.is_none()) {
            return Err(StateError::Malformed("a combination of nothing"));
        }
        if read.contains(&false) {
            return Err(StateError::Malformed(
                "a combination input that no term reads",
            ));
        }
        if let Some(c) = &p.constant {
            if c.len() != p.width {
                return Err(WIDTHS);
            }
            if c.iter().any(|x| !x.is_finite()) {
                return Err(StateError::Weight);
            }
        }
        Ok(Combination(p))
    }

    pub fn parts(&self) -> &CombinationParts {
        &self.0
    }

    /// Multiplications of one application to dense inputs (a bound for sparse ones), for a
    /// caller's work budget.
    pub fn work(&self) -> u64 {
        let m = |m: &Option<Matrix>| m.as_ref().map_or(0, |m| (m.rows() * m.cols()) as u64);
        let rows = |p: &Projection| (p.map.as_ref()).map_or(self.0.inputs[p.input], Matrix::cols);
        (self.0.terms.iter())
            .map(|t| match t {
                Term::Linear(p) => m(&p.map),
                Term::Product { left, right, out } => {
                    m(&left.map) + m(&right.map) + rows(left) as u64 + m(out)
                }
            })
            .sum()
    }

    /// The result for `inputs`, in the order of the declared widths. Terms are added in order, and
    /// every product with a matrix is summed in row order. Refused: a wrong number or width of
    /// inputs, a sparse index out of range, a result that is not finite, and a result that cannot
    /// be normalised.
    pub fn apply(&self, inputs: &[Input]) -> Result<Vec<f64>, StateError> {
        let p = &self.0;
        if inputs.len() != p.inputs.len() {
            return Err(StateError::Malformed(
                "a combination given another number of inputs",
            ));
        }
        for (x, &w) in inputs.iter().zip(&p.inputs) {
            let fits = match x {
                Input::Dense(v) => v.len() == w,
                Input::Sparse(v) => v.iter().all(|&(i, _)| i < w),
            };
            if !fits {
                return Err(WIDTHS);
            }
        }
        let mut y = p.constant.clone().unwrap_or_else(|| vec![0.0; p.width]);
        for t in &p.terms {
            match t {
                Term::Linear(x) => add(&mut y, &self.project(x, inputs)),
                Term::Product { left, right, out } => {
                    let mut z = self.project(left, inputs);
                    let r = self.project(right, inputs);
                    z.iter_mut().zip(&r).for_each(|(z, r)| *z *= r);
                    match out {
                        None => add(&mut y, &z),
                        Some(m) => times(m, z.iter().copied().enumerate(), &mut y),
                    }
                }
            }
        }
        if p.to_distribution {
            let s: f64 = y.iter().sum();
            if !(s > 0.0 && s.is_finite()) || y.iter().any(|&x| x < 0.0) {
                return Err(StateError::Malformed(
                    "a combination that is not a distribution up to scale",
                ));
            }
            y.iter_mut().for_each(|x| *x /= s);
        }
        match y.iter().all(|x| x.is_finite()) {
            true => Ok(y),
            false => Err(StateError::Weight),
        }
    }

    fn project(&self, p: &Projection, inputs: &[Input]) -> Vec<f64> {
        let x = inputs[p.input];
        let mut out;
        match (&p.map, x) {
            (None, Input::Dense(v)) => out = v.to_vec(),
            (None, Input::Sparse(v)) => {
                out = vec![0.0; self.0.inputs[p.input]];
                v.iter().for_each(|&(i, x)| out[i] += x);
            }
            (Some(m), Input::Dense(v)) => {
                out = vec![0.0; m.cols()];
                times(m, v.iter().copied().enumerate(), &mut out);
            }
            (Some(m), Input::Sparse(v)) => {
                out = vec![0.0; m.cols()];
                times(m, v.iter().copied(), &mut out);
            }
        }
        out
    }
}

fn add(y: &mut [f64], x: &[f64]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y += x);
}

/// y += x · M over the (row, value) pairs of x, zero values skipped.
fn times(m: &Matrix, x: impl Iterator<Item = (usize, f64)>, y: &mut [f64]) {
    for (r, x) in x.filter(|&(_, x)| x != 0.0) {
        y.iter_mut().zip(m.row(r)).for_each(|(y, w)| *y += x * w);
    }
}

impl Graph {
    /// Combines the vectors that `from` names (node, dense type) and writes the result: a new node
    /// of `kind` with provenance `prov`, the result as its vector of type `out`, and one `rel` edge
    /// to each source, in the order of the inputs. Later addressing and reads find it, so
    /// a recurrence is a chain of such nodes. Refused, with nothing changed, as
    /// [`Combination::apply`] refuses, for a source without its vector, and beyond the budgets.
    pub fn write_combined(
        &mut self,
        kind: NodeKind,
        prov: Provenance,
        c: &Combination,
        from: &[(NodeId, TypeId)],
        rel: TypeId,
        out: TypeId,
    ) -> Result<NodeId, StateError> {
        let y = {
            let inputs: Vec<Input> = (from.iter())
                .map(|&(n, t)| self.dense(n, t).map(Input::Dense))
                .collect::<Option<_>>()
                .ok_or(StateError::Malformed("a source without its dense vector"))?;
            c.apply(&inputs)?
        };
        match self.dense_width(out) {
            Some(w) if w == y.len() => {}
            _ => return Err(WIDTHS),
        }
        self.room_for(1, &[])?;
        let b = self.scope_budgets()?;
        if from.len() > b.max_edges {
            return Err(StateError::Budget("max_edges"));
        }
        self.room_for_dense(y.len())?;
        let n = self.add_node(kind, prov)?;
        for &(src, _) in from {
            self.add_edge(n, rel, src, 1.0).expect("checked");
        }
        self.set_dense(n, out, &y).expect("checked");
        Ok(n)
    }
}
