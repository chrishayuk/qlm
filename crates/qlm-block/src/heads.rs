//! **Further heads and contextual values** (QLM-GEN-003): what a position's read returns,
//! beyond one head reading one value table.
//!
//! ```text
//!   r_t = Σ_{j ∈ route_t} a_j V[tok_j]                       the primary head (values/1 or the embedding)
//!       + (Σ_{j ∈ route_t} a_j s(j)) U                       its contextual value (optional)
//!       + Σ_h [ Σ_{j ∈ route_h,t} b_j V_h[tok_j]              each further head: its own addressing,
//!               + (Σ_{j ∈ route_h,t} b_j s(j)) U_h ]          attention rule, value table, context map
//! ```
//!
//! `s(j)` is node j's **first-pass state**: the block's base state at the position where node j
//! is the current word (position j + 1), without the current embedding, i.e. the read of the
//! *embedding* through the primary route followed by the role columns, `[Σ a e(tok) | g]`.
//! It is what that earlier occurrence itself read, so identical words return different values in
//! different contexts (a second pass over contextual representations). The first pass never
//! depends on the second, so the computation stays causal and incremental: a position's first-pass
//! state is computed once and cached ([`crate::Session`] keeps them).
//!
//! A further head shares the addressing vectors (`eq1`) and the distance bands and has its own
//! [`Relevance`] (bilinear form, band biases, optional query-dependent band offsets) and
//! [`AttentionConfig`]. Matched and explicit policies apply to the primary head only; further
//! heads always use their own fitted rule.
//!
//! Not supported (refused at load): models with the memory stage (its transform reads r, so a
//! first pass would need its own), and models without attention. Interventions and explanations
//! cover single-read models only.

use crate::address::Relevance;
use crate::attention::AttentionConfig;
use crate::embed::Embeddings;
use crate::read_parts::{ReadParts, ReadSource};
use crate::route::{Route, START_NODE};

/// A learned map from a node's first-pass state (din) to a value addition (d): `s U`.
#[derive(Clone, Debug, PartialEq)]
pub struct ContextValue {
    pub din: usize,
    pub d: usize,
    /// din x d, row-major.
    pub u: Vec<f64>,
}

impl ContextValue {
    pub fn new(din: usize, d: usize, u: Vec<f64>) -> Result<Self, String> {
        if din == 0 || d == 0 || u.len() != din * d {
            return Err(format!(
                "a context map is din x d ({din} x {d}), got {} entries",
                u.len()
            ));
        }
        if let Some(i) = u.iter().position(|x| !x.is_finite()) {
            return Err(format!("the context map has a non-finite entry at {i}"));
        }
        Ok(ContextValue { din, d, u })
    }

    /// Adds `(Σ_slots w s(node)) U` to `r`, with `first[n]` the first-pass state at position n
    /// (node j's at j + 1). START slots contribute nothing (START is not an occurrence).
    pub fn add_read(&self, route: &Route, first: &[Vec<f64>], r: &mut [f64]) {
        if let Some(acc) = first_pass_read_rows(route, first, self.din) {
            self.add_aggregated(&acc, r);
        }
    }

    /// [`ContextValue::add_read`], the read also recorded in `parts` (zeros where every slot is
    /// START).
    pub(crate) fn add_recorded<F: FirstPassRows + ?Sized>(
        &self,
        source: ReadSource,
        route: &Route,
        first: &F,
        r: &mut [f64],
        parts: Option<&mut ReadParts>,
    ) {
        let acc = first_pass_read_rows(route, first, self.din);
        if let Some(a) = &acc {
            self.add_aggregated(a, r);
        }
        if let Some(p) = parts {
            let acc = acc.unwrap_or_else(|| vec![0.0; self.din]);
            let mut own = vec![0.0; self.d];
            self.add_aggregated(&acc, &mut own);
            p.add(source, route, acc, own);
        }
    }

    /// Adds `acc U` to `r`, for `acc` a route's first-pass read ([`first_pass_read`]).
    pub fn add_aggregated(&self, acc: &[f64], r: &mut [f64]) {
        for (i, &a) in acc.iter().enumerate() {
            if a != 0.0 {
                let row = &self.u[i * self.d..(i + 1) * self.d];
                r.iter_mut().zip(row).for_each(|(o, w)| *o += a * w);
            }
        }
    }
}

/// A route's first-pass read `Σ_slots w s(node)` (width `din`), with `first[n]` the first-pass
/// state at position n (node j's at j + 1); `None` when every slot is START (no occurrence).
pub fn first_pass_read(route: &Route, first: &[Vec<f64>], din: usize) -> Option<Vec<f64>> {
    first_pass_read_rows(route, first, din)
}

/// First-pass states by sentence position (position p's is `row(p)`): an array (the parity reference and the
/// fitting kernel), or rows on the nodes of a session's token graph ([`crate::token_graph::GraphFirst`]).
pub(crate) trait FirstPassRows {
    /// Positions with a state.
    fn count(&self) -> usize;
    fn row(&self, pos: usize) -> &[f64];
}

/// [`FirstPassRows`] that a position appends its own state to.
pub(crate) trait FirstPassStore: FirstPassRows {
    fn push_state(&mut self, s: Vec<f64>);
}

impl FirstPassRows for [Vec<f64>] {
    fn count(&self) -> usize {
        self.len()
    }
    fn row(&self, pos: usize) -> &[f64] {
        &self[pos]
    }
}

impl FirstPassRows for Vec<Vec<f64>> {
    fn count(&self) -> usize {
        self.len()
    }
    fn row(&self, pos: usize) -> &[f64] {
        &self[pos]
    }
}

impl FirstPassStore for Vec<Vec<f64>> {
    fn push_state(&mut self, s: Vec<f64>) {
        self.push(s)
    }
}

/// [`first_pass_read`] over any [`FirstPassRows`]: the same sum, in slot order, from zero.
pub(crate) fn first_pass_read_rows<F: FirstPassRows + ?Sized>(
    route: &Route,
    first: &F,
    din: usize,
) -> Option<Vec<f64>> {
    let mut acc = vec![0.0; din];
    let mut any = false;
    for s in route {
        if s.node == START_NODE {
            continue;
        }
        let st = first.row(s.node + 1);
        acc.iter_mut().zip(st).for_each(|(a, x)| *a += s.weight * x);
        any = true;
    }
    any.then_some(acc)
}

/// A further attention head: its own relevance and attention rule over the shared addressing
/// vectors, its own value table (the embedding's shape), and optionally its own context map.
#[derive(Clone, Debug)]
pub struct Head {
    pub relevance: Relevance,
    pub attention: AttentionConfig,
    pub values: Embeddings,
    pub context: Option<ContextValue>,
}
