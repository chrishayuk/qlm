//! Bilinear addressing over dense node features, under the common [`Address`] contract.
//!
//! `s(from, j) = (q_from · Q) · (k_j · K) + bias[bucket_j]`, where `q_from` is the query node's vector of dense type
//! `q` (width DQ), `k_j` a candidate's vector of type `k` (width DK), `Q` is DQ × R and `K` is DK × R. The maps and the
//! bias are supplied; nothing here learns them.
//!
//! **Bias.** `bias = Some((attr, b))` adds `b[i]` when the candidate's exact attribute `attr` is the integer `i` and
//! `0 <= i < b.len()` (a bucket: a distance, a band, a role). A candidate without that attribute, with a value that
//! is not an integer, or with an integer outside `b` gets no bias: the attribute is evidence a producer may or may not
//! have written, and its absence is not an error.
//!
//! **Candidates.** Every node carrying type `k` other than `from`; with `causal`, only those before `from`.
//!
//! Scores are returned highest first, equal scores by node id. Turning them into read weights is the shared
//! [`crate::normalise`]; reading is [`Graph::read_dense`].

use crate::address::Address;
use crate::basics::{NodeId, TypeId};
use crate::linalg::{dot, Matrix};
use crate::state::StateError;
use crate::Graph;
use qlm_alu::Value as Exact;

/// Bilinear addressing of nodes by their dense features.
#[derive(Clone, Copy, Debug)]
pub struct DenseBilinear<'a> {
    /// The query node's dense type (width DQ).
    pub q: TypeId,
    /// The candidates' dense type (width DK).
    pub k: TypeId,
    /// DQ × R.
    pub qmap: &'a Matrix,
    /// DK × R.
    pub kmap: &'a Matrix,
    /// An exact integer attribute on the candidate (its bucket) and the bias per bucket.
    pub bias: Option<(TypeId, &'a [f64])>,
    /// Only candidates before the query node.
    pub causal: bool,
}

impl DenseBilinear<'_> {
    /// Checks the addresser against the graph: both types declared, `qmap` DQ × R and `kmap` DK × R with the same R,
    /// a finite bias.
    pub fn check(&self, g: &Graph) -> Result<(), StateError> {
        let (Some(dq), Some(dk)) = (g.dense_width(self.q), g.dense_width(self.k)) else {
            return Err(StateError::Malformed("an undeclared dense type"));
        };
        if self.qmap.rows() != dq || self.kmap.rows() != dk {
            return Err(StateError::Malformed(
                "a bilinear map whose rows are not its dense type's width",
            ));
        }
        if self.qmap.cols() != self.kmap.cols() {
            return Err(StateError::Malformed(
                "bilinear query and key maps of different ranks",
            ));
        }
        if let Some((_, b)) = self.bias {
            if b.iter().any(|x| !x.is_finite()) {
                return Err(StateError::Weight);
            }
        }
        Ok(())
    }

    /// The scores for query node `from` (see the module), or the reason the addresser does not fit the graph. A query
    /// node without a type-`q` vector addresses nothing. A score that is not finite (an overflow) is refused
    /// (`StateError::Weight`).
    pub fn scores(&self, g: &Graph, from: NodeId) -> Result<Vec<(NodeId, f64)>, StateError> {
        self.check(g)?;
        let Some(qv) = g.dense(from, self.q) else {
            return Ok(Vec::new());
        };
        let qp = self.qmap.apply(qv)?;
        let mut out = Vec::new();
        for j in g.dense_nodes(self.k) {
            if j == from || (self.causal && j > from) {
                continue;
            }
            let kv = g.dense(j, self.k).expect("a node carrying the type");
            let mut s = dot(&qp, &self.kmap.apply(kv)?);
            if let Some((attr, b)) = self.bias {
                if let Some(Exact::Int(i)) = g.attr(j, attr) {
                    if let Some(x) = usize::try_from(i).ok().and_then(|i| b.get(i)) {
                        s += x;
                    }
                }
            }
            if !s.is_finite() {
                // finite vectors and maps can still overflow (inf · 0 = NaN); never rank such a score
                return Err(StateError::Weight);
            }
            out.push((j, s));
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        Ok(out)
    }
}

impl Address for DenseBilinear<'_> {
    /// [`DenseBilinear::scores`]; an addresser that does not fit the graph (an undeclared type, maps of the wrong
    /// shape, a score that overflows) addresses nothing. Call [`DenseBilinear::check`] or [`DenseBilinear::scores`] to see why.
    fn address(&self, g: &mut Graph, from: NodeId) -> Vec<(NodeId, f64)> {
        self.scores(g, from).unwrap_or_default()
    }
}
