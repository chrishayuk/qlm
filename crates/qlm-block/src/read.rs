//! **Read.** Weighted retrieval of the routed nodes' embeddings: r = Σ weight · e(node), in
//! slot order.

use crate::embed::Embeddings;
use crate::route::Route;

pub fn read(emb: &Embeddings, seq: &[usize], route: &Route) -> Vec<f64> {
    let mut r = vec![0.0; emb.d()];
    for s in route {
        emb.axpy(seq[s.node], s.weight, &mut r);
    }
    r
}

/// The read with one slot's occupant replaced (same weight), from an existing read.
pub fn substitute(
    emb: &Embeddings,
    seq: &[usize],
    r: &[f64],
    weight: f64,
    old: usize,
    new: usize,
) -> Vec<f64> {
    let mut out = r.to_vec();
    if new != old {
        emb.axpy(seq[new], weight, &mut out);
        emb.axpy(seq[old], -weight, &mut out);
    }
    out
}
