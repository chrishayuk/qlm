//! **Read.** Weighted retrieval of the routed nodes' embeddings: r = Σ weight · e(node), in
//! slot order.

use crate::embed::Embeddings;
use crate::route::{node_token, Route};

/// The read; a START slot reads START's row, the table's last (rows = words + END + START).
pub(crate) fn read(emb: &Embeddings, seq: &[usize], route: &Route) -> Vec<f64> {
    let mut r = vec![0.0; emb.d()];
    for s in route {
        emb.axpy(node_token(seq, s.node, emb.rows() - 1), s.weight, &mut r);
    }
    r
}
