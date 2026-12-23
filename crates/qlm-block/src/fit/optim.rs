//! Ordered vector operations for local fit objectives.
pub use qlm_wgraph::linalg::dot;
pub(in crate::fit) fn add(g: &mut [f64], values: &[f64], by: f64) {
    g.iter_mut().zip(values).for_each(|(g, v)| *g += by * v);
}
