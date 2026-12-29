//! Model data for an evidence read, from a fixed arithmetic sequence (shared by the composed-session tests).

use qlm_block::Model;

/// Model data for an evidence read over `m`'s vocabulary and state, from a fixed arithmetic sequence.
pub fn read_params(m: &Model, group: bool) -> qlm_block::evidence_read::EvidenceParams {
    use qlm_block::evidence_read::{EvidenceParams, Trust};
    use qlm_block::state_read::{Projection, StateSpec};
    // with a group: two columns of the block's base row, whitened, after the leading row
    let (v, d, b) = (m.v1(), 3, 3);
    let s = m.width() + if group { 2 } else { 0 };
    let mut k = 0u64;
    let mut r = |n: usize| -> Vec<f64> {
        (0..n)
            .map(|_| {
                k = k
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((k >> 33) % 2001) as f64 / 1000.0 - 1.0
            })
            .collect()
    };
    let written = Trust {
        recency: r(b),
        count: r(b),
        match1: r(b),
        match2: r(b),
        context: r(b),
    };
    EvidenceParams {
        words: v,
        d,
        vectors: r(v * d),
        bias: r(v),
        rec: r(b),
        rec_word: r(b * d),
        word_free: r(v),
        count: r(b),
        gate: r(s * b),
        state_word: r(s * d),
        match1: r(b),
        match1_word: r(d),
        match2: r(b),
        context: r(d * d),
        topic: r(2 * d * d),
        topic_scale: vec![1.5; 2 * d],
        fades: vec![0.8, 0.95],
        scale: 0.1,
        floor: Some(-700.0),
        state_scale: vec![2.0; s],
        edges: vec![0, 1],
        window: 5,
        end: m.end() as u32,
        cleared: vec![0],
        trust: vec![
            (qlm_block::state::Mode::Observed, Trust::zero(b)),
            (qlm_block::state::Mode::Statistical, written),
        ],
        state: StateSpec {
            leading: "block.x".into(),
            groups: if group {
                vec![Projection {
                    row: "block.base".into(),
                    columns: Some(vec![0, 2]),
                    mean: vec![0.25, -0.5],
                    matrix: vec![1.5, -0.25, 0.5, 2.0],
                }]
            } else {
                vec![]
            },
            scale: if group { vec![0.5, 2.0] } else { vec![] },
            single: true,
        },
    }
}
