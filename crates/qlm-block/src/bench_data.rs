//! Synthetic models and sentences for contract tests and benchmarks (no data needed).

use crate::{Addressing, Arm, Embeddings, Memory, Model, Readout, Relevance};

/// Deterministic uniform values in [-0.5, 0.5).
pub fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 / (1u64 << 53) as f64) - 0.5
}

/// Sizes of a synthetic model.
#[derive(Clone, Copy, Debug)]
pub struct Sizes {
    pub v: usize,
    pub d: usize,
    pub dq: usize,
    pub keys: usize,
}

impl Sizes {
    /// Small: for contract tests.
    pub const SMALL: Sizes = Sizes {
        v: 40,
        d: 6,
        dq: 3,
        keys: 9,
    };
    /// The 10k TinyStories FBLOCK's sizes (V 8,525, d 32, DQ 16, 1,024 keys).
    pub const TS10K: Sizes = Sizes {
        v: 8525,
        d: 32,
        dq: 16,
        keys: 1024,
    };
}

/// A random F1 (`memory` false) or F3 model. Every fifth embedding entry is an exact zero, so
/// sparse storage is exercised; END's row is zero.
pub fn model(sz: Sizes, memory: bool, seed: u64) -> Model {
    let Sizes { v, d, dq, keys } = sz;
    let mut s = seed;
    let mut ein: Vec<f64> = (0..(v + 2) * d).map(|_| lcg(&mut s)).collect();
    for x in ein.iter_mut().step_by(5) {
        *x = 0.0;
    }
    for x in &mut ein[v * d..(v + 1) * d] {
        *x = 0.0;
    }
    let mut eq1 = Vec::with_capacity((v + 2) * (dq + 1));
    for t in 0..v + 2 {
        let row = &ein[t * d..t * d + dq];
        let n = row.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        eq1.extend(row.iter().map(|x| x / n));
        eq1.push(1.0);
    }
    let m: Vec<f64> = (0..(dq + 1) * (dq + 1))
        .map(|_| 2.0 * lcg(&mut s) + 0.3)
        .collect();
    let arm = Arm {
        attention: true,
        memory,
    };
    let din = d * arm.blocks();
    let w: Vec<f64> = (0..(din + 1) * (v + 1)).map(|_| lcg(&mut s)).collect();
    let mem = memory.then(|| {
        Memory::new(
            2 * d,
            d,
            (0..keys * 2 * d).map(|_| lcg(&mut s)).collect(),
            (0..keys * d).map(|_| lcg(&mut s)).collect(),
            0.3,
            4,
        )
    });
    Model {
        id: format!("synthetic-{seed}"),
        arm,
        v,
        embed: Embeddings::dense(d, ein),
        values: None,
        address: Addressing {
            q1: dq + 1,
            eq1,
            bands: [1, 3, 7],
        },
        relevance: Relevance {
            m,
            bb: [0.05, -0.02, 0.01, -0.03],
            qb: None,
        },
        top: 4,
        attention: crate::attention::AttentionConfig::legacy(4),
        memory: mem,
        roles: Vec::new(),
        readout: Readout { din, v1: v + 1, w },
        story: None,
        context: None,
        heads: Vec::new(),
        interaction: None,
        derivation: None,
        story_read: None,
        readout_rows: None,
    }
}

/// A random sentence of n words, END last.
pub fn sentence(n: usize, v: usize, seed: u64) -> Vec<usize> {
    let mut s = seed;
    let mut q: Vec<usize> = (0..n)
        .map(|_| ((lcg(&mut s) + 0.5) * v as f64) as usize % v)
        .collect();
    q.push(v);
    q
}
