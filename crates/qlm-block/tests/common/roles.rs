//! Synthetic role blocks: one of each kind on a small HMM, and a model carrying them.

use qlm_block::*;

pub const K: usize = 5;
pub const DIM: usize = 4;

pub fn role(v: usize, kind: RoleKind, seed: u64) -> Role {
    let mut s = seed;
    let mut pos =
        |n: usize| -> Vec<f64> { (0..n).map(|_| bench_data::lcg(&mut s) + 0.6).collect() };
    let norm = |mut x: Vec<f64>, cols: usize| {
        for row in x.chunks_mut(cols) {
            let z: f64 = row.iter().sum();
            row.iter_mut().for_each(|a| *a /= z);
        }
        x
    };
    let pi = norm(pos(K), K);
    let a = norm(pos(K * K), K);
    let e = norm(pos(K * (v + 1)), v + 1);
    let p: Vec<f64> = pos(K * DIM).iter().map(|x| 3.0 * (x - 0.6)).collect();
    let mu = pos(DIM).iter().map(|x| x - 0.6).collect();
    let table = (kind != RoleKind::Occurrence).then(|| {
        let mut t = norm(pos((v + 2) * K), K);
        for x in &mut t[(v + 1) * K..] {
            *x = 0.0; // START: the zero role
        }
        t
    });
    Role {
        kind,
        // an attended block has no HMM; a static one keeps it (the legacy section stores it)
        hmm: (kind != RoleKind::Attended).then(|| Hmm::new(K, v + 1, pi, a, e)),
        dim: DIM,
        p,
        mu,
        scl: 1.7,
        table,
    }
}

/// A synthetic model with role blocks of `kinds`, in order.
pub fn with_roles(memory: bool, kinds: &[RoleKind], seed: u64) -> Model {
    let mut m = bench_data::model(bench_data::Sizes::SMALL, memory, seed);
    m.roles = kinds
        .iter()
        .enumerate()
        .map(|(i, &k)| role(m.v, k, seed + 100 + 13 * i as u64))
        .collect();
    let din = m.readout.din + DIM * kinds.len();
    let mut s = seed + 7;
    m.readout = Readout {
        din,
        v1: m.v + 1,
        w: (0..(din + 1) * (m.v + 1))
            .map(|_| bench_data::lcg(&mut s))
            .collect(),
    };
    m
}
