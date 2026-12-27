//! Shared test fixtures: synthetic story memories.
#![allow(dead_code)]

pub mod evidence;
pub mod quantity;
pub mod story_ck;

use qlm_block::bench_data::{self, lcg};
use qlm_block::story::SparseRows;
use qlm_block::{Classes, Model, Readout, StoryMemory, StoryParams};

/// A small synthetic model (`bench_data::model`) with a readout drawn afresh from `seed + 7`.
pub fn with_fresh_readout(memory: bool, seed: u64) -> Model {
    let mut m = bench_data::model(bench_data::Sizes::SMALL, memory, seed);
    let din = m.readout.din;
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

/// A random sparse V1 x V1 table: each row holds a few entries, `signed` allows negatives.
pub fn random_table(v1: usize, seed: u64, signed: bool) -> SparseRows {
    let mut s = seed;
    let (mut indptr, mut indices, mut data) = (vec![0], Vec::new(), Vec::new());
    for u in 0..v1 {
        if u % 7 != 3 {
            // some rows stay empty
            for _ in 0..(1 + u % 4) {
                indices.push((((lcg(&mut s) + 0.5) * v1 as f64) as usize % v1) as u32);
                let x = 2.0 * lcg(&mut s);
                data.push(if signed { x } else { x.abs() });
            }
        }
        indptr.push(indices.len());
    }
    SparseRows::new(v1, v1, indptr, indices, data).unwrap()
}

pub fn memory(v1: usize, params: StoryParams, seed: u64) -> StoryMemory {
    let stop: Vec<bool> = (0..v1).map(|w| w % 3 == 0 || w == v1 - 1).collect();
    let classes = Classes::new((0..v1).map(|w| ((w * 5) % 4) as u32).collect(), 4).unwrap();
    StoryMemory::new(
        params,
        stop,
        classes,
        random_table(v1, seed, false),
        random_table(v1, seed + 1, true),
        "test".into(),
    )
    .unwrap()
}

pub const PARAMS: StoryParams = StoryParams {
    cache_content: 0.9,
    cache_stop: 0.3,
    trigger: 1.4,
    signed: 1.7,
    in_sentence: 0.6,
};
