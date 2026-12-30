//! Shared test fixtures.
#![allow(dead_code)]

pub mod array_reader;
pub mod composed;
pub mod described;
pub mod evidence;
pub mod joined;
pub mod plain;
pub mod quantity;
pub mod reopened;
pub mod results;
pub mod slot_reference;
pub mod slots;

use qlm_block::bench_data;
use qlm_block::{Model, Readout};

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
