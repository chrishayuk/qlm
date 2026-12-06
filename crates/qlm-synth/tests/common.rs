//! Shared test helpers: frames, tasks and a deterministic generator. Test data only.
#![allow(dead_code)]

use qlm_alu::{AluOp, Limits};
use qlm_synth::task::{Example, Frame, Task, Vocabulary};

/// Three data registers and the constants 0 and 1.
pub fn task(ops: &[AluOp], read: bool) -> Task {
    Task {
        frame: Frame {
            data: 3,
            constants: vec![0, 1],
        },
        vocabulary: Vocabulary {
            ops: ops.to_vec(),
            read,
        },
        output: 0,
        further: vec![],
    }
}

pub fn limits() -> Limits {
    Limits::bounded(4096, 8192)
}

pub fn example(
    inputs: &[(usize, i64)],
    memory: &[i64],
    output: i64,
    budget: u64,
    size: u64,
) -> Example {
    Example {
        inputs: inputs.to_vec(),
        memory: memory.to_vec(),
        output,
        further: vec![],
        budget,
        size,
    }
}

/// A deterministic 64-bit generator (SplitMix64).
pub struct Gen(pub u64);

impl Gen {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next_u64() % (hi - lo + 1) as u64) as i64
    }
}
