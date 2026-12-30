//! Test harness only. No role or intermediate label reaches search.
use crate::data::{Rng, Trial};
use serde::{Deserialize, Serialize};
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct Scene {
    pub order: Vec<usize>,
    pub offsets: Vec<i8>,
}
impl Scene {
    pub fn make(seed: u64, h: usize) -> Self {
        let mut r = Rng(seed);
        let mut order = (0..=h).collect::<Vec<_>>();
        r.perm(&mut order);
        let offsets = (0..h).map(|_| [-2, -1, 1, 2][r.pick(4)]).collect();
        Self { order, offsets }
    }
}
pub struct Example {
    pub seq: Trial,
    pub start: usize,
}
pub fn scenes(shape: &Scene, n: usize, seed: u64, kind: &str) -> Vec<Example> {
    let mut rng = Rng(seed);
    let h = shape.offsets.len();
    assert!(h > 0);
    (0..n)
        .map(|_| {
            let mut used = std::collections::BTreeSet::new();
            let mut fresh = |r: &mut Rng| loop {
                let x = 1 + r.pick(1_000_000_000) as u32;
                if used.insert(x) {
                    break x;
                }
            };
            let keys = (0..h).map(|_| fresh(&mut rng)).collect::<Vec<_>>();
            let mut seq = vec![];
            let mut start = 0;
            let mut pivots = vec![0; h];
            let mut referent = 0;
            let side = |v: &mut Vec<u32>, r: &mut Rng| {
                let mut a = keys.clone();
                r.perm(&mut a);
                v.extend(a)
            };
            side(&mut seq, &mut rng);
            let len = if kind == "wide" { 9 } else { 5 };
            for &index in &shape.order {
                let gap = match kind {
                    "long" => 6 + rng.pick(5),
                    "tight" => 0,
                    "far" => 145,
                    _ => rng.pick(4),
                };
                seq.extend((0..gap).map(|_| fresh(&mut rng)));
                let center = seq.len() + len / 2;
                seq.extend((0..len).map(|_| fresh(&mut rng)));
                if index == 0 {
                    start = center;
                    seq[center] = keys[0]
                } else {
                    pivots[index - 1] = center;
                    seq[center] = keys[index - 1];
                    let j = center
                        .checked_add_signed(shape.offsets[index - 1] as isize)
                        .unwrap();
                    if index == h {
                        referent = j
                    } else {
                        seq[j] = keys[index]
                    }
                }
            }
            side(&mut seq, &mut rng);
            let goal = seq[referent];
            if kind == "echo" {
                let fill = fresh(&mut rng);
                for v in &mut seq {
                    if *v != goal && !keys.contains(v) {
                        *v = fill
                    }
                }
            }
            assert!(pivots.iter().all(|i| *i != 0));
            Example {
                seq: Trial {
                    text: seq,
                    goal,
                    referent,
                    trail: pivots,
                    other: 0,
                    revoke: 0,
                    sham: 0,
                },
                start,
            }
        })
        .collect()
}
