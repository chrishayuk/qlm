//! Scenarios and annotations. Synthesis sees only the token streams and payload labels.
use crate::graph::V;
use serde::{Deserialize, Serialize};
pub struct Rng(pub u64);
impl Rng {
    pub fn pick(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((x ^ (x >> 31)) % (n as u64)) as usize
    }
    pub fn perm<T>(&mut self, a: &mut [T]) {
        for j in (1..a.len()).rev() {
            let k = self.pick(j + 1);
            a.swap(j, k)
        }
    }
}
#[derive(Clone)]
pub struct Trial {
    pub text: Vec<u32>,
    pub goal: u32,
    pub referent: usize,
    pub trail: Vec<usize>,
    pub other: usize,
    pub revoke: usize,
    pub sham: usize,
}
impl Trial {
    pub fn assemble(v: &[Self]) -> (V, Vec<usize>, Vec<u32>) {
        let mut data = vec![[0; 3]];
        let mut start = vec![];
        let mut labels = vec![];
        for (i, b) in v.iter().enumerate() {
            assert!(!b.text.is_empty());
            let row = i as u32 + 1;
            data.extend(b.text.iter().map(|&x| [row, row, x]));
            start.push(data.len() - 1);
            labels.push(b.goal)
        }
        (V::Data(data), start, labels)
    }
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Seed {
    pub seed: u64,
    pub family: String,
    pub size: usize,
    pub noise: usize,
}
pub struct Layout {
    pub fields: [usize; 4],
    pub tail: [usize; 3],
}
impl Layout {
    pub fn generate(s: &Seed) -> Self {
        let mut r = Rng(s.seed ^ 0x3ac86);
        let mut fields = [0, 1, 2, 3];
        let mut tail = [0, 1, 2];
        r.perm(&mut fields);
        r.perm(&mut tail);
        Self { fields, tail }
    }
}
fn valid(f: &str, j: usize) -> bool {
    let a = j & 1 != 0;
    let b = j & 2 != 0;
    match f {
        "one" => true,
        "two" => a,
        "all" => a && b,
        "either" => a || b,
        "parity" => a != b,
        "except" => a && !b,
        _ => panic!(),
    }
}
pub fn generate(s: &Seed, n: usize, kind: &str, salt: u64) -> Vec<Trial> {
    let mut r = Rng(s.seed ^ salt);
    let mut lay = Layout::generate(s);
    if kind == "relocate" {
        lay.fields.rotate_left(1)
    }
    let good = (0..4).filter(|&j| valid(&s.family, j)).collect::<Vec<_>>();
    let bad = (0..4).filter(|&j| !valid(&s.family, j)).collect::<Vec<_>>();
    let mut used = std::collections::BTreeSet::new();
    let mut r0 = Rng(s.seed ^ salt ^ 0x8bed762);
    let mut draw = || loop {
        let x = 1 + r0.pick(1_000_000_000) as u32;
        if used.insert(x) {
            break x;
        }
    };
    (0..n)
        .map(|index| {
            let q = [draw(), draw(), draw()];
            let pool = [draw(), draw(), draw()];
            let dup = kind == "duplicates" || (kind == "feedback" && s.noise > 0);
            let short = kind == "start";
            let h = if short {
                0
            } else if kind == "long" {
                7 + r.pick(9)
            } else if kind == "boundary" {
                25
            } else {
                r.pick(s.size + 1)
            };
            let mut rows = vec![(good[r.pick(good.len())], true)];
            for _ in 0..r.pick(3) {
                rows.push((r.pick(4), true));
            }
            let j = if short && good.contains(&3) {
                3
            } else {
                good[r.pick(good.len())]
            };
            let truth = rows.len();
            rows.push((j, true));
            if !short {
                for _ in 0..h {
                    for _ in 0..r.pick(3) {
                        rows.push((r.pick(4), false))
                    }
                    if bad.is_empty() {
                        rows.push((r.pick(4), false))
                    } else {
                        rows.push((bad[r.pick(bad.len())], true))
                    }
                }
                if kind == "feedback" && index == 0 {
                    rows.push(if bad.is_empty() {
                        (3, false)
                    } else {
                        (bad[r.pick(bad.len())], true)
                    })
                }
                for _ in 0..r.pick(3) {
                    rows.push((r.pick(4), false))
                }
            }
            if kind == "reordered" {
                rows[..truth].reverse();
                rows[truth + 1..].reverse();
            }
            let mut text = vec![];
            let mut sham = 0;
            let mut revoke = 0;
            let mut referent = 0;
            let mut history = vec![];
            let mut other = 0;
            for (t, (mask, has)) in rows.into_iter().enumerate() {
                let gap = if kind == "gaps" {
                    4 + r.pick(6)
                } else {
                    1 + r.pick(3)
                };
                text.extend((0..gap).map(|_| draw()));
                let mut vals = [0; 4];
                if t == truth {
                    revoke = text.len() + lay.fields[0];
                }
                if t == 0 {
                    sham = text.len() + lay.fields[0];
                }
                let has = has && !(kind == "absent" && valid(&s.family, mask));
                vals[lay.fields[0]] = if has { q[0] } else { draw() };
                for b in 0..2 {
                    vals[lay.fields[b + 1]] = if mask & (1 << b) != 0 {
                        q[b + 1]
                    } else {
                        draw()
                    }
                }
                let v = draw();
                let rep = pool[r.pick(pool.len())];
                vals[lay.fields[3]] = if dup { rep } else { v };
                if has && valid(&s.family, mask) {
                    other = referent;
                    referent = text.len() + lay.fields[3];
                    history.clear()
                }
                if has {
                    history.push(text.len() + lay.fields[0])
                }
                if t == truth && kind != "absent" {
                    assert!(has && valid(&s.family, mask))
                }
                text.extend(vals)
            }
            history.reverse();
            text.extend((0..1 + r.pick(3)).map(|_| draw()));
            text.extend(lay.tail.map(|i| q[i]));
            Trial {
                text: text.clone(),
                goal: if kind == "absent" { 0 } else { text[referent] },
                revoke,
                sham,
                referent,
                trail: history,
                other,
            }
        })
        .collect()
}
