//! Ambiguous observation test fixture. Switch order is physical, never a role label.
use crate::{data::*, graph::V};
pub const D: usize = 12;
pub const TOTAL: usize = 1 << D;
pub const ALL: u16 = TOTAL as u16 - 1;
#[derive(Clone)]
pub struct Arena {
    pub obs: Vec<u32>,
    pub alternate: Vec<u32>,
    pub var: Vec<u16>,
}
impl Arena {
    pub fn new(seed: &Seed, stream: u64, regime: &str) -> Self {
        let layout = Layout::generate(seed);
        let mut rng = Rng(seed.seed ^ stream);
        let mut old = generate(seed, 1, "start", stream).pop().unwrap().text;
        let query = old.split_off(old.len() - 3);
        let mut q = [0; 3];
        for (pos, &i) in layout.tail.iter().enumerate() {
            q[i] = query[pos]
        }
        let mut base = old;
        let mut sites = vec![];
        let mut serial = 1_000_000_010u32;
        for _ in 0..D / 3 {
            for _ in 0..1 + rng.pick(3) {
                serial += 1;
                base.push(serial)
            }
            let start = base.len();
            for _ in 0..4 {
                serial += 1;
                base.push(serial)
            }
            for (k, &v) in q.iter().enumerate() {
                sites.push((start + layout.fields[k], v))
            }
        }
        for _ in 0..1 + rng.pick(3) {
            serial += 1;
            base.push(serial)
        }
        base.extend(query);
        sites.sort();
        if regime == "remap" {
            rng.perm(&mut sites)
        }
        let mut alternate = base.clone();
        let mut var = vec![0; base.len()];
        for (i, (pos, sym)) in sites.into_iter().enumerate() {
            if rng.pick(2) == 1 {
                base[pos] = sym
            } else {
                alternate[pos] = sym
            }
            var[pos] = 1 << i;
        }
        if regime == "tied" {
            // Every non-query fixed symbol above one billion is tied, including filler.
            for i in 0..base.len() {
                if var[i] == 0 && base[i] > 1_000_000_000 {
                    base[i] = 2_000_000_000;
                    alternate[i] = base[i]
                }
            }
        }
        Self {
            obs: base,
            alternate,
            var,
        }
    }
    pub fn length(&self) -> usize {
        self.obs.len()
    }
    pub fn at(&self, i: usize, assignment: u16) -> u32 {
        if assignment & self.var[i] == 0 {
            self.obs[i]
        } else {
            self.alternate[i]
        }
    }
    pub fn rows(&self, items: &[u16]) -> V {
        let mut data = vec![[0; 3]];
        for (i, &h) in items.iter().enumerate() {
            let row = i as u32 + 1;
            data.extend((0..self.length()).map(|j| [row, row, self.at(j, h)]))
        }
        V::Data(data)
    }
}
