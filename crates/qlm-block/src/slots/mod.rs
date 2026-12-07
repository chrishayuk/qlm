//! **Slots.** A per-document associative memory: keys (tokens) with slots, each slot holding
//! the latest value written to it and the time of the write.
//!
//! - **Store** ([`SlotMemory`]): key -> {slot -> (value, time)}. A write overwrites the slot's
//!   value (an update, not an accumulation).
//! - **Transition** ([`SlotMemory::commit`]): one tick of the clock. The subject's slots get every
//!   value token of a span, each in its slot class `slot_of[value]`; every addressable value in
//!   the span gets the subject written back into slot `slot_of[subject]` (the reverse link).
//! - **Read** ([`SlotMemory::weights`]): focus keys address their slots. A value at age a (clock
//!   ticks since the key's newest write) gets weight recency^a (1 with recency 0). Values that
//!   are themselves keys (addressable by data, or present in the store) are read again, a
//!   successive read: their values get weight rho · (first weight) · recency^(age in the second
//!   key). Weights combine by maximum; the focus keys themselves and caller-excluded values are
//!   removed.
//!
//! Which tokens are values, which are addressable and which slot each belongs to are data
//! ([`SlotConfig`]). The memory does not decide what a subject or a focus is: the caller
//! supplies them (the reference's entity heuristics, question routing and label rules stay in
//! the research layer). [`SlotSession`] runs the memory along a document and composes its read
//! with a model's distribution ([`ReadTables`]).
//!
//! Reference: `q-lm-arch/v6/state.py` (`_StS._commit`, `_StS._weights`, `_StS._mix`,
//! `_StS._post`).

pub mod read;
mod session;

pub use read::ReadTables;
pub use session::SlotSession;

use std::collections::BTreeMap;

/// The memory's data and read parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotConfig {
    /// Slot class of every token.
    pub slot_of: Vec<u32>,
    /// Tokens that can be written as values.
    pub value: Vec<bool>,
    /// Tokens addressable as keys by data (they get reverse links and successive reads).
    pub addressable: Vec<bool>,
    /// Age decay of a read: weight recency^age; 0 turns decay off (every value weight 1).
    pub recency: f64,
    /// Weight of the successive read (values of values); 0 turns it off.
    pub rho: f64,
    /// Read the previous span's focus when the current one is empty.
    pub carry: bool,
    /// Values already read and emitted in the current span are not read again until it ends.
    pub consume: bool,
}

impl SlotConfig {
    pub fn check(&self) -> Result<(), String> {
        let n = self.slot_of.len();
        if n == 0 {
            return Err("an empty vocabulary".into());
        }
        if self.value.len() != n || self.addressable.len() != n {
            return Err(format!(
                "slot_of, value and addressable cover {n}, {} and {} tokens",
                self.value.len(),
                self.addressable.len()
            ));
        }
        if !(self.recency >= 0.0 && self.recency.is_finite()) {
            return Err(format!("recency {} must be finite and >= 0", self.recency));
        }
        if !(self.rho >= 0.0 && self.rho.is_finite()) {
            return Err(format!("rho {} must be finite and >= 0", self.rho));
        }
        Ok(())
    }
    fn is(&self, mask: &[bool], t: u32) -> bool {
        mask.get(t as usize).copied().unwrap_or(false)
    }
}

/// A slot's content: the latest value and the clock time of its write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fact {
    pub value: u32,
    pub time: u64,
}

/// key -> {slot -> fact}, with the write clock.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SlotMemory {
    keys: BTreeMap<u32, BTreeMap<u32, Fact>>,
    time: u64,
}

impl SlotMemory {
    pub fn new() -> Self {
        Self::default()
    }
    /// Clock ticks so far (one per committed transition).
    pub fn time(&self) -> u64 {
        self.time
    }
    pub fn contains(&self, key: u32) -> bool {
        self.keys.contains_key(&key)
    }
    /// The slots of `key` (None if it was never written).
    pub fn slots(&self, key: u32) -> Option<&BTreeMap<u32, Fact>> {
        self.keys.get(&key)
    }
    /// Every key and its slots, in key order.
    pub fn entries(&self) -> impl Iterator<Item = (u32, &BTreeMap<u32, Fact>)> {
        self.keys.iter().map(|(&k, v)| (k, v))
    }
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// One transition: tick the clock, write every value token of `span` (except the subject;
    /// later tokens of a slot overwrite earlier ones) into the subject's slots, then write the
    /// subject back into each addressable value's slot `slot_of[subject]`. Tokens outside the
    /// configuration are not values.
    pub fn commit(&mut self, subject: u32, span: &[u32], cfg: &SlotConfig) -> Result<(), String> {
        let n = cfg.slot_of.len();
        if subject as usize >= n {
            return Err(format!("subject {subject} outside the vocabulary 0..{n}"));
        }
        self.time += 1;
        let t = self.time;
        let mut linked = Vec::new();
        for &w in span {
            if w == subject || !cfg.is(&cfg.value, w) {
                continue;
            }
            let slot = cfg.slot_of[w as usize];
            self.keys
                .entry(subject)
                .or_default()
                .insert(slot, Fact { value: w, time: t });
            if cfg.is(&cfg.addressable, w) {
                linked.push(w);
            }
        }
        let back = cfg.slot_of[subject as usize];
        for o in linked {
            self.keys.entry(o).or_default().insert(
                back,
                Fact {
                    value: subject,
                    time: t,
                },
            );
        }
        Ok(())
    }

    /// Read weights of the values addressed by `focus` (see the module docs), sorted by value;
    /// `exclude` values are removed. Empty when nothing is addressed.
    pub fn weights(&self, focus: &[u32], cfg: &SlotConfig, exclude: &[u32]) -> Vec<(u32, f64)> {
        let decay = |age: u64| {
            if cfg.recency > 0.0 {
                cfg.recency.powf(age as f64)
            } else {
                1.0
            }
        };
        let newest = |s: &BTreeMap<u32, Fact>| s.values().map(|f| f.time).max().unwrap_or(0);
        let mut wt: BTreeMap<u32, f64> = BTreeMap::new();
        let mut put = |v: u32, w: f64| {
            let e = wt.entry(v).or_insert(w);
            if w > *e {
                *e = w;
            }
        };
        let mut keys: Vec<u32> = focus.to_vec();
        keys.sort_unstable();
        keys.dedup();
        for &e in &keys {
            let Some(sl) = self.keys.get(&e) else {
                continue;
            };
            let tmax = newest(sl);
            for f in sl.values() {
                let a = decay(tmax - f.time);
                put(f.value, a);
                if cfg.rho > 0.0 && (cfg.is(&cfg.addressable, f.value) || self.contains(f.value)) {
                    if let Some(s2) = self.keys.get(&f.value) {
                        let t2 = newest(s2);
                        for g in s2.values() {
                            if g.value != e {
                                put(g.value, cfg.rho * a * decay(t2 - g.time));
                            }
                        }
                    }
                }
            }
        }
        for e in keys.iter().chain(exclude) {
            wt.remove(e);
        }
        wt.into_iter().collect()
    }
}
