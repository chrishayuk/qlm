//! Observations: what each term gives on every example, and which terms give the same.
//!
//! Two terms are OBSERVATIONALLY EQUAL when their values agree on every example of THIS search. That is
//! relative to those examples: a [`Seen`] must not outlive them, and the search starts again from
//! the leaves when an example is added. Values are compared, not only their hashes.

use std::collections::hash_map::{Entry, HashMap};

/// Values of terms on `width` examples, in order of insertion.
#[derive(Clone, Debug)]
pub struct Values {
    width: usize,
    all: Vec<i64>,
}

impl Values {
    pub fn new(width: usize) -> Values {
        Values {
            width,
            all: Vec::new(),
        }
    }

    pub fn get(&self, t: u32) -> &[i64] {
        let at = t as usize * self.width;
        &self.all[at..at + self.width]
    }

    pub fn push(&mut self, v: &[i64]) {
        debug_assert_eq!(v.len(), self.width);
        self.all.extend_from_slice(v);
    }

    pub fn bytes(&self) -> usize {
        self.all.len() * size_of::<i64>()
    }
}

/// The terms kept so far, found by their values.
#[derive(Clone, Debug, Default)]
pub struct Seen {
    /// hash of the values: the last term with it.
    last: HashMap<u64, u32>,
    /// for each term entered, the one entered before it with the same hash.
    before: HashMap<u32, u32>,
}

/// The bytes counted for each term entered (an estimate of the maps' entries).
pub const SEEN_BYTES: usize = 32;

fn hash(v: &[i64]) -> u64 {
    v.iter().fold(0x9E37_79B9_7F4A_7C15, |h: u64, x| {
        let h = (h ^ *x as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^ (h >> 29)
    })
}

impl Seen {
    /// A term whose values are `v`, if one was entered.
    pub fn find(&self, values: &Values, v: &[i64]) -> Option<u32> {
        let mut at = self.last.get(&hash(v)).copied();
        while let Some(t) = at {
            if values.get(t) == v {
                return Some(t);
            }
            at = self.before.get(&t).copied();
        }
        None
    }

    /// Enters term `t`, whose values are `v`.
    pub fn enter(&mut self, t: u32, v: &[i64]) {
        match self.last.entry(hash(v)) {
            Entry::Vacant(e) => {
                e.insert(t);
            }
            Entry::Occupied(mut e) => {
                self.before.insert(t, e.insert(t));
            }
        }
    }
}
