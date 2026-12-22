//! What the shared words and the order of the text say about one earlier clause. Every type describes a clause against
//! the current sentence: none names a word.
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Evidence {
    /// The clause is the last one before the current sentence, or the one before that.
    LastClause,
    SecondLastClause,
    /// ln(1 + the clauses between this one and the current sentence).
    LogDistance,
    FirstClause,
    /// The sum over the words it shares of one over the clauses that hold the word.
    SharedRarity,
    /// How many of them no other clause holds.
    SharedOnce,
    /// [`Evidence::SharedRarity`] over the words that are not common, and over those it is the latest clause to hold.
    SharedUncommon,
    SharedLatest,
    /// The share of the sentence's linking words that it holds.
    SharedShare,
}

/// One word the current sentence shares with earlier clauses, as the evidence counts it.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Link {
    pub common: bool,
    /// How many earlier clauses hold the word.
    pub held_by: usize,
    /// The clauses that receive its evidence, rising.
    pub clauses: Vec<usize>,
}

/// The summed evidence of the shared words for one clause.
#[derive(Clone, Copy, Default)]
struct Shared {
    rarity: f64,
    once: f64,
    uncommon: f64,
    latest: f64,
    words: f64,
}

impl Evidence {
    /// Every type of this version.
    pub const ALL: [Evidence; 9] = [
        Evidence::LastClause,
        Evidence::SecondLastClause,
        Evidence::LogDistance,
        Evidence::FirstClause,
        Evidence::SharedRarity,
        Evidence::SharedOnce,
        Evidence::SharedUncommon,
        Evidence::SharedLatest,
        Evidence::SharedShare,
    ];

    /// Before its scale, for clause `at` of `clauses`, in a sentence that has `links` linking words so far.
    fn value(self, at: usize, clauses: usize, links: usize, s: &Shared) -> f64 {
        let back = clauses - 1 - at;
        let flag = |b: bool| f64::from(u8::from(b));
        match self {
            Evidence::LastClause => flag(back == 0),
            Evidence::SecondLastClause => flag(back == 1),
            Evidence::LogDistance => (back as f64).ln_1p(),
            Evidence::FirstClause => flag(at == 0),
            Evidence::SharedRarity => s.rarity,
            Evidence::SharedOnce => s.once,
            Evidence::SharedUncommon => s.uncommon,
            Evidence::SharedLatest => s.latest,
            Evidence::SharedShare => s.words / links.max(1) as f64,
        }
    }
}

/// One row of values per clause, in the order of `types` (each with its scale).
pub(super) fn values(clauses: usize, links: &[Link], types: &[(Evidence, f64)]) -> Vec<Vec<f64>> {
    let mut shared = vec![Shared::default(); clauses];
    for l in links {
        let w = 1.0 / l.held_by as f64;
        for &c in &l.clauses {
            let s = &mut shared[c];
            s.rarity += w;
            s.words += 1.0;
            if l.held_by == 1 {
                s.once += 1.0;
            }
            if !l.common {
                s.uncommon += w;
            }
            if l.clauses.last() == Some(&c) {
                s.latest += w;
            }
        }
    }
    (shared.iter().enumerate())
        .map(|(at, s)| {
            let one = |&(e, scale): &(Evidence, f64)| e.value(at, clauses, links.len(), s) / scale;
            types.iter().map(one).collect()
        })
        .collect()
}
