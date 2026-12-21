//! **Word associations**: which words the stories of a text hold together, against chance. Model data only.
//!
//! [`WordAssociations`] is a table over the vocabulary's rows ([`crate::lexical::Rows`] turns a form into its row).
//! For a word `a` that gives evidence and any other word `b` it holds the natural logarithm of a smoothed ratio:
//!
//! ```text
//! lift(a, b) = ln((stories(a, b) + k * class(a, b)) / (expected(a, b) + k))
//! ```
//!
//! `stories` counts the stories that hold both words, `expected` is that count under chance, `class` is the same ratio
//! for the classes of the two words, and `k` is the fit's smoothing. 0 means chance. The table is not symmetric.
//!
//! A bounded number of pairs have an entry ([`WordAssociations::related`]). Every other pair of a word that gives
//! evidence has the value of its classes ([`WordAssociations::unlisted`]). A word that gives none has neither.
//! The table names no weight and makes no score: a read does that. [`crate::fit::word_associations`] counts it.

use std::fmt;

/// One entry of a word: the vocabulary row of the other word, the stories that hold both, and the lift.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Related {
    pub row: u32,
    pub stories: u32,
    pub lift: f64,
}

/// The table's content, as a fit makes it or a checkpoint holds it. `v` is the number of words of the vocabulary.
#[derive(Clone, Debug, PartialEq)]
pub struct Parts {
    /// The most entries the table may hold.
    pub limit: usize,
    /// The row that many words share: it is no word, so no pair has it.
    pub unknown: Option<u32>,
    /// The class of each word (`v`).
    pub class: Vec<u16>,
    /// The lift of each pair of classes, the evidence's first (classes x classes).
    pub class_lift: Vec<f64>,
    /// Which words give evidence (`v`).
    pub evidence: Vec<bool>,
    /// Where each word's entries start, then where the last ends (`v + 1`).
    pub starts: Vec<u32>,
    /// The entries, by word and then by the other word's row.
    pub entries: Vec<Related>,
}

/// Why [`Parts`] make no table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Invalid {
    /// A part's length does not fit the others (named).
    Length(&'static str),
    /// More entries than the declared limit.
    Limit { limit: usize, entries: usize },
    /// A word's class is outside the class table.
    Class { row: usize },
    /// The entries' starts do not run from 0 to their number, never falling.
    Starts,
    /// A word that gives no evidence has entries, or the shared unknown row is marked as giving it.
    Evidence { row: usize },
    /// An entry names a row outside the vocabulary, the unknown row or the word itself, or is out of order.
    Entry { row: usize, other: u32 },
    /// A lift that is not finite (named).
    NotFinite(&'static str),
}

impl fmt::Display for Invalid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Length(what) => write!(f, "{what}: a length that does not fit the vocabulary"),
            Self::Limit { limit, entries } => write!(f, "{entries} entries; the limit is {limit}"),
            Self::Class { row } => write!(f, "word {row} has a class outside the class table"),
            Self::Starts => write!(f, "the entries' starts are not in order"),
            Self::Evidence { row } => write!(f, "word {row} cannot give evidence"),
            Self::Entry { row, other } => write!(f, "word {row}: entry for row {other}"),
            Self::NotFinite(what) => write!(f, "{what}: a value that is not finite"),
        }
    }
}

impl std::error::Error for Invalid {}

/// See the module documentation. Made only from checked [`Parts`].
#[derive(Clone, Debug, PartialEq)]
pub struct WordAssociations {
    parts: Parts,
    classes: usize,
}

impl WordAssociations {
    pub fn new(parts: Parts) -> Result<Self, Invalid> {
        let v = parts.class.len();
        let classes = parts.class_lift.len().isqrt();
        if v == 0 || parts.evidence.len() != v {
            return Err(Invalid::Length("evidence"));
        }
        if parts.starts.len() != v + 1 {
            return Err(Invalid::Length("starts"));
        }
        if classes == 0 || classes * classes != parts.class_lift.len() {
            return Err(Invalid::Length("class lift"));
        }
        if parts.entries.len() > parts.limit {
            return Err(Invalid::Limit {
                limit: parts.limit,
                entries: parts.entries.len(),
            });
        }
        if let Some(row) = parts.class.iter().position(|&c| usize::from(c) >= classes) {
            return Err(Invalid::Class { row });
        }
        if parts.class_lift.iter().any(|x| !x.is_finite()) {
            return Err(Invalid::NotFinite("class lift"));
        }
        if parts.entries.iter().any(|e| !e.lift.is_finite()) {
            return Err(Invalid::NotFinite("lift"));
        }
        let ordered = parts.starts.windows(2).all(|s| s[0] <= s[1]);
        let last = parts.starts[v] as usize;
        if parts.starts[0] != 0 || !ordered || last != parts.entries.len() {
            return Err(Invalid::Starts);
        }
        let table = Self { parts, classes };
        for row in 0..v {
            table.check_row(row)?;
        }
        Ok(table)
    }

    fn check_row(&self, row: usize) -> Result<(), Invalid> {
        let entries = self.related(row as u32);
        let unknown = self.parts.unknown == Some(row as u32);
        if (self.parts.evidence[row] && unknown)
            || (!self.parts.evidence[row] && !entries.is_empty())
        {
            return Err(Invalid::Evidence { row });
        }
        let mut last = None;
        for e in entries {
            if self.pair(row as u32, e.row).is_none() || last >= Some(e.row) {
                return Err(Invalid::Entry { row, other: e.row });
            }
            last = Some(e.row);
        }
        Ok(())
    }

    /// The two words' places when `row` gives evidence about `other`.
    fn pair(&self, row: u32, other: u32) -> Option<(usize, usize)> {
        let (a, b) = (row as usize, other as usize);
        let evidence = self.parts.evidence.get(a).copied().unwrap_or(false);
        let word = b < self.parts.class.len() && self.parts.unknown != Some(other);
        (evidence && word && a != b).then_some((a, b))
    }

    /// The entries of word `row`, by the other word's row. Empty for a word without entries, and for a row that is no
    /// word.
    pub fn related(&self, row: u32) -> &[Related] {
        let at = |i: usize| self.parts.starts.get(i).map(|&s| s as usize);
        match (at(row as usize), at(row as usize + 1)) {
            (Some(from), Some(to)) => &self.parts.entries[from..to],
            _ => &[],
        }
    }

    /// The lift of the two words' classes: the value of a pair without an entry, given for any pair. None when `row`
    /// gives no evidence, or when `other` is the same word, the shared unknown row or no word.
    pub fn unlisted(&self, row: u32, other: u32) -> Option<f64> {
        let (a, b) = self.pair(row, other)?;
        let class = |i: usize| usize::from(self.parts.class[i]);
        Some(self.parts.class_lift[class(a) * self.classes + class(b)])
    }

    pub fn classes(&self) -> usize {
        self.classes
    }

    pub fn parts(&self) -> &Parts {
        &self.parts
    }
}

#[cfg(test)]
#[path = "word_associations_tests.rs"]
mod tests;
