//! **Address table (minimal native E3 selection; opt-in model data).** The computation reads' gate weights keyed by
//! features of the working graph instead of by words. A read's weight at a word start is CountedGate's own estimate
//! (counted, class A), looked up under a key of named feature families. The families are read from the graph and the
//! frame by one function ([`NumericStep::features`]), which `invoke_rows` reports too, so the rows a table is fitted
//! on and the inference that reads it cannot disagree. Only families that are known before the read derives are
//! allowed: the weight decides whether it derives.
//!
//! Families (each a key component, as a string, in declared order):
//! - `R`: the records in the read's frame; `Q`: the records in the latest question span ("N" when a record is not
//!   placed in the word stream); `P`: the said values in the frame. Each binned: the largest declared edge at or
//!   below the count (edges strictly increasing from 0).
//! - `K`: the kind of the newest word: "start", "end", "spelled", "number" or "word".
//! - `c1`, `c2`: the acquired class of the word one or two back ("c<k>", "" for a word without a class; no
//!   component before the start), from the table's class map (model data).
//!
//! Absent from a checkpoint: today's word-keyed gates, unchanged.

use crate::{CountedGate, GateParams};
use std::sync::Arc;

/// CountedGate's estimator for an address table's reads: λ = (h + s·λc)/(n + s), λc = (hc + a)/(nc + a + b) over the
/// coarse key (the first `coarse_len` components). Whether a read applies is the selection contract's decision, with the
/// numeric-read configuration's `min_lam` ([`crate::cycle::selection`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AddressEstimator {
    pub a: f64,
    pub b: f64,
    pub s: f64,
    pub coarse_len: usize,
    /// Hashed into the step's identity, never used to decide: a dead parameter kept for identity. Its migration and
    /// deletion condition are in [`crate::cycle::selection`] ("Dead parameters kept for identity").
    pub min_lam: f64,
}

/// The kinds of the newest word (family `K`), in row order.
pub const KINDS: [&str; 5] = ["start", "end", "spelled", "number", "word"];

/// The families a key may use, by name.
pub const ADDRESS_FAMILIES: [&str; 6] = ["R", "Q", "P", "K", "c1", "c2"];

/// The address table: its families, their bins, the class map and one counted table per read.
#[derive(Clone, Debug, PartialEq)]
pub struct AddressTable {
    pub families: Vec<String>,
    /// Per family: the bin edges of a count family (R, Q, P), empty for the others.
    pub bins: Vec<Vec<u64>>,
    /// Per base id: 0 no class, k + 1 class k.
    pub classes: Arc<Vec<u32>>,
    pub value: Arc<CountedGate>,
    pub boolean: Option<Arc<CountedGate>>,
}

/// The features of a word start, as the graph and the frame give them.
#[derive(Clone, Debug, PartialEq)]
pub struct Features {
    pub records: usize,
    /// Records in the latest question span; None when a record is not placed in the word stream.
    pub question: Option<usize>,
    pub said: usize,
    pub kind: &'static str,
    /// Base ids of the words one and two back (None: before the start, or a word outside the base vocabulary).
    pub w1: Option<Option<u32>>,
    pub w2: Option<Option<u32>>,
}

fn counted(f: &str) -> bool {
    matches!(f, "R" | "Q" | "P")
}

impl AddressTable {
    /// A table from its counts (the construction path for model data; [`AddressTable::new`] takes built gates):
    /// `families` and `bins` as for `new`, `classes` each base id's acquired class (None: no class), `value` and
    /// `boolean` the cells `(key, n, h)` of each read (the key's strings as [`AddressTable::key`] forms them), with
    /// CountedGate's estimator `est` (its width is the number of families).
    pub fn from_counts(
        families: Vec<String>,
        bins: Vec<Vec<u64>>,
        classes: &[Option<u32>],
        value: &[(Vec<Option<String>>, u64, u64)],
        boolean: Option<&[(Vec<Option<String>>, u64, u64)]>,
        est: AddressEstimator,
    ) -> Result<Self, String> {
        let p = GateParams {
            a: est.a,
            b: est.b,
            s: est.s,
            width: families.len(),
            coarse_len: est.coarse_len,
            min_lam: est.min_lam,
        };
        let gate = |cells: &[(Vec<Option<String>>, u64, u64)]| {
            let it = (cells.iter())
                .map(|(k, n, h)| (k.iter().map(|x| x.as_deref()).collect::<Vec<_>>(), *n, *h));
            CountedGate::from_counts(&[], it, p)
                .map(Arc::new)
                .map_err(|e| e.to_string())
        };
        let mut map = Vec::with_capacity(classes.len());
        for c in classes {
            map.push(match c {
                None => 0,
                Some(k) => k.checked_add(1).ok_or("a class index out of range")?,
            });
        }
        let (value, boolean) = (gate(value)?, boolean.map(gate).transpose()?);
        let v1 = map.len();
        AddressTable::new(families, bins, Arc::new(map), value, boolean, v1)
    }

    pub fn new(
        families: Vec<String>,
        bins: Vec<Vec<u64>>,
        classes: Arc<Vec<u32>>,
        value: Arc<CountedGate>,
        boolean: Option<Arc<CountedGate>>,
        v1: usize,
    ) -> Result<Self, String> {
        let table = AddressTable {
            families,
            bins,
            classes,
            value,
            boolean,
        };
        table.check(v1)?;
        Ok(table)
    }

    /// Check again at model admission. Public checkpoint fields may
    /// have changed since construction, including the vocabulary.
    pub(in crate::compose) fn check(&self, v1: usize) -> Result<(), String> {
        let Self {
            families,
            bins,
            classes,
            value,
            boolean,
        } = self;
        if families.is_empty() || bins.len() != families.len() {
            return Err("an address table needs its families, each with its bins".into());
        }
        for (i, (f, b)) in families.iter().zip(bins).enumerate() {
            if !ADDRESS_FAMILIES.contains(&f.as_str()) {
                return Err(format!("unknown address family {f:?}"));
            }
            if families[..i].contains(f) {
                return Err(format!("address family {f:?} repeated"));
            }
            match counted(f) {
                true if b.first() != Some(&0) || b.windows(2).any(|w| w[0] >= w[1]) => {
                    return Err(format!(
                        "address family {f:?}: bin edges strictly increasing from 0"
                    ))
                }
                true if b.iter().any(|&x| (x as f64) as u128 != u128::from(x)) => {
                    return Err(format!(
                        "address family {f:?}: bin edge loses precision on the graph"
                    ))
                }
                false if !b.is_empty() => return Err(format!("address family {f:?} has no bins")),
                _ => {}
            }
        }
        if classes.len() != v1 {
            return Err(format!(
                "address class map of {} ids; the vocabulary has {v1}",
                classes.len()
            ));
        }
        for (what, g) in [("value", Some(value)), ("boolean", boolean.as_ref())] {
            if let Some(g) = g {
                if g.params().width != families.len() {
                    return Err(format!(
                        "the {what} address table keys {} components; {} families",
                        g.params().width,
                        families.len()
                    ));
                }
            }
        }
        Ok(())
    }

    /// The key of `f` as a row of numbers, the form the read writes on the graph (one per family): a count's bin
    /// edge, Q unplaced -2, a kind's index in [`KINDS`], a class k + 1 (0: a word without a class), no word -1.
    pub fn row(&self, f: &Features) -> Result<Vec<f64>, String> {
        self.check(self.classes.len())?;
        let class = |w: Option<Option<u32>>| -> Result<f64, String> {
            match w {
                None => Ok(-1.),
                Some(None) => Ok(0.),
                Some(Some(id)) => self
                    .classes
                    .get(id as usize)
                    .map(|&x| f64::from(x))
                    .ok_or_else(|| format!("numeric class id {id} outside vocabulary")),
            }
        };
        let bin = |v: usize, b: &[u64]| {
            b.iter()
                .rev()
                .find(|&&e| e <= v as u64)
                .copied()
                .unwrap_or(0) as f64
        };
        (self.families.iter().zip(&self.bins))
            .map(|(name, b)| {
                Ok(match name.as_str() {
                    "R" => bin(f.records, b),
                    "P" => bin(f.said, b),
                    "Q" => f.question.map_or(-2.0, |q| bin(q, b)),
                    "K" => KINDS
                        .iter()
                        .position(|&k| k == f.kind)
                        .ok_or("unknown numeric kind")? as f64,
                    "c1" => class(f.w1)?,
                    "c2" => class(f.w2)?,
                    _ => return Err(format!("unknown address family {name:?}")),
                })
            })
            .collect()
    }

    pub(super) fn read_key(
        &self,
        g: &qlm_wgraph::Graph,
        n: qlm_wgraph::basics::NodeId,
    ) -> Result<Vec<Option<String>>, String> {
        let row = g
            .types
            .get(super::NUMERIC_READ_KEY)
            .and_then(|t| g.dense(n, t))
            .ok_or("numeric offer is missing its address key")?;
        self.key_of_row(row)
    }

    /// Decode a complete, validated address. Unknown and absent remain distinct.
    pub fn key_of_row(&self, row: &[f64]) -> Result<Vec<Option<String>>, String> {
        self.check(self.classes.len())?;
        if row.len() != self.families.len()
            || !self
                .families
                .iter()
                .zip(&self.bins)
                .zip(row)
                .all(|((family, bins), &x)| match family.as_str() {
                    "K" => x.fract() == 0. && (0.0..KINDS.len() as f64).contains(&x),
                    "c1" | "c2" => x.fract() == 0. && (-1.0..=u32::MAX as f64).contains(&x),
                    "Q" if x == -2. => true,
                    _ => x == 0. || bins.iter().any(|&e| x == e as f64),
                })
        {
            return Err("invalid recorded numeric address key".into());
        }
        Ok((self.families.iter().zip(row))
            .map(|(name, &x)| match (name.as_str(), x) {
                (_, -1.0) => None,
                ("Q", -2.0) => Some("N".to_string()),
                ("K", x) => Some(KINDS[x as usize].to_string()),
                ("c1" | "c2", 0.0) => Some(String::new()),
                ("c1" | "c2", x) => Some(format!("c{}", x as u64 - 1)),
                (_, x) => Some((x as u64).to_string()),
            })
            .collect())
    }

    /// The key of `f`, one component per family (None: no word there).
    pub fn key(&self, f: &Features) -> Result<Vec<Option<String>>, String> {
        self.key_of_row(&self.row(f)?)
    }

    /// A read's weight under `key`: the value read's, or the Boolean read's (None: the table has no Boolean read).
    pub fn lam(&self, key: &[Option<String>], boolean: bool) -> Result<Option<f64>, String> {
        let g = match boolean {
            false => &self.value,
            true => match &self.boolean {
                Some(b) => b,
                None => return Ok(None),
            },
        };
        g.words(key.iter().map(Option::as_deref)).map(Some)
    }
}
