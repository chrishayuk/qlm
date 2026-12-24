//! The executable section owns a single sorted key table. Counts stay
//! aligned by row for inspection and the historical content ID. Neither
//! the read nor the application of a proposal needs a source flag.
use super::read::{Columns, ReadTables, Tables};
use crate::select::{finite_nonneg, Rates};

#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedRead(pub(crate) Tables<Weights>);

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Weights {
    rates: Rates<i64>,
    sources: Box<[Source]>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Source {
    pub fields: u8,
    pub counts: [f64; 2],
}

const TOTAL: u8 = 1;
const HITS: u8 = 2;
const FIT: u8 = 4;

impl Source {
    pub fn column(self, column: usize, weight: f64) -> Option<f64> {
        (self.fields & (1 << column) != 0).then(|| [self.counts[0], self.counts[1], weight][column])
    }
    fn verify(self, weight: f64, a: f64, b: f64) -> Result<(), String> {
        if !(1..=7).contains(&self.fields) {
            return Err("bad slot source flags".into());
        }
        for (i, &v) in self.counts.iter().enumerate() {
            finite_nonneg(v, "count")?;
            if self.fields & (1 << i) == 0 && v.to_bits() != 0 {
                return Err("unmarked slot count".into());
            }
        }
        if self.fields & FIT != 0 {
            if !(0.0..=1.0).contains(&weight) {
                return Err("fitted slot weight outside [0,1]".into());
            }
        } else if crate::select::rate(self.counts[1], self.counts[0], a, b).to_bits()
            != weight.to_bits()
        {
            return Err("slot weight disagrees with its counts".into());
        }
        Ok(())
    }
}

impl ReadTables {
    /// Consume editable columns, including legacy files, at the model boundary.
    pub fn resolve(self) -> Result<ResolvedRead, String> {
        self.check()?;
        let rates = self.rates()?;
        let sources = rates
            .rows(self.context)
            .map(|(k, _)| {
                let present = |column: &std::collections::HashMap<_, _>, bit| {
                    if column.contains_key(k) {
                        bit
                    } else {
                        0
                    }
                };
                Source {
                    fields: present(&self.n, TOTAL)
                        | present(&self.hit, HITS)
                        | present(&self.lam, FIT),
                    counts: [
                        self.n.get(k).copied().unwrap_or(0.),
                        self.hit.get(k).copied().unwrap_or(0.),
                    ],
                }
            })
            .collect();
        Ok(ResolvedRead(self.with_gate(Weights { rates, sources })))
    }
}

impl ResolvedRead {
    /// Read resolved data directly. Counts prove the original statistical
    /// identity, without being used to select or replace a loaded weight.
    pub(crate) fn load(
        metadata: Tables<()>,
        keys: &[i64],
        weights: &[f64],
        sources: Box<[Source]>,
    ) -> Result<Self, String> {
        let metadata = metadata.with_gate(Columns::default());
        metadata.check()?;
        if sources.len() != weights.len() {
            return Err("slot source length".into());
        }
        for (src, &w) in sources.iter().zip(weights) {
            src.verify(w, metadata.a, metadata.b)?;
        }
        let rates = Rates::load((metadata.a, metadata.b), metadata.context, keys, weights)?;
        Ok(Self(metadata.with_gate(Weights { rates, sources })))
    }

    pub fn weight(&self, key: &[i64]) -> f64 {
        self.0.gate.rates.at(Some(key))
    }

    pub(crate) fn rows(&self) -> impl ExactSizeIterator<Item = (&[i64], f64, Source)> {
        self.0
            .gate
            .rates
            .rows(self.0.context)
            .zip(&self.0.gate.sources)
            .map(|((k, w), &s)| (k, w, s))
    }

    /// Recover even explicit zeroes, hit-only rows and masked statistics.
    pub fn observations(&self) -> ReadTables {
        let mut out = Columns::default();
        for (key, w, src) in self.rows() {
            for (i, c) in [&mut out.n, &mut out.hit, &mut out.lam]
                .into_iter()
                .enumerate()
            {
                if let Some(x) = src.column(i, w) {
                    c.insert(key.to_vec(), x);
                }
            }
        }
        self.0.clone().with_gate(out)
    }
}
