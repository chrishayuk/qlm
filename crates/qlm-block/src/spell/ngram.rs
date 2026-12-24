//! The character n-gram: interpolated Witten-Bell over character symbols and end-of-word.
//!
//! Contexts are symbol sequences, possibly starting with the begin-of-word marker
//! [`CharNgram::BOW`]; each holds a count vector over the n_sym symbols (end-of-word last).
//! For a word prefix, the history is BOW + prefix, cut to its last order - 1 symbols, and
//! P(s | h) interpolates from the empty context up: p_0 = uniform; for each suffix of h of
//! length j = 0, 1, ... with a table entry (stopping at the first without one),
//! p_j = (c + T · p_{j-1}) / (N + T), with N the context's total count and T its number of
//! distinct symbols.
//!
//! Reference: `q-lm-arch/v6/openvocab.py` (`char_ngram`, `OVBackend.ngram_cond`).

use qlm_wgraph::linalg::pairwise_sum;
use std::collections::HashMap;

/// Witten-Bell character n-gram tables (data).
#[derive(Clone, Debug, PartialEq)]
pub struct CharNgram {
    order: usize,
    n_sym: usize,
    tables: HashMap<Vec<u16>, Vec<f64>>,
}

impl CharNgram {
    /// The begin-of-word context marker.
    pub const BOW: u16 = u16::MAX;

    /// Everything the n-gram holds, into a content hash: its order, its alphabet size and every context's
    /// counts (contexts in sorted order, counts by their bits).
    pub fn content_into(&self, h: &mut qlm_program::template::ContentHasher) {
        h.n(self.order as u64);
        h.n(self.n_sym as u64);
        let mut ctx: Vec<&Vec<u16>> = self.tables.keys().collect();
        ctx.sort_unstable();
        h.n(ctx.len() as u64);
        for c in ctx {
            h.n(c.len() as u64);
            c.iter().for_each(|&k| h.n(k as u64));
            self.tables[c].iter().for_each(|&x| h.f64(x));
        }
    }

    /// Tables from word spellings (symbol sequences, without end-of-word) with weights: every
    /// position of BOW + word + EOW counts its symbol under the contexts of length 0..order-1
    /// that end before it.
    pub fn count(words: &[(Vec<u16>, f64)], order: usize, n_sym: usize) -> Result<Self, String> {
        check(order, n_sym)?;
        let eow = (n_sym - 1) as u16;
        let mut tables: HashMap<Vec<u16>, Vec<f64>> = HashMap::new();
        for (w, n) in words {
            if let Some(&s) = w.iter().find(|&&s| s >= eow) {
                return Err(format!("symbol {s} is not a character symbol"));
            }
            if !(n.is_finite() && *n >= 0.0) {
                return Err(format!("word weight {n} must be finite and >= 0"));
            }
            let mut full: Vec<u16> = vec![Self::BOW];
            full.extend(w);
            for (i, &k) in w.iter().chain(std::iter::once(&eow)).enumerate() {
                let h = &full[..i + 1];
                for j in 0..order {
                    if j > h.len() {
                        break;
                    }
                    let ctx = h[h.len() - j..].to_vec();
                    tables.entry(ctx).or_insert_with(|| vec![0.0; n_sym])[k as usize] += n;
                }
            }
        }
        Ok(CharNgram {
            order,
            n_sym,
            tables,
        })
    }

    /// Tables as given: (context, counts over the n_sym symbols).
    pub fn from_tables(
        order: usize,
        n_sym: usize,
        entries: Vec<(Vec<u16>, Vec<f64>)>,
    ) -> Result<Self, String> {
        check(order, n_sym)?;
        let mut tables = HashMap::with_capacity(entries.len());
        for (ctx, c) in entries {
            if c.len() != n_sym {
                return Err(format!(
                    "context {ctx:?}: {} counts for {n_sym} symbols",
                    c.len()
                ));
            }
            if ctx.len() >= order {
                return Err(format!("context {ctx:?} longer than order - 1"));
            }
            if c.iter().any(|&x| !(x.is_finite() && x >= 0.0)) || c.iter().all(|&x| x == 0.0) {
                return Err(format!("context {ctx:?}: counts must be >= 0, not all 0"));
            }
            if tables.insert(ctx.clone(), c).is_some() {
                return Err(format!("context {ctx:?} repeated"));
            }
        }
        Ok(CharNgram {
            order,
            n_sym,
            tables,
        })
    }

    pub fn order(&self) -> usize {
        self.order
    }
    pub fn n_sym(&self) -> usize {
        self.n_sym
    }
    /// The tables: (context, counts).
    pub fn entries(&self) -> impl Iterator<Item = (&Vec<u16>, &Vec<f64>)> {
        self.tables.iter()
    }
    pub fn len(&self) -> usize {
        self.tables.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tables.is_empty()
    }
    /// Bytes of the count vectors and context symbols.
    pub fn nbytes(&self) -> usize {
        self.tables
            .keys()
            .map(|k| k.len() * 2 + self.n_sym * 8)
            .sum()
    }

    /// P(symbol | BOW + prefix) over the n_sym symbols.
    pub fn cond(&self, prefix: &[u16]) -> Vec<f64> {
        let mut p = vec![0.; self.n_sym];
        self.conditional(prefix, 0, &mut p);
        p
    }

    /// Read a single outcome of the same conditional, without allocating
    /// the other outcomes. Word-start EOW masking still needs the full row.
    pub(crate) fn probability(&self, prefix: &[u16], k: u16) -> f64 {
        let mut p = [0.];
        self.conditional(prefix, k as usize, &mut p);
        p[0]
    }

    fn conditional(&self, prefix: &[u16], first: usize, p: &mut [f64]) {
        // Copy only when the beginning-of-word marker remains in context.
        let keep = self.order - 1;
        let mut initial;
        let h = if prefix.len() >= keep {
            &prefix[prefix.len() - keep..]
        } else {
            initial = Vec::with_capacity(prefix.len() + 1);
            initial.push(Self::BOW);
            initial.extend_from_slice(prefix);
            &initial[..]
        };
        p.fill(1.0 / self.n_sym as f64);
        for j in 0..=h.len() {
            let Some(c) = self.tables.get(&h[h.len() - j..]) else {
                break;
            };
            let n = pairwise_sum(c);
            let t = c.iter().filter(|&&x| x > 0.0).count() as f64;
            for (pi, &ci) in p.iter_mut().zip(&c[first..]) {
                *pi = crate::select::backoff(ci, n, t, *pi);
            }
        }
    }
}

fn check(order: usize, n_sym: usize) -> Result<(), String> {
    if order == 0 {
        return Err("order must be at least 1".into());
    }
    if !(2..u16::MAX as usize).contains(&n_sym) {
        return Err(format!(
            "{n_sym} symbols: at least one character and end-of-word"
        ));
    }
    Ok(())
}

#[test]
fn a_requested_outcome_matches_the_complete_conditional() {
    for order in 1..=5 {
        let table = CharNgram::from_tables(
            order,
            4,
            [
                vec![],
                vec![CharNgram::BOW],
                vec![0],
                vec![1],
                vec![0, 1],
                vec![1, 0, 1],
            ]
            .into_iter()
            .enumerate()
            .filter(|(_, ctx)| ctx.len() < order)
            .map(|(i, ctx)| (ctx, vec![i as f64, 0.125, 1., 0.]))
            .collect(),
        )
        .unwrap();
        let seq = [0, 1, 0, 1, 2, 1, 1];
        for end in 0..=seq.len() {
            let prefix = &seq[..end];
            for (k, p) in table.cond(prefix).into_iter().enumerate() {
                assert_eq!(table.probability(prefix, k as u16).to_bits(), p.to_bits());
            }
        }
    }
}
