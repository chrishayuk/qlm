//! **Counted gate.** A context-dependent mixture weight λ estimated by counting: how often, in
//! a context, the next word was one a read could give. Keys are the caller's: a fixed-width
//! tuple of words (the research uses the last two words and the question-type words); the
//! tables are data, counted by the caller from independent text.
//!
//! λ(key) = (h + s·λc) / (n + s), with λc = (hc + a) / (nc + a + b) the estimate of the coarser
//! key (the first `coarse_len` components), whose counts are the sums over the fine keys that
//! share it: a hierarchical back-off. Whether a read applies is the selection contract's decision
//! ([`crate::cycle::selection`]), with the reading's own `min_lam` (the numeric read's configuration).
//!
//! **Storage.** Each component is a symbol id: [`NO_WORD`] (no word there, e.g. before the
//! start), [`PAD`] (a key shorter than the width ends with it), or an interned word. The pool
//! of words is data in the table: it starts with the caller's base vocabulary in id order (word
//! id i is symbol i + 2), then every other word the counts mention (spelled words, numbers).
//! A key packs its symbols into one u64 (`64 / width` bits each, first component highest), so
//! the fine counts (key, n, hits) and compiled primary rates (prefix, rate) use bisection,
//! 16 bytes an entry. Counts are integers below 2^32.
//!
//! Reference: `q-lm-arch/v6/numread.py` (`NumReadBackend.lam`, `lam_bool`).

use crate::select::{backoff, Observation, Rates};
use std::collections::HashMap;

/// Symbol of "no word" in a key component.
pub const NO_WORD: u32 = 0;
/// Symbol that pads a key shorter than the gate's width.
pub const PAD: u32 = 1;
const FIRST_WORD: u32 = 2;

/// The gate's parameters (no defaults: the caller states them).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GateParams {
    /// Prior hits and misses of the coarse estimate.
    pub a: f64,
    pub b: f64,
    /// Strength of the coarse estimate as a prior on the fine one.
    pub s: f64,
    /// Components of a key (1 to 8).
    pub width: usize,
    /// Components of the coarse key (at most `width`).
    pub coarse_len: usize,
    /// The section's recorded floor: validated and hashed into the step's identity, never used to decide (the numeric
    /// read's configuration `min_lam` is the one its selection uses). Kept for parity of identity; its migration and
    /// deletion condition are stated in [`crate::cycle::selection`] ("Dead parameters kept for identity").
    pub min_lam: f64,
}

/// One table: sorted packed keys and their counts.
#[derive(Clone, Debug, Default, PartialEq)]
struct Counts {
    keys: Vec<u64>,
    n: Vec<u32>,
    hit: Vec<u32>,
}

impl Counts {
    fn from_map(m: HashMap<u64, (u64, u64)>) -> Result<Counts, String> {
        let mut e: Vec<(u64, (u64, u64))> = m.into_iter().collect();
        e.sort_unstable_by_key(|x| x.0);
        let fit = |x: u64| u32::try_from(x).map_err(|_| format!("count {x} exceeds u32"));
        let mut c = Counts::default();
        for (k, (n, h)) in e {
            c.keys.push(k);
            c.n.push(fit(n)?);
            c.hit.push(fit(h)?);
        }
        Ok(c)
    }
    fn get(&self, k: u64) -> (f64, f64) {
        match self.keys.binary_search(&k) {
            Ok(i) => (self.n[i] as f64, self.hit[i] as f64),
            Err(_) => (0.0, 0.0),
        }
    }
    fn nbytes(&self) -> usize {
        self.keys.len() * (8 + 4 + 4)
    }
}

/// A key component as the caller gives it: a word, or no word.
pub type Word<'a> = Option<&'a str>;

/// Counts: key → (occurrences, hits), with the word pool.
#[derive(Clone, Debug, PartialEq)]
pub struct CountedGate {
    params: GateParams,
    bits: u32,
    words: Vec<String>,
    index: HashMap<String, u32>,
    fine: Counts,
    coarse: Rates<u64>,
}

impl CountedGate {
    /// From (key, n, hits) entries, keys as words (shorter than `width`: padded); `vocab` is
    /// the base vocabulary in id order (it may be empty). The coarse counts are summed from
    /// the fine ones; repeated keys add.
    pub fn from_counts<'a>(
        vocab: &[String],
        entries: impl IntoIterator<Item = (Vec<Word<'a>>, u64, u64)>,
        params: GateParams,
    ) -> Result<Self, String> {
        let mut g = Self::empty(params)?;
        for w in vocab {
            g.intern(w)?;
        }
        let mut fine: HashMap<u64, (u64, u64)> = HashMap::new();
        let mut coarse: HashMap<u64, (u64, u64)> = HashMap::new();
        for (k, n, h) in entries {
            if h > n {
                return Err(format!("counts of {k:?}: {h} hits of {n}"));
            }
            let ids = (k.iter())
                .map(|w| w.map_or(Ok(NO_WORD), |w| g.intern(w)))
                .collect::<Result<Vec<u32>, String>>()?;
            let key = g.pack(ids.into_iter())?;
            let c = coarse.entry(g.coarse_of(key)).or_default();
            c.0 += n;
            c.1 += h;
            let f = fine.entry(key).or_default();
            f.0 += n;
            f.1 += h;
        }
        g.fine = Counts::from_map(fine)?;
        g.set_coarse(coarse)?;
        Ok(g)
    }

    fn empty(params: GateParams) -> Result<Self, String> {
        let p = params;
        let ok = p.a >= 0.0 && p.b >= 0.0 && p.a + p.b > 0.0 && p.s > 0.0 && p.min_lam >= 0.0;
        if !ok {
            return Err("a, b >= 0 with a + b > 0, s > 0 and min_lam >= 0".into());
        }
        if !(1..=8).contains(&p.width) || p.coarse_len > p.width {
            return Err("1 <= width <= 8 and coarse_len <= width".into());
        }
        Ok(CountedGate {
            params,
            bits: 64 / p.width as u32,
            words: Vec::new(),
            index: HashMap::new(),
            fine: Counts::default(),
            coarse: Rates::empty((p.a, p.b)),
        })
    }

    /// From its persisted form ([`CountedGate::pool`], [`CountedGate::fine_counts`]): the word
    /// pool in symbol order (distinct words) and the fine keys, strictly increasing, with
    /// their counts. The coarse counts are summed from the fine ones, as [`CountedGate::from_counts`]
    /// sums them.
    pub fn from_packed(
        pool: &[String],
        keys: Vec<u64>,
        n: Vec<u32>,
        hit: Vec<u32>,
        params: GateParams,
    ) -> Result<Self, String> {
        let mut g = Self::empty(params)?;
        for w in pool {
            if g.index.contains_key(w) {
                return Err(format!("the word pool repeats {w:?}"));
            }
            g.intern(w)?;
        }
        if keys.len() != n.len() || keys.len() != hit.len() {
            return Err(format!(
                "{} keys, {} counts and {} hit counts",
                keys.len(),
                n.len(),
                hit.len()
            ));
        }
        if keys.windows(2).any(|w| w[0] >= w[1]) {
            return Err("keys must be strictly increasing".into());
        }
        let top = FIRST_WORD as u64 + g.words.len() as u64;
        let mask = if g.bits == 64 {
            u64::MAX
        } else {
            (1u64 << g.bits) - 1
        };
        let mut coarse: HashMap<u64, (u64, u64)> = HashMap::new();
        for (i, &k) in keys.iter().enumerate() {
            if hit[i] > n[i] {
                return Err(format!("key {k:#x}: {} hits of {}", hit[i], n[i]));
            }
            let w = g.params.width as u32;
            if (0..w).any(|c| {
                let shift = (w - 1 - c) * g.bits;
                (if shift >= 64 { 0 } else { k >> shift }) & mask >= top
            }) || (g.bits < 64 && w * g.bits < 64 && k >> (w * g.bits) != 0)
            {
                return Err(format!("key {k:#x} names a symbol outside the pool"));
            }
            let c = coarse.entry(g.coarse_of(k)).or_default();
            c.0 += n[i] as u64;
            c.1 += hit[i] as u64;
        }
        g.set_coarse(coarse)?;
        g.fine = Counts { keys, n, hit };
        Ok(g)
    }

    /// The word pool, in symbol order (word symbol i + 2 is `pool()[i]`).
    pub fn pool(&self) -> &[String] {
        &self.words
    }

    /// The fine table: keys (strictly increasing), occurrences and hits.
    pub fn fine_counts(&self) -> (&[u64], &[u32], &[u32]) {
        (&self.fine.keys, &self.fine.n, &self.fine.hit)
    }

    fn intern(&mut self, w: &str) -> Result<u32, String> {
        if let Some(&i) = self.index.get(w) {
            return Ok(i);
        }
        let i = FIRST_WORD + self.words.len() as u32;
        if self.bits < 32 && i >= (1u32 << self.bits) {
            return Err(format!(
                "more than {} words for {}-bit key components",
                (1u64 << self.bits) - 2,
                self.bits
            ));
        }
        self.words.push(w.to_string());
        self.index.insert(w.to_string(), i);
        Ok(i)
    }

    /// Pack symbol ids, padded to the width with [`PAD`].
    fn pack(&self, ids: impl ExactSizeIterator<Item = u32>) -> Result<u64, String> {
        let (w, b) = (self.params.width, self.bits);
        if ids.len() > w {
            return Err(format!("a key of {} components for width {w}", ids.len()));
        }
        let mut ids = ids.fuse();
        let mut k = 0u64;
        for _ in 0..w {
            let s = ids.next().unwrap_or(PAD) as u64;
            if b < 64 && s >> b != 0 {
                return Err(format!("symbol {s} does not fit {b} bits"));
            }
            k = if b == 64 { s } else { (k << b) | s };
        }
        Ok(k)
    }

    fn set_coarse(&mut self, coarse: HashMap<u64, (u64, u64)>) -> Result<(), String> {
        // Coarse totals still obey the persisted count bounds even though
        // only their calibrated weights survive construction.
        // A rejected model reports the first overflow in sorted key order.
        if let Some((_, &(n, _))) = coarse
            .iter()
            .filter(|(_, (n, _))| *n > u64::from(u32::MAX))
            .min_by_key(|(key, _)| *key)
        {
            return Err(format!("count {n} exceeds u32"));
        }
        self.coarse = Rates::compile(
            (self.params.a, self.params.b),
            coarse.into_iter().map(|(k, (n, h))| {
                (
                    [k],
                    Observation {
                        total: n as f64,
                        hits: h as f64,
                        fitted: None,
                    },
                )
            }),
        )?;
        Ok(())
    }

    fn coarse_of(&self, key: u64) -> u64 {
        let drop = (self.params.width - self.params.coarse_len) as u32 * self.bits;
        if drop >= 64 {
            0
        } else {
            (key >> drop) << drop
        }
    }

    pub fn params(&self) -> GateParams {
        self.params
    }

    /// The symbol of a word, if the pool has it.
    pub fn symbol(&self, w: Word<'_>) -> Option<u32> {
        match w {
            None => Some(NO_WORD),
            Some(w) => self.index.get(w).copied(),
        }
    }

    // A missing symbol invalidates every prefix containing it. Distinguish
    // that from a known NO_WORD and from the padding of a short input.
    fn estimate(&self, symbols: impl ExactSizeIterator<Item = Option<u32>>) -> Result<f64, String> {
        let width = self.params.width;
        let mut known = width;
        let packed = self.pack(symbols.enumerate().map(|(i, id)| {
            id.unwrap_or_else(|| {
                known = known.min(i);
                PAD
            })
        }))?;
        let key = (known == width).then_some(packed);
        let coarse = (known >= self.params.coarse_len).then(|| self.coarse_of(packed));
        let primary = self.coarse.at(coarse.as_ref().map(std::slice::from_ref));
        let (n, hits) = key.map_or((0., 0.), |k| self.fine.get(k));
        // Even a missing fine address must execute the original arithmetic.
        Ok(backoff(hits, n, self.params.s, primary))
    }

    /// λ of a key given as symbol ids (unseen keys back off to their coarse key, then to
    /// a / (a + b)). Errors only for a malformed key.
    pub fn lam_ids(&self, ids: &[u32]) -> Result<f64, String> {
        self.estimate(ids.iter().copied().map(Some))
    }

    /// λ of a key given as words. A word outside the pool is in no counted key: the key is
    /// unseen, and so is its coarse key if the word is among the first `coarse_len`.
    pub fn lam(&self, key: &[Word<'_>]) -> Result<f64, String> {
        self.words(key.iter().copied())
    }

    pub(crate) fn words<'a>(
        &self,
        key: impl ExactSizeIterator<Item = Word<'a>>,
    ) -> Result<f64, String> {
        self.estimate(key.map(|w| self.symbol(w)))
    }

    /// Fine keys.
    pub fn len(&self) -> usize {
        self.fine.keys.len()
    }
    pub fn is_empty(&self) -> bool {
        self.fine.keys.is_empty()
    }
    /// Words in the pool.
    pub fn n_words(&self) -> usize {
        self.words.len()
    }
    /// Bytes of the tables and the word pool (the pool's strings and index estimated).
    pub fn nbytes(&self) -> usize {
        let pool: usize = self.words.iter().map(|w| 2 * (24 + w.len()) + 12).sum();
        self.fine.nbytes() + self.coarse.bytes() + pool
    }
}
