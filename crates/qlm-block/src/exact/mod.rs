//! **Exact-context memory.** Corpus statistics over exact token contexts: per-order count tables
//! built from a token stream, read as an interpolated Kneser-Ney distribution.
//!
//! The tables are a graph of exact contexts (a context node, its next tokens and their counts);
//! nothing is learned beyond counting. For orders k = 1..=N, rows are (context of k - 1 tokens,
//! next token, count), sorted by (context, next):
//! - order N counts every occurrence of the N-gram in the stream;
//! - lower orders hold **continuation counts**: the number of distinct tokens seen immediately
//!   before the k-gram (its distinct left extensions among the (k + 1)-grams). A k-gram that only
//!   occurs at a document start has no left extension. Only the unigram keeps such zero rows.
//!
//! The distribution for a history h (only its last N - 1 tokens matter) starts from the
//! smoothed unigram p_1(w) ∝ n_1(w) + floor and, for each context length L = 1..=N - 1 whose
//! context (the last L tokens of h) has rows in order L + 1, interpolates
//! p_{L+1}(w) = max(n(w) - D, 0) / T + (D · types / T) · p_L(w),
//! with T the sum of the context's counts and `types` its number of positive counts.
//! Stored zero rows carry no evidence and receive no discount. A context with no rows, or whose counts sum to 0, leaves p_L unchanged. One
//! discount D is used at every order.
//!
//! Context keys pack the context's tokens at [`ExactMemory::bits`] bits each, oldest token most
//! significant, so (N - 1) · bits must fit in 64 bits.
//!
//! Reference: `q-lm-arch/v6/ngram5.py` (`build` and `NGram5.dist`; there N = 5, D = 0.75,
//! floor = 0.01 and 14-bit keys). The frozen reference can include zero-count prefix rows above order one.

mod build;
mod operator;
mod preceding;

pub use build::count_rows;
pub use operator::{ExactMixConfig, ExactMixStep, ExactReading, EXACT_MIX_SEMANTICS};
pub use preceding::Preceding;

/// The memory's parameters, all supplied by the caller.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExactConfig {
    /// The largest n-gram order N (contexts of up to N - 1 tokens); at least 1.
    pub order: usize,
    /// The absolute discount D, in [0, 1].
    pub discount: f64,
    /// Added to every unigram count before normalising (keeps unseen tokens possible); >= 0, and
    /// > 0 when some token has no count.
    pub floor: f64,
}

/// One order's rows, sorted by (context key, next token).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OrderRows {
    pub ctx: Vec<u64>,
    pub next: Vec<u32>,
    pub count: Vec<u32>,
}

impl OrderRows {
    pub fn len(&self) -> usize {
        self.ctx.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ctx.is_empty()
    }
    /// The row range of context `key` (empty when the context was never seen).
    pub fn range(&self, key: u64) -> std::ops::Range<usize> {
        let a = self.ctx.partition_point(|&c| c < key);
        let b = a + self.ctx[a..].partition_point(|&c| c == key);
        a..b
    }
}

/// What the memory knows about one context length of a history.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContextEvidence {
    /// Context length L (tokens); the rows are order L + 1's.
    pub length: usize,
    /// Distinct next tokens with positive counts.
    pub types: usize,
    /// Sum of the rows' counts.
    pub total: u64,
}

/// Count tables of orders 1..=N and the smoothed unigram.
#[derive(Clone, Debug, PartialEq)]
pub struct ExactMemory {
    config: ExactConfig,
    vocab: usize,
    bits: u32,
    orders: Vec<OrderRows>,
    unigram: Vec<f64>,
}

/// Bits per token for a vocabulary of `vocab` ids (at least 1).
pub fn key_bits(vocab: usize) -> u32 {
    (usize::BITS - (vocab.max(2) - 1).leading_zeros()).max(1)
}

/// A corpus is validated before allocating any count tables.
#[derive(Debug, PartialEq, Eq)]
pub enum DocumentError {
    Config(String),
    Tables(String),
    Capacity,
    /// The caller asked to stop. No table is returned.
    Cancelled,
    Token {
        document: usize,
        offset: usize,
        id: u32,
        vocab: usize,
    },
}

impl std::fmt::Display for DocumentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Config(msg) | Self::Tables(msg) => f.write_str(msg),
            Self::Capacity=>f.write_str("exact memory corpus exceeds u32 count capacity"),
            Self::Cancelled=>f.write_str("cancelled"),
            Self::Token {document, offset, id, vocab} => write!(
                f,
                "token {id} outside the vocabulary 0..{vocab} at document {document}, offset {offset}"
            ),
        }
    }
}
impl std::error::Error for DocumentError {}

impl ExactMemory {
    /// Count tables from a token stream (every id below `vocab`). The stream is taken as one
    /// sequence: separators (e.g. END between sentences) are ordinary tokens the caller inserts.
    /// Identical to one document, including on the frozen B2Y and N0a-r2x
    /// tables, which contain no zero continuation rows.
    pub fn build(tokens: &[u32], vocab: usize, config: ExactConfig) -> Result<Self, String> {
        Self::build_documents(&[tokens], vocab, config).map_err(|e| e.to_string())
    }

    /// Each slice is an independent document including any caller-supplied
    /// prefix and sentence delimiters. No window can cross a slice boundary.
    /// Omit zero-continuation rows above the unigram. They cannot contribute
    /// a discount, even alongside positive counts for the same context.
    pub fn build_documents(
        docs: &[&[u32]],
        vocab: usize,
        config: ExactConfig,
    ) -> Result<Self, DocumentError> {
        Self::build_documents_until(docs, vocab, config, &|| false)
    }

    /// [`ExactMemory::build_documents`] that asks `cancel` before every order and every part of its sort.
    pub fn build_documents_until(
        docs: &[&[u32]],
        vocab: usize,
        config: ExactConfig,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Self, DocumentError> {
        check_config(&config, vocab).map_err(DocumentError::Config)?;
        docs.iter().try_fold(0u32, |total, doc| {
            let size = u32::try_from(doc.len()).map_err(|_| DocumentError::Capacity)?;
            total.checked_add(size).ok_or(DocumentError::Capacity)
        })?;
        for (document, doc) in docs.iter().enumerate() {
            if let Some((offset, &id)) = doc.iter().enumerate().find(|(_, t)| **t as usize >= vocab)
            {
                return Err(DocumentError::Token {
                    document,
                    offset,
                    id,
                    vocab,
                });
            }
        }
        let orders = build::document_rows(docs, config.order, key_bits(vocab), cancel)
            .ok_or(DocumentError::Cancelled)?;
        Self::from_tables(vocab, config, orders).map_err(DocumentError::Tables)
    }

    /// A memory from its tables (as [`ExactMemory::tables`] gives them, or from the reference's
    /// arrays): `orders[k - 1]` is order k, sorted by (context, next), with no repeated row and
    /// keys of [`key_bits`]`(vocab)` bits per token.
    pub fn from_tables(
        vocab: usize,
        config: ExactConfig,
        orders: Vec<OrderRows>,
    ) -> Result<Self, String> {
        check_config(&config, vocab)?;
        if orders.len() != config.order {
            return Err(format!(
                "{} order tables for order {}",
                orders.len(),
                config.order
            ));
        }
        let bits = key_bits(vocab);
        for (i, o) in orders.iter().enumerate() {
            let k = i + 1;
            if o.next.len() != o.len() || o.count.len() != o.len() {
                return Err(format!("order {k}: columns differ in length"));
            }
            let width = bits as usize * (k - 1);
            for r in 0..o.len() {
                if o.next[r] as usize >= vocab {
                    return Err(format!("order {k}: next token {} outside", o.next[r]));
                }
                if width < 64 && o.ctx[r] >> width != 0 {
                    return Err(format!("order {k}: context key wider than {k} - 1 tokens"));
                }
                // Width alone admits unused bit patterns when the vocabulary
                // is not a power of two. No history can address such a row.
                let mask = (1u64 << bits) - 1;
                if !vocab.is_power_of_two() || vocab == 1 {
                    let mut key = o.ctx[r];
                    while key != 0 {
                        if key & mask >= vocab as u64 {
                            return Err(format!(
                                "order {k}: context token outside vocabulary at row {r}"
                            ));
                        }
                        key >>= bits;
                    }
                }
                if r > 0 && (o.ctx[r - 1], o.next[r - 1]) >= (o.ctx[r], o.next[r]) {
                    return Err(format!("order {k}: rows not sorted and unique at row {r}"));
                }
            }
        }
        let counts = orders[0]
            .next
            .iter()
            .zip(&orders[0].count)
            .map(|(&w, &c)| (w as usize, f64::from(c)));
        let unigram = crate::select::smoothed_outcomes(
            vocab,
            config.floor,
            counts,
            crate::maths::Total::InOrder,
        )?
        .ok_or("the unigram has no mass (empty tables and floor 0)")?;
        Ok(ExactMemory {
            config,
            vocab,
            bits,
            orders,
            unigram,
        })
    }

    pub fn config(&self) -> ExactConfig {
        self.config
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    /// Bits per token in the context keys.
    pub fn bits(&self) -> u32 {
        self.bits
    }
    /// The tables, order 1 first.
    pub fn tables(&self) -> &[OrderRows] {
        &self.orders
    }

    /// Which of the ids `0..n` are attested after `prev`: an order-2 row (context `prev`, next id) with a count
    /// above zero. With no `prev` (a story's start) every id counts as attested, so a term reaching only the
    /// unattested ones reaches none (engine requirement 34, `unattested_after_prev`). A `prev` outside the
    /// vocabulary has no rows: nothing is attested after it.
    pub fn attested_after(&self, prev: Option<usize>, n: usize) -> Vec<bool> {
        let Some(p) = prev else {
            return vec![true; n];
        };
        let mut out = vec![false; n];
        let key = u32::try_from(p).ok().and_then(|p| self.key(&[p], 1));
        if let (Some(o2), Some(key)) = (self.orders.get(1), key) {
            for i in o2.range(key) {
                if o2.count[i] > 0 {
                    if let Some(f) = out.get_mut(o2.next[i] as usize) {
                        *f = true;
                    }
                }
            }
        }
        out
    }
    /// The smoothed unigram p_1.
    pub fn unigram(&self) -> &[f64] {
        &self.unigram
    }
    /// Bytes held by the tables and the unigram (16 per row: key 8, next 4, count 4).
    pub fn nbytes(&self) -> usize {
        self.orders.iter().map(|o| o.len() * 16).sum::<usize>() + self.vocab * 8
    }

    /// The key of the last `length` tokens. Reject a missing or invalid
    /// suffix and a suffix that cannot be represented without truncation.
    pub fn key(&self, history: &[u32], length: usize) -> Option<u64> {
        if length == 0 {
            return Some(0);
        }
        if length > 64 / self.bits as usize || history.len() < length {
            return None;
        }
        self.keys(history).nth(length - 1)
    }

    // Extend the previous key by one older token. A missing symbol ends
    // the walk. Every longer context would also have contained it.
    fn keys<'a>(&'a self, history: &'a [u32]) -> impl Iterator<Item = u64> + 'a {
        history
            .iter()
            .rev()
            .take(64 / self.bits as usize)
            .enumerate()
            .scan(0, |key, (i, &t)| {
                if t as usize >= self.vocab {
                    return None;
                }
                *key |= u64::from(t) << (i * self.bits as usize);
                Some(*key)
            })
    }

    /// One address and one count scan per suffix. Keep the exact count
    /// for gate evidence and the original ordered float sum for discounting.
    fn contexts<'a>(
        &'a self,
        history: &'a [u32],
    ) -> impl Iterator<Item = (ContextEvidence, std::ops::Range<usize>, f64)> + 'a {
        self.orders
            .iter()
            .enumerate()
            .skip(1)
            .zip(self.keys(history))
            .map(|((length, o), key)| {
                let rows = o.range(key);
                let mut evidence = ContextEvidence {
                    length,
                    types: 0,
                    total: 0,
                };
                let mut mass = 0.;
                for &count in &o.count[rows.clone()] {
                    evidence.types += usize::from(count > 0);
                    evidence.total += u64::from(count);
                    mass += f64::from(count);
                }
                (evidence, rows, mass)
            })
    }

    /// Contexts available to a gate, including unobserved suffixes.
    pub fn evidence(&self, history: &[u32]) -> Vec<ContextEvidence> {
        self.contexts(history).map(|(e, _, _)| e).collect()
    }

    /// The interpolated Kneser-Ney distribution of the next token after `history` (a full
    /// probability vector over the vocabulary, summing to 1). Errors on a token outside the
    /// vocabulary.
    pub fn dist(&self, history: &[u32]) -> Result<Vec<f64>, String> {
        self.dist_recorded(history, |_| {}, |_, _, _, _| {})
    }

    pub(crate) fn dist_recorded(
        &self,
        history: &[u32],
        mut observe: impl FnMut(ContextEvidence),
        mut record: impl FnMut(usize, u32, u64, f64),
    ) -> Result<Vec<f64>, String> {
        if let Some(&t) = history.iter().find(|&&t| t as usize >= self.vocab) {
            return Err(format!("history token {t} outside the vocabulary"));
        }
        let mut p = self.unigram.clone();
        let d = self.config.discount;
        for (e, r, tot) in self.contexts(history) {
            observe(e);
            if tot <= 0.0 {
                continue;
            }
            let l = e.length;
            let o = &self.orders[l];
            let back = d * e.types as f64 / tot;
            for x in p.iter_mut() {
                *x *= back;
            }
            for i in r {
                if o.count[i] == 0 {
                    continue;
                }
                record(l, o.next[i], o.count[i] as u64, back);
                p[o.next[i] as usize] += (o.count[i] as f64 - d).max(0.0) / tot;
            }
        }
        Ok(p)
    }
}

fn check_config(c: &ExactConfig, vocab: usize) -> Result<(), String> {
    if c.order == 0 {
        return Err("order must be at least 1".into());
    }
    if vocab == 0 || vocab > u32::MAX as usize {
        return Err(format!("vocabulary size {vocab} outside 1..=2^32 - 1"));
    }
    if !(0.0..=1.0).contains(&c.discount) {
        return Err(format!("discount {} outside [0, 1]", c.discount));
    }
    if !(c.floor >= 0.0 && c.floor.is_finite()) {
        return Err(format!("floor {} must be finite and >= 0", c.floor));
    }
    let width = (key_bits(vocab) as usize).saturating_mul(c.order - 1);
    if width > 64 {
        return Err(format!(
            "contexts of {} tokens at {} bits need {width} > 64 key bits",
            c.order - 1,
            key_bits(vocab)
        ));
    }
    Ok(())
}
