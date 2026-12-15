//! **Exact-context memory.** Corpus statistics over exact token contexts: per-order count tables
//! built from a token stream, read as an interpolated Kneser-Ney distribution.
//!
//! The tables are a graph of exact contexts (a context node, its next tokens and their counts);
//! nothing is learned beyond counting. For orders k = 1..=N, rows are (context of k - 1 tokens,
//! next token, count), sorted by (context, next):
//! - order N counts every occurrence of the N-gram in the stream;
//! - lower orders hold **continuation counts**: the number of distinct tokens seen immediately
//!   before the k-gram (its distinct left extensions among the (k + 1)-grams). A k-gram that only
//!   occurs at the start of the stream keeps a row with count 0.
//!
//! The distribution for a history h (only its last N - 1 tokens matter) starts from the
//! smoothed unigram p_1(w) ∝ n_1(w) + floor and, for each context length L = 1..=N - 1 whose
//! context (the last L tokens of h) has rows in order L + 1, interpolates
//! p_{L+1}(w) = max(n(w) - D, 0) / T + (D · types / T) · p_L(w),
//! with T the sum of the context's counts and `types` its number of rows (rows with count 0
//! included). A context with no rows, or whose counts sum to 0, leaves p_L unchanged. One
//! discount D is used at every order.
//!
//! Context keys pack the context's tokens at [`ExactMemory::bits`] bits each, oldest token most
//! significant, so (N - 1) · bits must fit in 64 bits.
//!
//! **Class keys** ([`KeyClasses`], optional model data): at a chosen offset of the context (1 = the token just before
//! the predicted one) the key holds the token's class from a class table instead of the token, so a context can be
//! a mixed lexical/class tuple (e.g. the word at offset 1, classes at offsets 2..4). The offset counts back from the
//! predicted token, so the context of length L - 1 is the suffix of the context of length L at every order: the
//! nested interpolation and the continuation counts read the same keys. Without class keys every offset is
//! lexical, as before.
//!
//! Reference: `q-lm-arch/v6/ngram5.py` (`build` and `NGram5.dist`; there N = 5, D = 0.75,
//! floor = 0.01 and 14-bit keys). Parity: the tables are equal and `dist` agrees to 1e-12.

mod build;
mod operator;

pub use build::count_rows;
pub use operator::{ExactMixConfig, ExactMixStep, EXACT_LINEAR_SEMANTICS, EXACT_MIX_SEMANTICS};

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
    /// Rows of the context (distinct next tokens).
    pub types: usize,
    /// Sum of the rows' counts.
    pub total: u64,
}

/// Which offsets of a context key hold a class rather than the token: `offsets[i]` is the class table read at
/// offset i + 1 (1 = the token just before the predicted one), None where the token itself is read. Each table maps
/// every token id of the vocabulary to a class id that fits the key's bits per token. Model data: a class map
/// acquired outside the engine, stored with the memory.
#[derive(Clone, Debug, PartialEq)]
pub struct KeyClasses {
    pub offsets: Vec<Option<usize>>,
    pub tables: Vec<Vec<u32>>,
}

impl KeyClasses {
    /// The key's value of token `t` at `offset` (1 = newest).
    fn at(&self, offset: usize, t: u32) -> u32 {
        match self.offsets.get(offset - 1).copied().flatten() {
            Some(j) => self.tables[j][t as usize],
            None => t,
        }
    }

    fn check(&self, order: usize, vocab: usize, bits: u32) -> Result<(), String> {
        if self.offsets.len() != order.saturating_sub(1) {
            return Err(format!(
                "class keys: {} offsets for contexts of {} tokens",
                self.offsets.len(),
                order.saturating_sub(1)
            ));
        }
        for (i, o) in self.offsets.iter().enumerate() {
            if let Some(j) = *o {
                if j >= self.tables.len() {
                    return Err(format!(
                        "class keys: offset {} reads table {j} of {}",
                        i + 1,
                        self.tables.len()
                    ));
                }
            }
        }
        let used = self.offsets.iter().flatten().max().map_or(0, |&j| j + 1);
        if used != self.tables.len() {
            return Err(format!(
                "class keys: {} tables, the offsets read {used}",
                self.tables.len()
            ));
        }
        for (j, t) in self.tables.iter().enumerate() {
            if t.len() != vocab {
                return Err(format!(
                    "class keys: table {j} has {} entries for {vocab} tokens",
                    t.len()
                ));
            }
            if let Some(&c) = t.iter().find(|&&c| bits < 32 && c >> bits != 0) {
                return Err(format!(
                    "class keys: table {j}: class {c} does not fit {bits} bits"
                ));
            }
        }
        Ok(())
    }
}

/// Count tables of orders 1..=N and the smoothed unigram.
#[derive(Clone, Debug, PartialEq)]
pub struct ExactMemory {
    config: ExactConfig,
    vocab: usize,
    bits: u32,
    orders: Vec<OrderRows>,
    unigram: Vec<f64>,
    classes: Option<KeyClasses>,
}

/// Bits per token for a vocabulary of `vocab` ids (at least 1).
pub fn key_bits(vocab: usize) -> u32 {
    (usize::BITS - (vocab.max(2) - 1).leading_zeros()).max(1)
}

impl ExactMemory {
    /// Count tables from a token stream (every id below `vocab`). The stream is taken as one
    /// sequence: separators (e.g. END between sentences) are ordinary tokens the caller inserts.
    pub fn build(tokens: &[u32], vocab: usize, config: ExactConfig) -> Result<Self, String> {
        Self::build_keyed(tokens, vocab, config, None)
    }

    /// [`ExactMemory::build`] with class keys (None: every offset lexical).
    pub fn build_keyed(
        tokens: &[u32],
        vocab: usize,
        config: ExactConfig,
        classes: Option<KeyClasses>,
    ) -> Result<Self, String> {
        check_config(&config, vocab)?;
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(format!("token {t} outside the vocabulary 0..{vocab}"));
        }
        let bits = key_bits(vocab);
        let classes = lexical_as_none(classes);
        if let Some(c) = &classes {
            c.check(config.order, vocab, bits)?;
        }
        let orders = match &classes {
            None => count_rows(tokens, config.order, bits),
            Some(c) => build::count_rows_keyed(tokens, config.order, bits, |o, t| c.at(o, t)),
        };
        Self::from_tables_keyed(vocab, config, orders, classes)
    }

    /// A memory from its tables (as [`ExactMemory::tables`] gives them, or from the reference's
    /// arrays): `orders[k - 1]` is order k, sorted by (context, next), with no repeated row and
    /// keys of [`key_bits`]`(vocab)` bits per token.
    pub fn from_tables(
        vocab: usize,
        config: ExactConfig,
        orders: Vec<OrderRows>,
    ) -> Result<Self, String> {
        Self::from_tables_keyed(vocab, config, orders, None)
    }

    /// [`ExactMemory::from_tables`] for tables counted with class keys (None: every offset lexical).
    pub fn from_tables_keyed(
        vocab: usize,
        config: ExactConfig,
        orders: Vec<OrderRows>,
        classes: Option<KeyClasses>,
    ) -> Result<Self, String> {
        check_config(&config, vocab)?;
        let classes = lexical_as_none(classes);
        if let Some(c) = &classes {
            c.check(config.order, vocab, key_bits(vocab))?;
        }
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
                if r > 0 && (o.ctx[r - 1], o.next[r - 1]) >= (o.ctx[r], o.next[r]) {
                    return Err(format!("order {k}: rows not sorted and unique at row {r}"));
                }
            }
        }
        let mut unigram = vec![config.floor; vocab];
        for (&w, &c) in orders[0].next.iter().zip(&orders[0].count) {
            unigram[w as usize] += c as f64;
        }
        let z: f64 = unigram.iter().sum();
        if z <= 0.0 || !z.is_finite() {
            return Err("the unigram has no mass (empty tables and floor 0)".into());
        }
        for p in &mut unigram {
            *p /= z;
        }
        Ok(ExactMemory {
            config,
            vocab,
            bits,
            orders,
            unigram,
            classes,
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
    /// The class keys (None: every offset lexical).
    pub fn classes(&self) -> Option<&KeyClasses> {
        self.classes.as_ref()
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
        let classes = (self.classes.iter())
            .flat_map(|c| &c.tables)
            .map(|t| t.len() * 4)
            .sum::<usize>();
        self.orders.iter().map(|o| o.len() * 16).sum::<usize>() + self.vocab * 8 + classes
    }

    /// The key of the last `length` tokens of `history` (None if it is shorter or a token is
    /// outside the vocabulary).
    pub fn key(&self, history: &[u32], length: usize) -> Option<u64> {
        if history.len() < length {
            return None;
        }
        let mut key = 0u64;
        for (i, &t) in history[history.len() - length..].iter().enumerate() {
            if t as usize >= self.vocab {
                return None;
            }
            let v = match &self.classes {
                None => t,
                Some(c) => c.at(length - i, t),
            };
            key = (key << self.bits) | v as u64;
        }
        Some(key)
    }

    /// For each context length L = 1..=N - 1 the history is long enough for, the rows and total
    /// count of its context (types 0 when the context was never seen).
    pub fn evidence(&self, history: &[u32]) -> Vec<ContextEvidence> {
        (1..self.config.order)
            .map_while(|l| {
                let key = self.key(history, l)?;
                let o = &self.orders[l];
                let r = o.range(key);
                Some(ContextEvidence {
                    length: l,
                    types: r.len(),
                    total: o.count[r].iter().map(|&c| c as u64).sum(),
                })
            })
            .collect()
    }

    /// The interpolated Kneser-Ney distribution of the next token after `history` (a full
    /// probability vector over the vocabulary, summing to 1). Errors on a token outside the
    /// vocabulary.
    pub fn dist(&self, history: &[u32]) -> Result<Vec<f64>, String> {
        if let Some(&t) = history.iter().find(|&&t| t as usize >= self.vocab) {
            return Err(format!("history token {t} outside the vocabulary"));
        }
        let mut p = self.unigram.clone();
        let d = self.config.discount;
        for l in 1..self.config.order {
            let Some(key) = self.key(history, l) else {
                break;
            };
            let o = &self.orders[l];
            let r = o.range(key);
            if r.is_empty() {
                continue;
            }
            let tot: f64 = o.count[r.clone()].iter().map(|&c| c as f64).sum();
            if tot <= 0.0 {
                continue;
            }
            let back = d * r.len() as f64 / tot;
            for x in p.iter_mut() {
                *x *= back;
            }
            for i in r {
                p[o.next[i] as usize] += (o.count[i] as f64 - d).max(0.0) / tot;
            }
        }
        Ok(p)
    }
}

/// Class keys that read the token at every offset are no class keys.
fn lexical_as_none(classes: Option<KeyClasses>) -> Option<KeyClasses> {
    classes.filter(|c| c.offsets.iter().any(Option::is_some))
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
    let width = key_bits(vocab) as usize * (c.order - 1);
    if width > 64 {
        return Err(format!(
            "contexts of {} tokens at {} bits need {width} > 64 key bits",
            c.order - 1,
            key_bits(vocab)
        ));
    }
    Ok(())
}
