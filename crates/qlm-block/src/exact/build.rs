//! Building the exact-context tables from a token stream: raw counts at the top order,
//! continuation counts below it.

use super::OrderRows;

/// Rows of orders 1..=`order` over `tokens` (ids already checked against the vocabulary),
/// contexts packed at `bits` bits per token. Order `order` holds raw counts; order k < `order`
/// holds, for each k-gram, the number of distinct (k + 1)-grams that end in it.
pub fn count_rows(tokens: &[u32], order: usize, bits: u32) -> Vec<OrderRows> {
    document_rows(&[tokens], order, bits)
}

// Union before continuation counting. A left extension seen in two documents
// contributes once, while a top-order occurrence contributes twice.
pub(super) fn document_rows(docs: &[&[u32]], order: usize, bits: u32) -> Vec<OrderRows> {
    let mut raw: Vec<OrderRows> = (1..=order).map(|k| ngram_rows(docs, k, bits)).collect();
    for k in 1..order {
        let (lower, upper) = raw.split_at_mut(k);
        continuation(&mut lower[k - 1], &upper[0], k, bits);
    }
    for rows in raw.iter_mut().skip(1) {
        retain_positive(rows);
    }
    raw
}

/// Distinct k-grams of the stream with their occurrence counts, sorted by (context, next).
fn ngram_rows(docs: &[&[u32]], k: usize, bits: u32) -> OrderRows {
    let mut pairs: Vec<(u64, u32)> = docs
        .iter()
        .flat_map(|doc| doc.windows(k))
        .map(|g| {
            let key = g[..k - 1].iter().fold(0u64, |a, &t| (a << bits) | t as u64);
            (key, g[k - 1])
        })
        .collect();
    pairs.sort_unstable();
    let mut out = OrderRows::default();
    for (key, w) in pairs {
        if out.ctx.last() == Some(&key) && out.next.last() == Some(&w) {
            *out.count.last_mut().expect("a row") += 1;
        } else {
            out.ctx.push(key);
            out.next.push(w);
            out.count.push(1);
        }
    }
    out
}

/// Replace order k's counts by continuation counts from order k + 1's distinct rows: each
/// (k + 1)-gram (a · ctx, w) adds one to the row (ctx, w). Order k + 1's rows are distinct, so
/// this counts distinct left extensions.
fn continuation(rows: &mut OrderRows, upper: &OrderRows, k: usize, bits: u32) {
    let keep = bits as usize * (k - 1);
    let mask = if keep >= 64 {
        u64::MAX
    } else {
        (1u64 << keep) - 1
    };
    let mut ends: Vec<(u64, u32)> = upper
        .ctx
        .iter()
        .zip(&upper.next)
        .map(|(&c, &w)| (c & mask, w))
        .collect();
    ends.sort_unstable();
    rows.count.iter_mut().for_each(|c| *c = 0);
    let mut r = 0;
    for (key, w) in ends {
        while (rows.ctx[r], rows.next[r]) < (key, w) {
            r += 1;
        }
        debug_assert_eq!((rows.ctx[r], rows.next[r]), (key, w), "a suffix k-gram");
        rows.count[r] += 1;
    }
}

// Compact only after all suffixes have been counted. A prefix with no
// left extension can itself still be a left extension of a shorter gram.
fn retain_positive(rows: &mut OrderRows) {
    let mut keep = 0;
    for i in 0..rows.len() {
        if rows.count[i] != 0 {
            rows.ctx[keep] = rows.ctx[i];
            rows.next[keep] = rows.next[i];
            rows.count[keep] = rows.count[i];
            keep += 1;
        }
    }
    rows.ctx.truncate(keep);
    rows.next.truncate(keep);
    rows.count.truncate(keep);
}
