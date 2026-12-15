//! Building the exact-context tables from a token stream: raw counts at the top order,
//! continuation counts below it.

use super::OrderRows;

/// Rows of orders 1..=`order` over `tokens` (ids already checked against the vocabulary),
/// contexts packed at `bits` bits per token. Order `order` holds raw counts; order k < `order`
/// holds, for each k-gram, the number of distinct (k + 1)-grams that end in it.
pub fn count_rows(tokens: &[u32], order: usize, bits: u32) -> Vec<OrderRows> {
    count_rows_keyed(tokens, order, bits, |_, t| t)
}

/// [`count_rows`] with each context token read through `key(offset, token)` (offset 1 = the token just before
/// the predicted one): the class keys of [`super::KeyClasses`]. The offset counts back from the predicted token,
/// so a context's suffix is the shorter context's key and the continuation counts stay suffix counts.
pub(super) fn count_rows_keyed(
    tokens: &[u32],
    order: usize,
    bits: u32,
    key: impl Fn(usize, u32) -> u32 + Copy,
) -> Vec<OrderRows> {
    let mut raw: Vec<OrderRows> = (1..=order)
        .map(|k| ngram_rows(tokens, k, bits, key))
        .collect();
    for k in 1..order {
        let (lower, upper) = raw.split_at_mut(k);
        continuation(&mut lower[k - 1], &upper[0], k, bits);
    }
    raw
}

/// Distinct k-grams of the stream with their occurrence counts, sorted by (context, next).
fn ngram_rows(
    tokens: &[u32],
    k: usize,
    bits: u32,
    key_of: impl Fn(usize, u32) -> u32,
) -> OrderRows {
    if tokens.len() < k {
        return OrderRows::default();
    }
    let mut pairs: Vec<(u64, u32)> = tokens
        .windows(k)
        .map(|g| {
            let key = (g[..k - 1].iter().enumerate())
                .fold(0u64, |a, (i, &t)| (a << bits) | key_of(k - 1 - i, t) as u64);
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
