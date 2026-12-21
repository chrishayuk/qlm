//! Building the exact-context tables from a token stream: raw counts at the top order,
//! continuation counts below it.

use super::OrderRows;
use std::ops::Range;

/// Rows of orders 1..=`order` over `tokens` (ids already checked against the vocabulary),
/// contexts packed at `bits` bits per token. Order `order` holds raw counts; order k < `order`
/// holds, for each k-gram, the number of distinct (k + 1)-grams that end in it.
pub fn count_rows(tokens: &[u32], order: usize, bits: u32) -> Vec<OrderRows> {
    document_rows(&[tokens], order, bits, &|| false).expect("nothing cancels it")
}

// Union before continuation counting. A left extension seen in two documents
// contributes once, while a top-order occurrence contributes twice.
/// None when `cancel`, asked before every order and every part of one, says to stop.
pub(super) fn document_rows(
    docs: &[&[u32]],
    order: usize,
    bits: u32,
    cancel: &dyn Fn() -> bool,
) -> Option<Vec<OrderRows>> {
    let mut raw = (1..=order)
        .map(|k| ngram_rows(docs, k, bits, cancel))
        .collect::<Option<Vec<_>>>()?;
    for k in 1..order {
        if cancel() {
            return None;
        }
        let (lower, upper) = raw.split_at_mut(k);
        continuation(&mut lower[k - 1], &upper[0], k, bits);
    }
    for rows in raw.iter_mut().skip(1) {
        retain_positive(rows);
    }
    Some(raw)
}

/// First tokens are grouped by their highest bits, at most this many.
const GROUP_BITS: u32 = 12;
/// A sort holds about one of this many shares of the windows, or one group's if that is more.
const SHARES: usize = 8;

/// Consecutive groups of first tokens, each part with its number of windows of `k` tokens.
fn parts(docs: &[&[u32]], k: usize, shift: u32) -> Vec<(Range<u32>, usize)> {
    let mut groups = vec![0usize; 1 << GROUP_BITS];
    for g in docs.iter().flat_map(|doc| doc.windows(k)) {
        groups[(g[0] >> shift) as usize] += 1;
    }
    let share = groups.iter().sum::<usize>().div_ceil(SHARES);
    let mut parts: Vec<(Range<u32>, usize)> = Vec::new();
    for (group, windows) in (0u32..).zip(groups) {
        match parts.last_mut() {
            Some((range, held)) if *held + windows <= share => {
                range.end = group + 1;
                *held += windows;
            }
            _ => parts.push((group..group + 1, windows)),
        }
    }
    parts
}

/// Distinct k-grams of the stream with their occurrence counts, sorted by (context, next). The first token leads that
/// order, so parts sorted one after another give the rows of one whole sort.
fn ngram_rows(
    docs: &[&[u32]],
    k: usize,
    bits: u32,
    cancel: &dyn Fn() -> bool,
) -> Option<OrderRows> {
    let shift = bits.saturating_sub(GROUP_BITS);
    let mut out = OrderRows::default();
    let mut pairs: Vec<(u64, u32)> = Vec::new();
    for (groups, windows) in parts(docs, k, shift) {
        if cancel() {
            return None;
        }
        pairs.clear();
        pairs.reserve_exact(windows);
        pairs.extend(
            docs.iter()
                .flat_map(|doc| doc.windows(k))
                .filter(|g| groups.contains(&(g[0] >> shift)))
                .map(|g| {
                    let key = g[..k - 1].iter().fold(0u64, |a, &t| (a << bits) | t as u64);
                    (key, g[k - 1])
                }),
        );
        pairs.sort_unstable();
        for &(key, w) in &pairs {
            if out.ctx.last() == Some(&key) && out.next.last() == Some(&w) {
                *out.count.last_mut().expect("a row") += 1;
            } else {
                out.ctx.push(key);
                out.next.push(w);
                out.count.push(1);
            }
        }
    }
    Some(out)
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::collections::BTreeMap;

    /// Documents whose tokens fall unevenly over the ids, the last id most often of all.
    fn corpus(vocab: u32) -> Vec<Vec<u32>> {
        let mut x = 7u32;
        let mut next = || {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            x >> 8
        };
        (0..60)
            .map(|n| {
                (0..n)
                    .map(|_| match next() % 3 {
                        0 => vocab - 1,
                        1 => next() % vocab,
                        _ => next() % vocab.min(5),
                    })
                    .collect()
            })
            .collect()
    }

    fn whole(docs: &[&[u32]], k: usize, bits: u32) -> BTreeMap<(u64, u32), u32> {
        let mut rows = BTreeMap::new();
        for g in docs.iter().flat_map(|d| d.windows(k)) {
            let key = g[..k - 1]
                .iter()
                .fold(0, |a, &t| (a << bits) | u64::from(t));
            *rows.entry((key, g[k - 1])).or_default() += 1;
        }
        rows
    }

    #[test]
    fn rows_counted_in_parts_are_the_rows_of_one_whole_count() {
        // ids narrower and wider than a group
        for (vocab, bits) in [(2, 1), (300, 9), (40_000, 16)] {
            let docs = corpus(vocab);
            let docs: Vec<&[u32]> = docs.iter().map(Vec::as_slice).collect();
            for k in 1..=5 {
                let rows = ngram_rows(&docs, k, bits, &|| false).unwrap();
                let got = (rows.ctx.iter().copied().zip(rows.next.iter().copied()))
                    .zip(rows.count.iter().copied());
                let want = whole(&docs, k, bits);
                assert!(got.eq(want), "vocabulary {vocab}, order {k}");
            }
        }
    }

    #[test]
    fn a_part_is_one_group_or_within_its_share() {
        let docs = corpus(300);
        let docs: Vec<&[u32]> = docs.iter().map(Vec::as_slice).collect();
        let parts = parts(&docs, 2, 0);
        let total: usize = docs.iter().map(|d| d.len().saturating_sub(1)).sum();
        assert_eq!(parts.iter().map(|p| p.1).sum::<usize>(), total);
        assert!(parts.len() > 1);
        assert!(parts
            .iter()
            .all(|(groups, windows)| groups.len() == 1 || *windows <= total.div_ceil(SHARES)));
        assert!(parts.windows(2).all(|p| p[0].0.end == p[1].0.start));
    }

    #[test]
    fn a_count_stops_at_any_question() {
        let docs = corpus(300);
        let docs: Vec<&[u32]> = docs.iter().map(Vec::as_slice).collect();
        let asked = Cell::new(0);
        let count = |stop: usize| {
            asked.set(0);
            document_rows(&docs, 3, 9, &|| {
                asked.set(asked.get() + 1);
                asked.get() == stop
            })
        };
        assert!(count(0).is_some());
        let questions = asked.get();
        assert!(questions > 3, "asked within an order too");
        for stop in 1..=questions {
            assert!(count(stop).is_none());
            assert_eq!(asked.get(), stop);
        }
    }
}
