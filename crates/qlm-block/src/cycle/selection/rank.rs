//! Rank candidate occurrences in proposal order. A caller that wants a
//! different tie policy supplies that secondary key in the rank itself.
use super::Selection;
use std::cmp::Ordering;

impl Selection {
    pub(crate) fn ranked<T, K: PartialOrd>(
        candidates: impl Iterator<Item = T>,
        limit: usize,
        rank: impl Fn(&T) -> K,
    ) -> Vec<T> {
        Self::ordered(candidates, limit, rank, |a, b| {
            // All current keys are numeric or tuples thereof. Put NaNs
            // last. Treating NaN as a tie with every finite key would
            // break transitivity even after the proposal tie-break.
            a.partial_cmp(b)
                .unwrap_or_else(|| a.partial_cmp(a).is_some().cmp(&b.partial_cmp(b).is_some()))
        })
    }
    fn ordered<T, K>(
        candidates: impl Iterator<Item = T>,
        limit: usize,
        rank: impl Fn(&T) -> K,
        compare: impl Fn(&K, &K) -> Ordering,
    ) -> Vec<T> {
        if limit == 0 {
            return vec![];
        }
        let entries = candidates.enumerate().map(|(i, x)| (rank(&x), i, x));
        let order = |a: &(K, usize, T), b: &(K, usize, T)| compare(&b.0, &a.0).then(a.1.cmp(&b.1));
        if limit == 1 {
            return entries
                .min_by(order)
                .map(|(_, _, x)| x)
                .into_iter()
                .collect();
        }
        let mut items: Vec<_> = entries.collect();
        if items.len() > limit.saturating_mul(4) {
            items.select_nth_unstable_by(limit - 1, order);
            items.truncate(limit);
        }
        items.sort_by(order);
        items.into_iter().take(limit).map(|(_, _, x)| x).collect()
    }

    /// Cycle scores use IEEE total order (including signed zeros).
    pub(crate) fn operations(scores: &[f64]) -> Vec<usize> {
        let visible = (0..scores.len()).filter(|&i| scores[i] != f64::NEG_INFINITY);
        Self::ordered(visible, scores.len(), |&i| scores[i], f64::total_cmp)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_partial_and_full_ranking_agree_including_ties() {
        let values = (0..100).map(|i| (i * 17) % 13).collect::<Vec<_>>();
        let mut order = (0..100).collect::<Vec<_>>();
        order.sort_by_key(|&i| std::cmp::Reverse(values[i]));
        for n in 0..=100 {
            assert_eq!(Selection::ranked(0..100, n, |&i| values[i]), order[..n]);
        }
        assert_eq!(
            Selection::operations(&[-0., 0., 1., 1., f64::NEG_INFINITY]),
            [2, 3, 1, 0]
        );
    }
}
