//! Multinomial feature counts over ordered offers. Class identity and feature
//! extraction belong to the caller. No graph state or decision is cached here.
use std::collections::BTreeMap;

pub(crate) trait Row {
    type Key: Copy;
    fn empty_like(&self) -> Self;
    fn add(&mut self, class: Self::Key);
    fn value(&self, class: Self::Key) -> f64;
}

impl Row for Vec<f64> {
    type Key = usize;
    fn empty_like(&self) -> Self {
        vec![0.; self.len()]
    }
    fn add(&mut self, class: usize) {
        self[class] += 1.;
    }
    fn value(&self, class: usize) -> f64 {
        self[class]
    }
}

impl<K: Ord + Copy> Row for BTreeMap<K, u64> {
    type Key = K;
    fn empty_like(&self) -> Self {
        Self::new()
    }
    fn add(&mut self, class: K) {
        *self.entry(class).or_default() += 1;
    }
    fn value(&self, class: K) -> f64 {
        self.get(&class).copied().unwrap_or(0) as f64
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FeatureCounts<R> {
    pub(crate) smoothing: f64,
    pub(crate) prior: R,
    pub(crate) counts: BTreeMap<String, R>,
    pub(crate) totals: R,
}

impl<R: Row> FeatureCounts<R> {
    pub(crate) fn new(smoothing: f64, zeros: R) -> Self {
        Self {
            smoothing,
            totals: zeros.empty_like(),
            prior: zeros,
            counts: BTreeMap::new(),
        }
    }

    pub(crate) fn observe(&mut self, class: R::Key, features: &[String]) {
        self.prior.add(class);
        for f in features {
            self.counts
                .entry(f.clone())
                .or_insert_with(|| self.prior.empty_like())
                .add(class);
            self.totals.add(class);
        }
    }

    /// A full prior divides by its smoothed total *before* taking logs.
    /// An offered subset uses unnormalised counts, including for unseen ids.
    /// Losing this distinction changes rounding even on identical class sets.
    pub(crate) fn posterior(
        &self,
        features: &[String],
        classes: impl ExactSizeIterator<Item = R::Key> + Clone,
        prior_total: Option<f64>,
    ) -> Vec<f64> {
        let a = self.smoothing;
        let z = prior_total.map(|n| n + a * classes.len() as f64);
        let mut scores: Vec<_> = classes
            .clone()
            .map(|c| {
                let mass = self.prior.value(c) + a;
                z.map_or(mass, |d| mass / d).ln()
            })
            .collect();
        let smooth = a * self.counts.len() as f64;
        for f in features {
            let Some(row) = self.counts.get(f) else {
                continue;
            };
            for (score, c) in scores.iter_mut().zip(classes.clone()) {
                *score += ((row.value(c) + a) / (self.totals.value(c) + smooth)).ln();
            }
        }
        // An offered subset may be entirely masked. A full posterior uses
        // ordinary log normalisation even for a non-finite partition.
        crate::cycle::selection::normalise_with_prior(&mut scores, None, z.is_none());
        scores
    }
}
