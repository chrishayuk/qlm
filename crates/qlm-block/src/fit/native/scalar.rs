//! Bounded one-dimensional local objectives. Both continuous searches
//! shrink the same interval, with a different test for discarding a side.
//! Preserve objective evaluation order, strict ties and endpoint tests.
fn bracket(
    upper: f64,
    iterations: usize,
    cancel: &dyn Fn() -> bool,
    narrow: impl Fn(f64, f64) -> (f64, f64),
) -> Option<f64> {
    let (mut lo, mut hi) = (0., upper);
    for _ in 0..iterations {
        if cancel() {
            return None;
        }
        (lo, hi) = narrow(lo, hi);
    }
    Some((lo + hi) / 2.)
}

pub(crate) fn maximize(
    upper: f64,
    iterations: usize,
    score: impl Fn(f64) -> f64,
    cancel: &dyn Fn() -> bool,
) -> Option<f64> {
    let r = (5f64.sqrt() - 1.) / 2.;
    bracket(upper, iterations, cancel, |lo, hi| {
        let (a, b) = (hi - r * (hi - lo), lo + r * (hi - lo));
        if score(a) < score(b) {
            (a, hi)
        } else {
            (lo, b)
        }
    })
}

/// The slope is monotone and the endpoints are feasible.
pub(crate) fn convex(
    upper: f64,
    iterations: usize,
    slope: impl Fn(f64) -> f64,
    cancel: &dyn Fn() -> bool,
) -> Option<f64> {
    if cancel() {
        return None;
    }
    if slope(0.) >= 0. {
        return Some(0.);
    }
    if slope(upper) <= 0. {
        return Some(upper);
    }
    bracket(upper, iterations, cancel, |lo, hi| {
        let mid = (lo + hi) / 2.;
        if slope(mid) < 0. {
            (mid, hi)
        } else {
            (lo, mid)
        }
    })
}

/// Evaluate one stream of bounded trials. Keep the first minimum and
/// discard the whole choice on refusal, even after a winning trial.
pub(crate) fn minimum_by<T, E>(
    visit: impl FnOnce(&mut dyn FnMut(T) -> Result<(), E>) -> Result<(), E>,
    cost: impl Fn(&T) -> f64,
    invalid: impl Fn() -> E,
) -> Result<Option<T>, E> {
    let mut best: Option<(T, f64)> = None;
    visit(&mut |trial| {
        let x = cost(&trial);
        if !x.is_finite() {
            return Err(invalid());
        }
        if best.as_ref().is_none_or(|(_, v)| x < *v) {
            best = Some((trial, x));
        }
        Ok(())
    })?;
    Ok(best.map(|(trial, _)| trial))
}

pub(crate) fn minimum(n: usize, cost: impl Fn(usize) -> f64) -> Option<usize> {
    minimum_by(|offer| (0..n).try_for_each(offer), |&i| cost(i), || ())
        .ok()
        .flatten()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_objectives_stop_inside_the_same_budget() {
        use std::cell::Cell;
        for slope in [true, false] {
            let evaluations = Cell::new(0);
            let f = |x: f64| {
                evaluations.set(evaluations.get() + 1);
                x - 1.
            };
            let cancel = || evaluations.get() >= 4;
            let result = if slope {
                convex(4., 10, f, &cancel)
            } else {
                maximize(4., 10, f, &cancel)
            };
            assert_eq!(result, None);
            assert_eq!(evaluations.get(), 4);
        }
    }

    #[test]
    fn extrema_limits_and_ties() {
        assert_eq!(convex(4., 100, |x| x - 2., &|| false).unwrap(), 2.);
        assert_eq!(convex(4., 100, |_| -1., &|| false).unwrap(), 4.);
        assert_eq!(convex(4., 100, |_| 0., &|| false).unwrap(), 0.);
        assert_eq!(maximize(5., 80, |x| -x, &|| true), None);
        assert!((maximize(5., 80, |x| -(x - 3.).powi(2), &|| false).unwrap() - 3.).abs() < 1e-12);
        assert_eq!(minimum(3, |_| 1.), Some(0));
        assert_eq!(minimum(3, |_| f64::NAN), None);
        assert_eq!(minimum(0, |_| 0.), None);
    }
}
