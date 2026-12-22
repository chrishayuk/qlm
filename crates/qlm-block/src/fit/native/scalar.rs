//! Bounded one-dimensional local objectives. Unlike the joint readout
//! problem, a scalar needs no history or line search. Preserve evaluation
//! order, strict ties and endpoint tests for exact replay.
pub(crate) fn maximize(
    upper: f64,
    iterations: usize,
    score: impl Fn(f64) -> f64,
    cancel: &dyn Fn() -> bool,
) -> Option<f64> {
    let (mut lo, mut hi) = (0., upper);
    let r = (5f64.sqrt() - 1.) / 2.;
    for _ in 0..iterations {
        if cancel() {
            return None;
        }
        let (a, b) = (hi - r * (hi - lo), lo + r * (hi - lo));
        if score(a) < score(b) {
            lo = a
        } else {
            hi = b
        }
    }
    Some((lo + hi) / 2.)
}

/// Minimise a convex loss. The slope is monotone and the endpoints are feasible.
pub(crate) fn convex(upper: f64, iterations: usize, slope: impl Fn(f64) -> f64) -> f64 {
    if slope(0.) >= 0. {
        return 0.;
    }
    if slope(upper) <= 0. {
        return upper;
    }
    let (mut lo, mut hi) = (0., upper);
    for _ in 0..iterations {
        let mid = (lo + hi) / 2.;
        if slope(mid) < 0. {
            lo = mid
        } else {
            hi = mid
        }
    }
    (lo + hi) / 2.
}

/// Choose a declared value in order. A tie keeps the first.
pub(crate) fn minimum(n: usize, cost: impl Fn(usize) -> f64) -> Option<usize> {
    let mut best = None;
    for i in 0..n {
        let x = cost(i);
        if !x.is_finite() {
            return None;
        }
        if best.is_none_or(|(_, v)| x < v) {
            best = Some((i, x))
        }
    }
    best.map(|(i, _)| i)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn extrema_limits_and_ties() {
        assert_eq!(convex(4., 100, |x| x - 2.), 2.);
        assert_eq!(convex(4., 100, |_| -1.), 4.);
        assert_eq!(convex(4., 100, |_| 0.), 0.);
        assert_eq!(maximize(5., 80, |x| -x, &|| true), None);
        assert!((maximize(5., 80, |x| -(x - 3.).powi(2), &|| false).unwrap() - 3.).abs() < 1e-12);
        assert_eq!(minimum(3, |_| 1.), Some(0));
        assert_eq!(minimum(3, |_| f64::NAN), None);
        assert_eq!(minimum(0, |_| 0.), None);
    }
}
