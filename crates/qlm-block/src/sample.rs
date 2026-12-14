//! **Choosing a token from a distribution**: the most probable one, or a draw at a temperature from
//! the most probable few. The caller supplies the uniform number of each draw, so a choice is a
//! function of its arguments and any run can be repeated.

/// How a token is drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampler {
    /// Log-probabilities are divided by it; > 0.
    pub temperature: f64,
    /// Only the tokens at least as probable as the `top`-th are drawn (so a tie there keeps more);
    /// `None`: every token.
    pub top: Option<usize>,
}

impl Sampler {
    pub fn check(&self) -> Result<(), String> {
        if !(self.temperature > 0.0 && self.temperature.is_finite()) || self.top == Some(0) {
            return Err(format!(
                "a temperature above 0 and at least one token to draw from, not {self:?}"
            ));
        }
        Ok(())
    }

    /// The token that the uniform number `u` in [0, 1) draws from log-probabilities `lp`: the
    /// first whose cumulative probability reaches `u`.
    pub fn draw(&self, lp: &[f64], u: f64) -> Result<usize, String> {
        self.check()?;
        if !(0.0..1.0).contains(&u) {
            return Err(format!("a uniform number in [0, 1), not {u}"));
        }
        if lp.is_empty() || lp.iter().any(|x| x.is_nan()) {
            return Err("no distribution to draw from".into());
        }
        let mut z: Vec<f64> = lp.iter().map(|x| x / self.temperature).collect();
        if let Some(k) = self.top.filter(|&k| k < z.len()) {
            let mut sorted = z.clone();
            let (_, kth, _) = sorted.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
            let kth = *kth;
            for x in &mut z {
                if *x < kth {
                    *x = f64::NEG_INFINITY;
                }
            }
        }
        let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !max.is_finite() {
            return Err("no token has a probability".into());
        }
        let p: Vec<f64> = z.iter().map(|x| (x - max).exp()).collect();
        let total: f64 = p.iter().sum();
        let (mut cum, mut last) = (0.0, 0);
        for (i, x) in p.iter().enumerate() {
            cum += x / total;
            if *x > 0.0 {
                last = i;
                if cum >= u {
                    return Ok(i);
                }
            }
        }
        // the sum fell short of `u` by rounding
        Ok(last)
    }
}

/// The token that the uniform number `u` in [0, 1) draws from log-probabilities `lp` by inverse CDF, with no
/// renormalisation: the first whose running sum of probabilities exceeds `u`, the last if rounding leaves `u` above
/// the total. The sessions' `sample` (the reference sampler of the fitted models). [`Sampler::draw`] is a different
/// rule (temperature, top-k, renormalised, first whose sum reaches `u`): the two differ at boundaries, and which one
/// a model samples with is the caller's choice.
pub fn inverse_cdf(lp: &[f64], u: f64) -> usize {
    let mut acc = 0.0;
    for (i, l) in lp.iter().enumerate() {
        acc += l.exp();
        if u < acc {
            return i;
        }
    }
    lp.len() - 1
}

/// The most probable token, the lowest on ties.
pub fn greedy(lp: &[f64]) -> usize {
    let mut best = 0;
    for (i, &x) in lp.iter().enumerate() {
        if x > lp[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draws_follow_the_cumulative_distribution_of_the_most_probable_tokens() {
        let lp: Vec<f64> = [0.1f64, 0.4, 0.2, 0.2, 0.1]
            .iter()
            .map(|p| p.ln())
            .collect();
        let s = |top| Sampler {
            temperature: 1.0,
            top,
        };
        let at = |s: Sampler, u| s.draw(&lp, u).unwrap();
        assert_eq!(
            [0.05, 0.3, 0.6, 0.8, 0.95].map(|u| at(s(None), u)),
            [0, 1, 2, 3, 4]
        );
        assert_eq!([0.0, 0.5, 0.999].map(|u| at(s(Some(1)), u)), [1, 1, 1]);
        // the second most probable is a tie: both are kept, each 1/4
        assert_eq!([0.45, 0.6, 0.8].map(|u| at(s(Some(2)), u)), [1, 2, 3]);
        // squares: 1/26, 16/26, 4/26, 4/26, 1/26
        let cold = Sampler {
            temperature: 0.5,
            top: None,
        };
        assert_eq!([0.03, 0.05, 0.64, 0.66].map(|u| at(cold, u)), [0, 1, 1, 2]);
        assert_eq!(greedy(&lp), 1);
        assert_eq!(greedy(&[-1.0, -0.5, -0.5]), 1);
    }

    #[test]
    fn bad_arguments_are_refused() {
        let s = |temperature, top| Sampler { temperature, top };
        for (s, lp, u) in [
            (s(0.0, None), vec![0.0], 0.5),
            (s(f64::NAN, None), vec![0.0], 0.5),
            (s(1.0, Some(0)), vec![0.0], 0.5),
            (s(1.0, None), vec![0.0], 1.0),
            (s(1.0, None), vec![], 0.5),
            (s(1.0, None), vec![f64::NAN, 0.0], 0.5),
            (s(1.0, None), vec![f64::NEG_INFINITY], 0.5),
        ] {
            assert!(s.draw(&lp, u).is_err(), "{s:?} {lp:?} {u}");
        }
        // a token without probability is never drawn, at either end
        let lp = [f64::NEG_INFINITY, 0.0, f64::NEG_INFINITY];
        assert_eq!(s(1.0, None).draw(&lp, 0.0), Ok(1));
        assert_eq!(s(1.0, Some(3)).draw(&lp, 0.999_999), Ok(1));
    }
}
