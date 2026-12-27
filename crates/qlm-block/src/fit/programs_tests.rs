use super::*;
use std::cell::Cell;

/// A deterministic stream of uniforms in [0, 1).
struct Uniform(u64);
impl Uniform {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn pick(&mut self, weights: &[f64]) -> usize {
        let u = self.next() * weights.iter().sum::<f64>();
        let mut acc = 0.0;
        for (i, w) in weights.iter().enumerate() {
            acc += w;
            if u < acc {
                return i;
            }
        }
        weights.len() - 1
    }
}

const WORDS: usize = 20;

/// Positions drawn from the read's own model: a source among the base and the members, a member that abstains giving
/// the base's word.
fn population(lambda: f64, shares: &[f64], decides: &[f64], n: usize, seed: u64) -> Vec<Position> {
    let mut u = Uniform(seed);
    (0..n)
        .map(|_| {
            let base: Vec<f64> = (0..WORDS).map(|_| 0.05 + u.next()).collect();
            let z: f64 = base.iter().sum();
            let base: Vec<f64> = base.iter().map(|b| b / z).collect();
            let decided: Vec<Option<usize>> = (decides.iter())
                .map(|&p| (u.next() < p).then(|| (u.next() * WORDS as f64) as usize))
                .collect();
            let mut sources = vec![1.0 - lambda];
            sources.extend(shares.iter().map(|s| lambda * s));
            let source = u.pick(&sources);
            let target = match source.checked_sub(1).and_then(|i| decided[i]) {
                Some(w) => w,
                None => u.pick(&base),
            };
            Position {
                base: base[target],
                members: decided.iter().map(|d| d.map(|w| w == target)).collect(),
            }
        })
        .collect()
}

fn limits(iterations: usize, tolerance: f64) -> Limits {
    Limits {
        positions: 1 << 20,
        iterations,
        tolerance,
    }
}

fn fit(positions: &[Position], members: usize, limits: Limits) -> Result<Estimate> {
    em(positions, members, &limits, &|| false, &|_| ())
}

#[test]
fn em_recovers_known_weights() {
    let shares = [0.3, 0.7];
    let positions = population(0.6, &shares, &[0.8, 0.9], 40_000, 7);
    let e = fit(&positions, 2, limits(500, 1e-12)).unwrap();
    assert_eq!(e.criterion, Criterion::Tolerance);
    assert!((e.weights.lambda - 0.6).abs() < 0.02, "{:?}", e.weights);
    for (got, want) in e.weights.shares.iter().zip(shares) {
        assert!((got - want).abs() < 0.02, "{:?}", e.weights);
    }
    assert!(e.weights.valid(2));
    // the fitted weights are at least as likely as the true ones
    let truth = Weights {
        lambda: 0.6,
        shares: shares.to_vec(),
    };
    assert!(log_likelihood(&positions, &e.weights) >= log_likelihood(&positions, &truth));
}

#[test]
fn every_iteration_raises_the_likelihood_or_keeps_it() {
    let positions = population(0.4, &[0.5, 0.2, 0.3], &[0.5, 0.9, 0.3], 5_000, 11);
    let e = fit(&positions, 3, limits(60, 0.0)).unwrap();
    assert_eq!(e.trace.len(), e.iterations + 1);
    for pair in e.trace.windows(2) {
        assert!(pair[1] >= pair[0] - 1e-12, "{pair:?}");
    }
    // the last value is the fitted weights' own
    let n = positions.len() as f64;
    let last = *e.trace.last().unwrap();
    assert!((log_likelihood(&positions, &e.weights) / n - last).abs() < 1e-12);
}

#[test]
fn the_fit_says_why_it_stopped() {
    let positions = population(0.5, &[0.5, 0.5], &[0.7, 0.7], 2_000, 3);
    let one = fit(&positions, 2, limits(1, 0.0)).unwrap();
    assert_eq!((one.criterion, one.iterations), (Criterion::Iterations, 1));
    let loose = fit(&positions, 2, limits(100, 1.0)).unwrap();
    assert_eq!(
        (loose.criterion, loose.iterations),
        (Criterion::Tolerance, 1)
    );
    // deterministic: the same population gives the same bits
    let again = fit(&positions, 2, limits(1, 0.0)).unwrap();
    assert_eq!(one, again);
}

#[test]
fn budgets_and_settings_refuse() {
    let positions = population(0.5, &[1.0], &[0.7], 100, 5);
    for bad in [limits(0, 0.0), limits(5, f64::NAN), limits(5, -1.0)] {
        assert!(matches!(
            fit(&positions, 1, bad),
            Err(Refusal::InvalidSettings)
        ));
    }
    let mut none = limits(5, 0.0);
    none.positions = 0;
    assert!(matches!(
        fit(&positions, 1, none),
        Err(Refusal::InvalidSettings)
    ));
    assert!(matches!(fit(&[], 1, limits(5, 0.0)), Err(Refusal::Empty)));
    assert!(matches!(
        fit(&positions, 2, limits(5, 0.0)),
        Err(Refusal::InvalidSettings)
    ));
}

#[test]
fn cancellation_refuses() {
    let positions = population(0.5, &[0.5, 0.5], &[0.7, 0.7], 500, 9);
    for at in 0..4 {
        let asked = Cell::new(0);
        let cancel = || {
            asked.set(asked.get() + 1);
            asked.get() > at
        };
        let e = em(&positions, 2, &limits(10, 0.0), &cancel, &|_| ());
        assert!(matches!(e, Err(Refusal::Cancelled)), "{at}");
    }
}

/// Members that decide everywhere and are always wrong explain nothing: their weight leaves the open interval.
#[test]
fn weights_at_a_boundary_are_refused() {
    let positions: Vec<Position> = (0..100)
        .map(|_| Position {
            base: 0.1,
            members: vec![Some(false)],
        })
        .collect();
    assert!(matches!(
        fit(&positions, 1, limits(5, 0.0)),
        Err(Refusal::Boundary(_))
    ));
}

#[test]
fn a_position_is_scored_as_the_read_scores_it() {
    let positions = population(0.5, &[0.5, 0.5], &[0.7, 0.7], 50, 13);
    let w = Weights {
        lambda: 0.3,
        shares: vec![0.25, 0.75],
    };
    let s = score(&positions, &w);
    assert_eq!(s.positions, 50);
    assert!(s.decided > 0 && s.decided <= 50);
    let control: f64 = positions.iter().map(|p| p.base.ln()).sum();
    assert_eq!(s.control, control);
    assert!((s.bits() * std::f64::consts::LN_2 * 50.0 + s.log_likelihood).abs() < 1e-9);
}
