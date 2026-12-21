//! Bits by kind of position with intervals over stories: what the reports of the fitted reads share.
use qlm_block::fit::reuse::Kind;
use std::collections::BTreeMap;

const Z95: f64 = 1.96;
/// Stories from here on are closed until the last scoring of a read.
const CLOSED_FROM: usize = 2400;

pub struct Place {
    pub document: usize,
    pub kind: Kind,
    /// Whether the read can change anything here.
    pub acts: bool,
}

#[derive(Clone, Copy, Debug)]
enum Positions {
    All,
    Acts,
    Of(Kind),
}

const REPORTED: [Positions; 7] = [
    Positions::All,
    Positions::Acts,
    Positions::Of(Kind::Earlier),
    Positions::Of(Kind::SameSentence),
    Positions::Of(Kind::First),
    Positions::Of(Kind::End),
    Positions::Of(Kind::Unknown),
];

/// The scored stories are neither fitted on nor, before the last scoring, closed.
pub fn check_open(fitted: usize, skip: usize, take: usize, last: bool) {
    assert!(skip >= fitted, "the scored stories must not be fitted on");
    assert!(
        skip + take <= CLOSED_FROM || last,
        "stories from {CLOSED_FROM} on are closed"
    );
}

/// The mean of `gain` (bits) over these positions, with an interval over stories.
fn mean(places: &[Place], of: Positions, gain: impl Fn(usize) -> f64) -> (f64, f64, usize) {
    let mut by: BTreeMap<usize, f64> = BTreeMap::new();
    let mut n = 0;
    for (i, p) in places.iter().enumerate() {
        let counts = match of {
            Positions::All => true,
            Positions::Acts => p.acts,
            Positions::Of(kind) => kind == p.kind,
        };
        if counts {
            *by.entry(p.document).or_default() += gain(i);
            n += 1;
        }
    }
    let (count, m) = (n as f64, by.len() as f64);
    let mean = by.values().sum::<f64>() / m;
    let var = by.values().map(|x| (x - mean).powi(2)).sum::<f64>() / (m - 1.0);
    (mean * m / count, Z95 * (var / m).sqrt() * m / count, n)
}

/// Bits gained by `to` over `from`, for each kind of position.
pub fn table(places: &[Place], from: &[f64], to: &[f64]) {
    for of in REPORTED {
        let (gain, half, n) = mean(places, of, |i| to[i] - from[i]);
        if n > 0 {
            let name = format!("{of:?}");
            println!(
                "  {name:16} n={n:7} gain={gain:+.4} ci95=[{:+.4},{:+.4}]",
                gain - half,
                gain + half
            );
        }
    }
}
