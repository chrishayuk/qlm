//! Held-out bits, paired controls and calibration of the reuse read. Evidence only: it writes no checkpoint.
//! reuse_report REQUEST SKIP TAKE [read | final]
//! With `read`, only the read itself is fitted and scored, without its controls. Stories from CLOSED_FROM on are
//! scored only with `final`. Every arm is fitted on the request's stories and scored on TAKE stories of the same
//! split after the first SKIP, on the same positions.
use qlm_block::fit::reuse::{shuffle, weights, Kind, Parent, Position, Request, Step, Weights};
use qlm_block::occurrence::gate::Input;
use qlm_block::occurrence::reuse::Path;
use std::collections::BTreeMap;

const Z95: f64 = 1.96;
const BINS: usize = 10;
/// Stories from here on are closed until the last scoring of the read.
const CLOSED_FROM: usize = 2400;

/// The mean of `gain` (bits) over these positions, with an interval over stories.
fn mean(rows: &[Position], of: Positions, gain: impl Fn(usize) -> f64) -> (f64, f64, usize) {
    let mut by: BTreeMap<usize, f64> = BTreeMap::new();
    let mut n = 0;
    for (i, p) in rows.iter().enumerate() {
        let counts = match of {
            Positions::All => true,
            Positions::Acts => p.gate.is_some(),
            Positions::Of(kind) => kind == p.kind,
        };
        if counts {
            *by.entry(p.document).or_default() += gain(i);
            n += 1;
        }
    }
    if n == 0 {
        return (0., 0., 0);
    }
    let (count, m) = (n as f64, by.len() as f64);
    let mean = by.values().sum::<f64>() / m;
    if m < 2. {
        return (mean / count, f64::INFINITY, n);
    }
    let var = by.values().map(|x| (x - mean).powi(2)).sum::<f64>() / (m - 1.0);
    (mean * m / count, Z95 * (var / m).sqrt() * m / count, n)
}

#[derive(Clone, Copy, Debug)]
enum Positions {
    All,
    /// Where some used word can be chosen. Elsewhere the read changes nothing, and gains nothing.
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

/// Bits gained by `to` over `from`, for each kind of position.
fn table(rows: &[Position], from: &[f64], to: &[f64]) {
    for of in REPORTED {
        let (gain, half, n) = mean(rows, of, |i| to[i] - from[i]);
        if n > 0 && !half.is_finite() {
            println!("  {of:?} n={n} gain={gain:+.4} ci95 unavailable");
        } else if n > 0 {
            let name = format!("{of:?}");
            println!(
                "  {name:16} n={n:7} gain={gain:+.4} ci95=[{:+.4},{:+.4}]",
                gain - half,
                gain + half
            );
        }
    }
}

/// Bins of equal size by the read's probability that the next word was used before.
fn calibration(rows: &[Position], w: &Weights) {
    let used = |p: &Position| f64::from(u8::from(p.hit.is_some()));
    let acts = rows.iter().filter(|p| p.gate.is_some());
    let mut at: Vec<(f64, f64)> = acts.map(|p| (p.reuse(w), used(p))).collect();
    println!(
        "  positions with no used word to choose: {}",
        rows.len() - at.len()
    );
    if at.is_empty() {
        return;
    }
    at.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mean = |x: &[(f64, f64)]| {
        let n = x.len() as f64;
        let sum = x.iter().fold((0.0, 0.0), |s, v| (s.0 + v.0, s.1 + v.1));
        (sum.0 / n, sum.1 / n)
    };
    let (said, seen) = mean(&at);
    println!(
        "  reuse: said {said:.4} observed {seen:.4} difference {:+.4}",
        said - seen
    );
    for bin in at.chunks(at.len().div_ceil(BINS)) {
        let (said, seen) = mean(bin);
        println!("    n={:6} said {said:.4} observed {seen:.4}", bin.len());
    }
}

/// The largest loss on one word, and how many stories the read makes worse.
fn worst(rows: &[Position], w: &Weights) {
    let ln2 = std::f64::consts::LN_2;
    let mut stories: BTreeMap<usize, f64> = BTreeMap::new();
    let mut words: Vec<f64> = vec![];
    for p in rows {
        let loss = (p.target - p.log_prob(w)) / ln2;
        *stories.entry(p.document).or_default() += loss;
        words.push(loss);
    }
    words.sort_by(|a, b| b.total_cmp(a));
    let over = |x: f64| words.iter().filter(|w| **w > x).count();
    let lost = stories.values().filter(|x| **x > 0.0).count();
    println!(
        "  worst words {:.2?} bits; words losing over 2, 4, 8 bits: {}, {}, {}; stories losing: {lost} of {}",
        &words[..words.len().min(5)],
        over(2.0),
        over(4.0),
        over(8.0),
        stories.len()
    );
}

fn show<T: std::fmt::Debug>(types: &[T], weights: &[f64]) {
    for (t, w) in types.iter().zip(weights) {
        println!("    {t:?} {w:+.4}");
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let request: Request = serde_json::from_slice(&std::fs::read(&a[0]).unwrap()).unwrap();
    let number = |i: usize| a[i].parse::<usize>().unwrap();
    let (skip, take) = (number(1), number(2));
    let mode = a.get(3).map(String::as_str);
    assert!(
        skip >= request.take,
        "the scored stories must not be fitted on"
    );
    assert!(
        take > 0
            && skip
                .checked_add(take)
                .is_some_and(|end| end <= CLOSED_FROM || mode == Some("final")),
        "stories from {CLOSED_FROM} on are closed"
    );
    let never = || false;
    let parent = Parent::open(&request).unwrap();
    let rows = |skip, take| {
        let docs = parent
            .stories(&request.stories, skip, take, &never)
            .unwrap();
        parent.observe(&docs, request.limits.values).unwrap()
    };
    let (mut fitting, mut held) = (rows(0, request.take), rows(skip, take));
    let fit = |rows: &[Position], gate: &[bool], words: &[bool]| {
        let solve = |step, used: &[bool]| {
            let (ridge, limits) = (request.ridge, request.limits);
            let e = weights(rows, step, used, ridge, limits, &never, &|_| ()).unwrap();
            println!(
                "  {step:?}: {:?} after {} iterations, loss {:.5}, {} positions",
                e.criterion, e.iterations, e.loss, e.positions
            );
            e.parameters
        };
        Weights {
            gate: solve(Step::Gate, gate),
            words: solve(Step::Words, words),
        }
    };
    let gate = |f: &dyn Fn(Input) -> bool| -> Vec<bool> {
        request.gate.iter().map(|x| f(x.evidence)).collect()
    };
    let words = |f: &dyn Fn(Path) -> bool| -> Vec<bool> {
        request.paths.iter().map(|x| f(x.evidence)).collect()
    };
    let ln2 = std::f64::consts::LN_2;
    let bits = |held: &[Position], w: &Weights| {
        held.iter().map(|p| p.log_prob(w) / ln2).collect::<Vec<_>>()
    };
    let (every_input, every_path) = (gate(&|_| true), words(&|_| true));

    println!("read");
    let w = fit(&fitting, &every_input, &every_path);
    show(&request.gate, &w.gate);
    show(&request.paths, &w.words);
    let base: Vec<f64> = held.iter().map(|p| p.target / ln2).collect();
    let read = bits(&held, &w);
    let mean_bits = -base.iter().sum::<f64>() / base.len() as f64;
    println!("  base {mean_bits:.4} bits a position");
    table(&held, &base, &read);
    calibration(&held, &w);
    worst(&held, &w);
    if mode == Some("read") {
        return;
    }
    let native = |x| matches!(x, Input::Constant | Input::NativeOdds);
    let base_only = words(&|p| p == Path::BaseLogp);
    let constant = gate(&|x| x == Input::Constant);
    // the shuffled arm is last: it moves the values of the shared positions
    let controls = [
        (
            "base log-probability only",
            gate(&native),
            base_only.clone(),
            false,
        ),
        (
            "base log-probability only, every gate input",
            every_input.clone(),
            base_only,
            false,
        ),
        (
            "a gate of one constant rate",
            constant,
            every_path.clone(),
            false,
        ),
        ("shuffled candidates", every_input, every_path, true),
    ];
    for (name, gate, words, shuffled) in controls {
        println!("{name}");
        if shuffled {
            shuffle(&mut fitting);
            shuffle(&mut held);
        }
        let w = fit(&fitting, &gate, &words);
        let control = bits(&held, &w);
        table(&held, &base, &control);
        calibration(&held, &w);
        println!("  the read against it, paired");
        table(&held, &control, &read);
    }
}
