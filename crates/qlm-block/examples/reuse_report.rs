//! Held-out bits, paired controls and calibration of the reuse read. Evidence only: it writes no checkpoint.
//! reuse_report REQUEST SKIP TAKE [read | final]
//! With `read`, only the read itself is fitted and scored, without its controls. Stories from CLOSED_FROM on are
//! scored only with `final`. Every arm is fitted on the request's stories and scored on TAKE stories of the same
//! split after the first SKIP, on the same positions.
use qlm_block::fit::reuse::{shuffle, weights, Parent, Position, Request, Step, Weights};
use qlm_block::occurrence::gate::Input;
use qlm_block::occurrence::reuse::Path;
use std::collections::BTreeMap;

mod story_bits;
use story_bits::{check_open, table, Place};

const BINS: usize = 10;

/// Bins of equal size by the read's probability that the next word was used before.
fn calibration(rows: &[Position], w: &Weights) {
    let used = |p: &Position| f64::from(u8::from(p.hit.is_some()));
    let acts = rows.iter().filter(|p| p.gate.is_some());
    let mut at: Vec<(f64, f64)> = acts.map(|p| (p.reuse(w), used(p))).collect();
    println!(
        "  positions with no used word to choose: {}",
        rows.len() - at.len()
    );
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
    check_open(request.take, skip, take, mode == Some("final"));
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

    let place = |p: &Position| Place {
        document: p.document,
        kind: p.kind,
        acts: p.gate.is_some(),
    };
    let places: Vec<Place> = held.iter().map(place).collect();

    println!("read");
    let w = fit(&fitting, &every_input, &every_path);
    show(&request.gate, &w.gate);
    show(&request.paths, &w.words);
    let base: Vec<f64> = held.iter().map(|p| p.target / ln2).collect();
    let read = bits(&held, &w);
    let mean_bits = -base.iter().sum::<f64>() / base.len() as f64;
    println!("  base {mean_bits:.4} bits a position");
    table(&places, &base, &read);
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
        table(&places, &base, &control);
        calibration(&held, &w);
        println!("  the read against it, paired");
        table(&places, &control, &read);
    }
}
