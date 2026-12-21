//! Held-out bits, controls and calibration of a count-and-recency fit. Evidence only: it writes no checkpoint.
//! reuse_report REQUEST SKIP TAKE [read]
//! With `read`, only the read itself is fitted and scored, without its controls.
//! Every arm is fitted on the request's stories and scored on TAKE stories of the same split after the first SKIP.
use qlm_block::fit::reuse::{shuffle, weights, Kind, Parent, Position, Request};
use qlm_block::occurrence::reuse::Path;
use std::collections::BTreeMap;

const Z95: f64 = 1.96;
const BINS: usize = 10;
/// Stories from here on are closed: they are kept to judge a second version of the read.
const CLOSED_FROM: usize = 2400;

fn table(rows: &[Position], theta: &[f64]) {
    let ln2 = std::f64::consts::LN_2;
    #[derive(Default)]
    struct Sum {
        base: f64,
        read: f64,
        by_story: BTreeMap<usize, f64>,
        n: usize,
    }
    let mut by: BTreeMap<Option<Kind>, Sum> = BTreeMap::new();
    for p in rows {
        let (a, b) = (-p.target / ln2, -p.log_prob(theta) / ln2);
        for k in [None, Some(p.kind)] {
            let e = by.entry(k).or_default();
            e.base += a;
            e.read += b;
            *e.by_story.entry(p.document).or_default() += a - b;
            e.n += 1;
        }
    }
    for (k, s) in by {
        let (n, m) = (s.n as f64, s.by_story.len() as f64);
        let gain = (s.base - s.read) / n;
        let mean = s.by_story.values().sum::<f64>() / m;
        let var = s.by_story.values().map(|x| (x - mean).powi(2)).sum::<f64>() / (m - 1.0);
        let half = Z95 * (var / m).sqrt() * m / n;
        let name = k.map_or("all".into(), |k| format!("{k:?}"));
        println!(
            "  {name:13} n={:7} base={:.4} read={:.4} gain={gain:+.4} ci95=[{:+.4},{:+.4}]",
            s.n,
            s.base / n,
            s.read / n,
            gain - half,
            gain + half
        );
    }
}

/// Bins of equal size by the read's probability that the next word was used before.
fn calibration(rows: &[Position], theta: &[f64]) {
    let used = |p: &Position| f64::from(u8::from(p.hit.is_some()));
    let mut at: Vec<(f64, f64)> = rows.iter().map(|p| (p.reuse(theta), used(p))).collect();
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
fn worst(rows: &[Position], theta: &[f64]) {
    let ln2 = std::f64::consts::LN_2;
    let mut stories: BTreeMap<usize, f64> = BTreeMap::new();
    let mut words: Vec<f64> = vec![];
    for p in rows {
        let loss = (p.target - p.log_prob(theta)) / ln2;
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

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let request: Request = serde_json::from_slice(&std::fs::read(&a[0]).unwrap()).unwrap();
    let number = |i: usize| a[i].parse::<usize>().unwrap();
    let (skip, take) = (number(1), number(2));
    assert!(
        skip >= request.take,
        "the scored stories must not be fitted on"
    );
    assert!(
        skip + take <= CLOSED_FROM,
        "stories from {CLOSED_FROM} on are closed"
    );
    let never = || false;
    let arm = |name: &str, request: &Request, shuffled: bool| {
        let parent = Parent::open(request).unwrap();
        let rows = |skip, take| {
            let docs = parent
                .stories(&request.stories, skip, take, &never)
                .unwrap();
            let mut rows = parent.observe(&docs, request.limits.values).unwrap();
            if shuffled {
                shuffle(&mut rows);
            }
            rows
        };
        let fitting = rows(0, request.take);
        let e = weights(
            &fitting,
            request.paths.len(),
            request.ridge,
            request.limits,
            &never,
            &|_| (),
        )
        .unwrap();
        drop(fitting);
        println!(
            "{name}: {:?} after {} iterations, loss {:.5}",
            e.criterion, e.iterations, e.loss
        );
        for (p, w) in request.paths.iter().zip(&e.parameters) {
            println!("    {p:?} {w:+.4}");
        }
        let held = rows(skip, take);
        table(&held, &e.parameters);
        calibration(&held, &e.parameters);
        worst(&held, &e.parameters);
    };
    arm("read", &request, false);
    if a.get(3).is_some_and(|x| x == "read") {
        return;
    }
    arm("shuffled candidates", &request, true);
    let base_only = Request {
        paths: vec![Path::BaseLogp],
        ..request.clone()
    };
    arm("base log-probability only", &base_only, false);
}
