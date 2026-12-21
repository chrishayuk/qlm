//! SPIKE: held-out bits of the story reuse read over a frozen checkpoint. Evidence only.
//! reuse_spike CKPT FIT_MANIFEST FIT_SHA FIT_ROLE FIT_DOCS HELD_MANIFEST HELD_SHA HELD_ROLE HELD_SKIP HELD_DOCS
use qlm_block::fit::corpus::documents;
use qlm_block::fit::native::{AtLimit, Limits};
use qlm_block::fit::reuse::{fit, log_prob, observe, shuffle, Kind, Position, FEATURES, K};
use qlm_block::{Composition, Model, Sections};
use qlm_format::Checkpoint;
use std::collections::BTreeMap;

fn table(rows: &[Position], theta: &[f64]) {
    let ln2 = std::f64::consts::LN_2;
    let mut by: BTreeMap<Option<Kind>, (f64, f64, BTreeMap<usize, f64>, usize)> = BTreeMap::new();
    for p in rows {
        let (a, b) = (-p.target / ln2, -log_prob(p, theta, None) / ln2);
        for k in [None, Some(p.kind)] {
            let e = by.entry(k).or_default();
            e.0 += a;
            e.1 += b;
            *e.2.entry(p.document).or_default() += a - b;
            e.3 += 1;
        }
    }
    for (k, (a, b, docs, n)) in by {
        let n = n as f64;
        let gain = (a - b) / n;
        let per = n / docs.len() as f64;
        let m = docs.len() as f64;
        let mean = docs.values().sum::<f64>() / m;
        let var = docs.values().map(|x| (x - mean).powi(2)).sum::<f64>() / (m - 1.0);
        let se = (var / m).sqrt() / per;
        let name = k.map_or("all".into(), |k| format!("{k:?}"));
        println!(
            "  {name:8} n={n:7} base={:.4} read={:.4} gain={gain:+.4} ci95=[{:+.4},{:+.4}]",
            a / n,
            b / n,
            gain - 1.96 * se,
            gain + 1.96 * se
        );
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let ck = Checkpoint::open(&a[0]).unwrap();
    let sections = Sections::from_checkpoint(&ck).unwrap();
    let mem = sections.exact.clone().unwrap();
    let rarity: Vec<f64> = mem.unigram().iter().map(|p| -p.ln() / 10.0).collect();
    let composition = Composition::from_sections(sections, &ck.vocab).unwrap();
    let model = Model::from_checkpoint_base_only(&ck).unwrap();
    let unknown = ck.vocab.iter().position(|w| w == "<unk>").map(|i| i as u32);
    let read = |m: usize, skip: usize, n: usize| {
        let source = (a[m].clone().into(), a[m + 1].clone(), a[m + 2].clone());
        let docs = documents(&source, &ck.vocab, &|| false).unwrap();
        let docs: Vec<_> = docs.into_iter().skip(skip).take(n).collect();
        observe(&model, &composition, &docs, unknown, &rarity).unwrap()
    };
    let number = |i: usize| a[i].parse::<usize>().unwrap();
    let began = std::time::Instant::now();
    let mut train = read(1, 0, number(4));
    let mut held = read(5, number(8), number(9));
    println!(
        "checkpoint {} fit positions {} held positions {} observed in {:?}",
        ck.id,
        train.len(),
        held.len(),
        began.elapsed()
    );
    let limits = Limits {
        positions: usize::MAX,
        values: usize::MAX,
        iterations: 500,
        trials: 40,
        memory: 10,
        gtol: 1e-6,
        ftol: 1e-10,
        at_limit: AtLimit::Keep,
    };
    let only = |names: &[&str]| std::array::from_fn::<bool, K, _>(|i| names.contains(&FEATURES[i]));
    let without =
        |prefix: &str| std::array::from_fn::<bool, K, _>(|i| !FEATURES[i].contains(prefix));
    let run = |name: &str, train: &[Position], held: &[Position], keep: [bool; K], show: bool| {
        let e = fit(train, &keep, 1e-6, limits).unwrap();
        println!(
            "{name}: {:?} {} iterations, loss {:.5}",
            e.criterion, e.iterations, e.loss
        );
        if show {
            for (n, t) in FEATURES.iter().zip(&e.parameters) {
                println!("    {n:26} {t:+.4}");
            }
        }
        table(held, &e.parameters);
    };
    run("full", &train, &held, [true; K], true);
    run("used only", &train, &held, only(&["used"]), false);
    run("no links", &train, &held, without("link"), false);
    run("no rarity", &train, &held, without("rarity"), false);
    run("no base term", &train, &held, without("base"), false);
    shuffle(&mut train);
    shuffle(&mut held);
    run("shuffled candidates", &train, &held, [true; K], false);
}
