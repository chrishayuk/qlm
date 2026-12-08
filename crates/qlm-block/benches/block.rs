//! Microbenchmarks of the embedding-native block at the 10k TinyStories FBLOCK's sizes
//! (V 8,525, d 32, DQ 16, 1,024 memory keys), on synthetic weights and a 20-word sentence.
//! Intervention is benchmarked against the full re-run it replaces.

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use qlm_block::readout::linear;
use qlm_block::{bench_data, Intervention, Policy, ReadPath, Session};

fn bench(c: &mut Criterion) {
    let seq = bench_data::sentence(20, bench_data::Sizes::TS10K.v, 1);
    for (name, mem) in [("F1", false), ("F3", true)] {
        let m = bench_data::model(bench_data::Sizes::TS10K, mem, 2);
        let tr = m.run(&seq, &Policy::Threshold);
        let t = (2..seq.len())
            .rev()
            .find(|&t| !tr.routes[t].is_empty())
            .expect("a read");
        let node = (0..t - 1)
            .find(|j| tr.routes[t].iter().all(|s| s.node != *j))
            .unwrap();
        let mut routes = tr.routes.clone();
        routes[t][0].node = node;
        c.bench_function(&format!("{name} run (20 words)"), |b| {
            b.iter(|| m.run(black_box(&seq), &Policy::Threshold))
        });
        c.bench_function(&format!("{name} intervene one slot"), |b| {
            b.iter(|| {
                m.intervene(
                    &tr,
                    &[Intervention::ReplaceSlot {
                        pos: t,
                        slot: 0,
                        node,
                    }],
                )
            })
        });
        c.bench_function(&format!("{name} full re-run for the same change"), |b| {
            b.iter(|| m.run(&seq, &Policy::Explicit(routes.clone())))
        });
        c.bench_function(&format!("{name} slot alternatives (one slot)"), |b| {
            b.iter(|| m.slot_alternatives(&tr, t, 0))
        });
    }
    let (n, dd, v) = (2560, 96, bench_data::Sizes::TS10K.v + 1);
    let mut s = 3;
    let x: Vec<f64> = (0..n * dd).map(|_| bench_data::lcg(&mut s)).collect();
    let w: Vec<f64> = (0..(dd + 1) * v)
        .map(|_| 0.1 * bench_data::lcg(&mut s))
        .collect();
    let y: Vec<usize> = (0..n).map(|i| (i * 31) % v).collect();
    let mut g = c.benchmark_group("linear readout (2,560 x 96 states, 8,526 classes)");
    g.sample_size(10);
    g.bench_function("nll + gradient", |b| {
        b.iter(|| linear::nll_grad(black_box(&x), &y, dd, &w, v))
    });
    g.bench_function("nll only", |b| {
        b.iter(|| linear::nll(black_box(&x), &y, dd, &w, v))
    });
    g.finish();
}

/// Long context: one incremental step's cost against the stored context. Stored context grows
/// without bound; the read budget (4 slots) and memory budget (4 keys) are fixed; the search cost
/// (scoring every stored node) grows linearly. Synthetic F3 (v2 memory) at the 10k model's sizes.
/// Each size is measured on both read paths: the token array and the token graph
/// (`qlm_block::token_graph`).
fn long_context(c: &mut Criterion) {
    let mut m = bench_data::model(bench_data::Sizes::TS10K, true, 4);
    m.memory = Some(m.memory.take().unwrap().v2());
    let mut g = c.benchmark_group("session step against stored context");
    g.sample_size(10);
    for n in [128usize, 1024, 10240, 102400] {
        let ctx = bench_data::sentence(n, m.v, 5);
        let mut s = Session::new(&m, Policy::Threshold).unwrap();
        for &t in &ctx[..n] {
            s.push_unscored(t);
        }
        g.bench_function(format!("{n} stored nodes"), |b| {
            b.iter(|| black_box(s.next_logits_uncached()))
        });
        g.bench_function(format!("{n} stored nodes: addressing only"), |b| {
            b.iter(|| black_box(m.route_at(s.tokens(), n, &Policy::Threshold)))
        });
        let path = ReadPath::Graph { max_tokens: n };
        let mut sg = Session::on_path(&m, Policy::Threshold, path).unwrap();
        for &t in &ctx[..n] {
            sg.push_unscored(t);
        }
        assert_eq!(sg.next_logits_uncached(), s.next_logits_uncached());
        g.bench_function(format!("{n} stored nodes (graph)"), |b| {
            b.iter(|| black_box(sg.next_logits_uncached()))
        });
        let tg = sg.token_graph().unwrap();
        g.bench_function(format!("{n} stored nodes: addressing only (graph)"), |b| {
            b.iter(|| black_box(m.route_on_graph(tg, &Policy::Threshold).unwrap()))
        });
    }
    g.finish();
}

criterion_group!(benches, bench, long_context);
criterion_main!(benches);
