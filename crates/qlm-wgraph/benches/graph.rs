//! Core engine benchmarks on deterministic synthetic stories (see `bench_data`).
//!
//!     cargo bench -p qlm-wgraph            (or: make bench)
//!
//! Throughput is reported per token. Results on a loaded machine are comparable to each
//! other only; `make bench` records the load average beside them.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use qlm_wgraph::{
    bench_data, count_lift, count_lift_parallel, story_probs_many, Graph, Op, Predict, Program,
    ValueKind,
};
use std::hint::black_box;

fn setup() -> (bench_data::Corpus, Vec<Op>, Vec<qlm_wgraph::LiftTable>) {
    let c = bench_data::corpus(7, 120, 15, 4000);
    let lift_st = &c.stories[..60];
    let l1 = count_lift(lift_st, &[], &[], "w", "w", &c.cls, c.end, false);
    let op1 = Op::new("w", "w", ValueKind::Successor);
    let l2 = count_lift(
        lift_st,
        std::slice::from_ref(&op1),
        std::slice::from_ref(&l1),
        "p1",
        "p1b",
        &c.cls,
        c.end,
        false,
    );
    let ops = vec![op1, Op::new("p1", "p1b", ValueKind::Word)];
    (c, ops, vec![l1, l2])
}

fn bench_graph(cr: &mut Criterion) {
    let (c, ops, lifts) = setup();
    let test: Vec<Vec<i64>> = c.flat()[60..].to_vec();
    let ntok: usize = test.iter().map(Vec::len).sum();

    let mut g = cr.benchmark_group("graph");
    g.throughput(Throughput::Elements(ntok as u64));
    g.sample_size(10);
    g.bench_function("add only (no passes)", |b| {
        b.iter(|| {
            for toks in &test {
                let mut gr = Graph::new(&[], vec![], c.cls.clone(), c.end, false, Predict::Final);
                for &t in toks {
                    gr.add(t);
                }
                black_box(gr.len());
            }
        })
    });
    for (name, n_ops, frozen, predict) in [
        ("1 pass (w,w,succ), final", 1, false, Predict::Final),
        ("1 pass, identity", 1, false, Predict::Identity),
        ("2 passes with revision", 2, false, Predict::Final),
        ("2 passes, frozen", 2, true, Predict::Final),
    ] {
        let prog = Program::new(
            &ops[..n_ops],
            lifts[..n_ops].to_vec(),
            c.cls.clone(),
            c.end,
            frozen,
            predict,
        );
        g.bench_with_input(
            BenchmarkId::new("story_probs sequential", name),
            &prog,
            |b, prog| {
                b.iter(|| {
                    for toks in &test {
                        black_box(Graph::from_program(prog.clone()).story_probs(toks, &c.p_uni));
                    }
                })
            },
        );
        g.bench_with_input(
            BenchmarkId::new("story_probs parallel", name),
            &prog,
            |b, prog| b.iter(|| black_box(story_probs_many(prog, &test, &c.p_uni))),
        );
    }
    g.finish();

    let lift_st = &c.stories[..60];
    let lt: usize = lift_st
        .iter()
        .map(|st| st.iter().map(|s| s.len() + 1).sum::<usize>())
        .sum();
    let mut g = cr.benchmark_group("count_lift");
    g.throughput(Throughput::Elements(lt as u64));
    g.sample_size(10);
    g.bench_function("(w,w) sequential", |b| {
        b.iter(|| {
            black_box(count_lift(
                lift_st,
                &[],
                &[],
                "w",
                "w",
                &c.cls,
                c.end,
                false,
            ))
        })
    });
    g.bench_function("(w,w) parallel", |b| {
        b.iter(|| {
            black_box(count_lift_parallel(
                lift_st,
                &[],
                &[],
                "w",
                "w",
                &c.cls,
                c.end,
                false,
            ))
        })
    });
    g.bench_function("(p1,p1b) after 1 pass, sequential", |b| {
        b.iter(|| {
            black_box(count_lift(
                lift_st,
                &ops[..1],
                &lifts[..1],
                "p1",
                "p1b",
                &c.cls,
                c.end,
                false,
            ))
        })
    });
    g.bench_function("(p1,p1b) after 1 pass, parallel", |b| {
        b.iter(|| {
            black_box(count_lift_parallel(
                lift_st,
                &ops[..1],
                &lifts[..1],
                "p1",
                "p1b",
                &c.cls,
                c.end,
                false,
            ))
        })
    });
    g.finish();
}

criterion_group!(benches, bench_graph);
criterion_main!(benches);
