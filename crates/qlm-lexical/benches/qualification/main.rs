use criterion::{criterion_group, criterion_main, BatchSize, Criterion, Throughput};
use qlm_lexical::Model;
use std::{hint::black_box, time::Duration};
use tempfile::TempDir;

fn fresh(docs: &[String]) -> (TempDir, String) {
    let tmp = tempfile::tempdir().unwrap();
    let pin = Model::build(&tmp.path().join("model.db"), docs).unwrap();
    (tmp, pin)
}
fn measure(c: &mut Criterion) {
    let docs: Vec<_> = include_str!("../../fixtures/teaching.txt")
        .lines()
        .cycle()
        .take(100)
        .map(str::to_owned)
        .collect();
    let (t, pin) = fresh(&docs);
    let db = t.path().join("model.db");
    let m = Model::open(&db, &pin).unwrap();
    let key = (1..=docs[0].len())
        .flat_map(|end| m.spans_at(0, end).unwrap())
        .find(|e| e.contributes)
        .expect("positive control missing")
        .key;
    let mut build = c.benchmark_group("acquisition");
    build.throughput(Throughput::Bytes(docs.iter().map(|s| s.len() as u64).sum()));
    build.bench_function("ingest_discover_qualify_publish", |b| {
        b.iter_batched(
            tempfile::tempdir,
            |tmp| {
                let tmp = tmp.unwrap();
                let pin = Model::build(&tmp.path().join("model.db"), &docs).unwrap();
                (tmp, pin)
            },
            BatchSize::PerIteration,
        )
    });
    build.throughput(Throughput::Elements(m.inventory().0 as u64));
    build.bench_function("cold_reconstruct_all_candidates", |b| {
        b.iter(|| Model::open(&db, &pin).unwrap())
    });
    build.throughput(Throughput::Elements(m.words(0).unwrap().len() as u64));
    build.bench_function("identity_materialisation", |b| {
        b.iter(|| m.words(0).unwrap())
    });
    build.throughput(Throughput::Elements(1));
    build.bench_function("independent_qualification_audit", |b| {
        b.iter(|| m.audit(&key, 65536).unwrap())
    });
    build.finish();
    let mut p = c.benchmark_group("prediction");
    p.throughput(Throughput::Elements(1));
    p.bench_function("next_byte", |b| {
        b.iter(|| m.predict(black_box(b"The happy girl ")).unwrap())
    });
    p.bench_function("retrieve_candidates", |b| {
        b.iter(|| m.proposals(black_box("The happy girl")).unwrap())
    });
    for len in [4, 16, 64, 256] {
        let value = "λ".repeat(len / 2);
        p.throughput(Throughput::Bytes(len as u64));
        p.bench_function(format!("novel_utf8_{len}"), |b| {
            b.iter(|| m.score(black_box(&value)).unwrap())
        });
    }
    p.finish();
    for op in ["append", "withdraw", "restore"] {
        c.bench_function(&format!("persistence/{op}"), |b| {
            b.iter_batched(
                || {
                    let (tmp, mut parent) = fresh(&docs);
                    if op == "restore" {
                        parent =
                            Model::set_span(&tmp.path().join("model.db"), &parent, &key, false)
                                .unwrap();
                    }
                    (tmp, parent)
                },
                |(tmp, parent)| {
                    let path = tmp.path().join("model.db");
                    let child = if op == "append" {
                        Model::append(&path, &parent, &docs[..1])
                    } else {
                        Model::set_span(&path, &parent, &key, op == "restore")
                    }
                    .unwrap();
                    (tmp, child)
                },
                BatchSize::PerIteration,
            )
        });
    }
}
criterion_group! {name=qualification;config=Criterion::default().sample_size(12).measurement_time(Duration::from_secs(1)).warm_up_time(Duration::from_millis(250));targets=measure}
criterion_main!(qualification);
