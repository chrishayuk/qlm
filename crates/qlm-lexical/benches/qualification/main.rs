use criterion::{criterion_group, criterion_main, Criterion};
use qlm_lexical::Model;
use std::time::Duration;
fn measure(c: &mut Criterion) {
    let docs: Vec<_> = include_str!("../../fixtures/teaching.txt")
        .lines()
        .cycle()
        .take(100)
        .map(str::to_owned)
        .collect();
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("graph.db");
    let pin = Model::build(&path, &docs).unwrap();
    let m = Model::open(&path, &pin).unwrap();
    c.bench_function("predict", |b| {
        b.iter(|| m.predict(std::hint::black_box(b"The little ")).unwrap())
    });
}
criterion_group! {name=qualification;config=Criterion::default().sample_size(12).measurement_time(Duration::from_secs(1)).warm_up_time(Duration::from_millis(250));targets=measure}
criterion_main!(qualification);
