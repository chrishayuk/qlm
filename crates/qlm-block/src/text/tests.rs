use super::*;
use crate::{bench_data, Policy, StoryLimits, StorySession};

/// Bit for bit what the present runtime gives, over sentences of every length up to 40.
#[test]
fn the_base_prediction_equals_the_present_one() {
    for memory in [false, true] {
        let m = bench_data::model(bench_data::Sizes::SMALL, memory, 21);
        let limits = StoryLimits { max_tokens: 600 };
        let mut old = StorySession::new(&m, Policy::Threshold, limits).unwrap();
        let mut text = Text::new().unwrap();
        let (mut seed, mut left) = (7usize, 0);
        for i in 0..500 {
            let open = text.open().unwrap();
            let words = words(&text.graph().unwrap(), open.sentence).unwrap();
            let state = m.state_after(&words);
            assert_eq!(state, old.readout_input(), "{i}");
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let word = if left == 0 {
                m.end()
            } else {
                (seed >> 33) % m.v
            };
            left = if left == 0 {
                (seed >> 40) % 40
            } else {
                left - 1
            };
            old.push_unscored(word).unwrap();
            text.push(word, word == m.end()).unwrap();
        }
        knotrail::ordered2::verify_history(&text.store, text.at, 1 << 30).unwrap();
    }
}

/// Not a check: what a push and a read cost. Run with `--release --ignored --nocapture`.
#[test]
#[ignore]
fn costs() {
    use std::time::Instant;
    let mut text = Text::new().unwrap();
    let (mut push, mut read) = (0., 0.);
    for i in 1..=4000usize {
        let t = Instant::now();
        text.push(i % 700, i % 14 == 0).unwrap();
        push += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let s = text.open().unwrap().sentence;
        std::hint::black_box(words(&text.graph().unwrap(), s).unwrap());
        read += t.elapsed().as_secs_f64();
        if [250, 500, 1000, 2000, 4000].contains(&i) {
            let alone = knotrail::ordered2::compact(&text.store, &[text.at], 1 << 30).unwrap();
            println!(
                "{i} words: push {:.0} us, read {:.1} us, store {} KB, compacted history {} KB",
                push * 1e6 / i as f64,
                read * 1e6 / i as f64,
                text.store.in_memory() / 1000,
                alone.bytes().len() / 1000
            );
        }
    }
}
