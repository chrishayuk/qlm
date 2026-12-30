//! The Rust generation loop (ComposedSession::generate and its greedy and sampled forms), over the composition
//! fixture of compose.rs: each id is what the chooser makes of the session's own distribution, pushed as a
//! statistical id; generation stops after max_tokens ids or the n-th end id (pushed); a chooser's or a push's
//! error ends it with the ids pushed so far; sampling draws one id per uniform at most.

use qlm_block::bench_data;
use qlm_block::compose::*;
use qlm_block::sample::{greedy, Sampler};
use qlm_block::*;
use std::sync::Arc;

fn model() -> Arc<Model> {
    Arc::new(bench_data::model(bench_data::Sizes::SMALL, false, 21))
}

fn session(m: &Arc<Model>) -> ComposedSession<Arc<Model>> {
    // the empty stack (the story session) with the composition's generation loop
    let cfg = ComposeConfig {
        end: m.end() as u32,
        unk: None,
        stages: vec![],
        spell: None,
        numeric: None,
    };
    Composition::new(cfg, ComposeData::default(), m.v1())
        .unwrap()
        .session(m.clone(), Policy::Threshold, 400)
        .unwrap()
}

fn prompt(m: &Model) -> Vec<u32> {
    let mut s: Vec<u32> = bench_data::sentence(4, m.v, 5)
        .into_iter()
        .map(|t| t as u32)
        .collect();
    s.push(m.end() as u32);
    s
}

#[test]
fn greedy_generation_is_the_argmax_of_each_distribution_pushed() {
    let m = model();
    let (mut a, mut b) = (session(&m), session(&m));
    for &t in &prompt(&m) {
        a.push(t).unwrap();
        b.push(t).unwrap();
    }
    let stop = Stop {
        max_tokens: 12,
        end: None,
    };
    let (ids, r) = a.generate_greedy(stop);
    r.unwrap();
    assert_eq!(ids.len(), 12, "max_tokens ids");
    // the same loop by hand: next_log_probs, argmax, push as statistical
    for &t in &ids {
        let lp = b.next_log_probs().unwrap();
        assert_eq!(greedy(&lp) as u32, t);
        b.push_unscored_from(t, qlm_block::state::Mode::Statistical)
            .unwrap();
    }
    assert_eq!(
        a.words().unwrap(),
        b.words().unwrap(),
        "the documents are the same"
    );
    assert_eq!(a.next_log_probs().unwrap(), b.next_log_probs().unwrap());
}

#[test]
fn generation_stops_at_the_nth_end_and_pushes_it() {
    let m = model();
    let mut s = session(&m);
    for &t in &prompt(&m) {
        s.push(t).unwrap();
    }
    let end = m.end() as u32;
    // a chooser that says END every third id
    let mut k = 0;
    let (ids, r) = s.generate(
        Stop {
            max_tokens: 100,
            end: Some((end, 2)),
        },
        |lp| {
            k += 1;
            Ok(if k % 3 == 0 { end as usize } else { greedy(lp) })
        },
    );
    r.unwrap();
    assert_eq!(ids.iter().filter(|&&t| t == end).count(), 2);
    assert_eq!(*ids.last().unwrap(), end, "the end id is pushed");
    assert_eq!(ids.len(), 6);
}

#[test]
fn a_choosers_error_ends_generation_with_the_ids_so_far() {
    let m = model();
    let mut s = session(&m);
    s.push(prompt(&m)[0]).unwrap();
    let mut k = 0;
    let (ids, r) = s.generate(
        Stop {
            max_tokens: 10,
            end: None,
        },
        |lp| {
            k += 1;
            if k == 4 {
                Err("stop here".into())
            } else {
                Ok(greedy(lp))
            }
        },
    );
    assert_eq!(r.unwrap_err(), "stop here");
    assert_eq!(ids.len(), 3);
    // the ids so far are in the document
    let before = s.pushed();
    assert_eq!(before, 4);
    // an id outside the vocabulary is refused, and ends generation the same way: the first id out of range, one
    // that would wrap to a valid id if narrowed to 32 bits, and one past u32 outright
    for bad in [m.v1(), m.v1() + (1usize << 32), usize::MAX >> 1] {
        let (ids, r) = s.generate(
            Stop {
                max_tokens: 10,
                end: None,
            },
            |_| Ok(bad),
        );
        assert!(r.is_err(), "{bad}");
        assert!(ids.is_empty(), "{bad}");
        assert_eq!(s.pushed(), before, "nothing pushed for {bad}");
    }
}

#[test]
fn sampling_draws_at_most_one_id_per_uniform() {
    let m = model();
    let mut s = session(&m);
    for &t in &prompt(&m) {
        s.push(t).unwrap();
    }
    let sampler = Sampler {
        temperature: 1.0,
        top: Some(5),
    };
    let (ids, r) = s.generate_sampled(
        Stop {
            max_tokens: 50,
            end: None,
        },
        sampler,
        &[0.1, 0.5, 0.9],
    );
    r.unwrap();
    assert_eq!(ids.len(), 3);
    // the same uniforms give the same ids
    let mut s2 = session(&m);
    for &t in &prompt(&m) {
        s2.push(t).unwrap();
    }
    let (ids2, _) = s2.generate_sampled(
        Stop {
            max_tokens: 50,
            end: None,
        },
        sampler,
        &[0.1, 0.5, 0.9],
    );
    assert_eq!(ids, ids2);
}
