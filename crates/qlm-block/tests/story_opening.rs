//! The sentence-opening operator (`story-opening/1`): applied only at the first token of a
//! sentence after the story's first, as `+ weight · delta` renormalised after every other
//! correction; validated; carried by the checkpoint and refused without its requirement.

mod common;

use common::story_ck::{checkpoint, load, tmp};
use common::{memory, PARAMS};
use qlm_block::bench_data::{self, lcg};
use qlm_block::*;
use serde_json::json;

fn opening(v1: usize, weight: f64) -> Opening {
    let mut s = 77;
    Opening {
        delta: (0..v1).map(|_| lcg(&mut s) * 3.0).collect(),
        weight,
        source: "test".into(),
    }
}

fn logits(v1: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..v1).map(|_| lcg(&mut s)).collect()
}

#[test]
fn the_operator_applies_at_later_sentence_openings_only() {
    let v = 30;
    let base = memory(v + 1, PARAMS, 5);
    let op = opening(v + 1, 0.8);
    let mem = base.with_opening(Some(op.clone())).unwrap();
    let mut st = StoryState::new(v, StoryLimits { max_tokens: 100 });
    let check = |st: &StoryState, applies: bool| {
        let z = logits(v + 1, 3 + st.tokens() as u64);
        let a = base.log_probs(z.clone(), &base.sentence_terms(st), st);
        let b = mem.log_probs(z, &mem.sentence_terms(st), st);
        // expected: a + w delta, renormalised (the harness's open_prior step)
        let mut e: Vec<f64> = a
            .iter()
            .zip(&op.delta)
            .map(|(x, d)| x + if applies { op.weight * d } else { 0.0 })
            .collect();
        let lse = e.iter().map(|x| x.exp()).sum::<f64>().ln();
        e.iter_mut().for_each(|x| *x -= lse);
        for (x, y) in b.iter().zip(&e) {
            assert!((x - y).abs() < 1e-12, "{x} vs {y}");
        }
    };
    check(&st, false); // the story's first sentence opens without the operator
    st.push(4).unwrap();
    check(&st, false); // mid-sentence
    st.push(v).unwrap();
    check(&st, true); // the second sentence's first token
    st.push(5).unwrap();
    check(&st, false);
    // a zero weight is the memory without the operator
    let z = logits(v + 1, 11);
    let mut st2 = StoryState::new(v, StoryLimits { max_tokens: 100 });
    st2.push(4).unwrap();
    st2.push(v).unwrap();
    let off = base.with_opening(Some(opening(v + 1, 0.0))).unwrap();
    assert_eq!(
        off.log_probs(z.clone(), &off.sentence_terms(&st2), &st2),
        base.log_probs(z, &base.sentence_terms(&st2), &st2)
    );
}

#[test]
fn malformed_operators_are_refused() {
    let mem = memory(31, PARAMS, 5);
    assert!(mem.with_opening(Some(opening(30, 1.0))).is_err());
    assert!(mem.with_opening(Some(opening(31, f64::NAN))).is_err());
    let mut o = opening(31, 1.0);
    o.delta[3] = f64::INFINITY;
    assert!(mem.with_opening(Some(o)).is_err());
    assert!(mem.with_opening(None).unwrap().opening.is_none());
}

#[test]
fn the_operator_round_trips_and_needs_its_requirement() {
    let dir = tmp("open");
    let base = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    let mem = memory(base.v1(), PARAMS, 13)
        .with_opening(Some(opening(base.v1(), 1.25)))
        .unwrap();
    let (sec, arr) = mem.opening_to_checkpoint().unwrap();
    let with = |req: bool, sec: Option<serde_json::Value>| {
        let (sec, arr) = (sec.clone(), arr.clone());
        checkpoint(&dir, &base, &mem, move |cfg, ar| {
            if req {
                cfg["requires"] = json!(["story/1", "story-opening/1"]);
            }
            if let Some(s) = sec {
                cfg["story_opening"] = s;
                ar.insert("story_opening".into(), arr);
            }
        })
    };
    let got = load(with(true, Some(sec.clone()))).unwrap();
    assert_eq!(got.story.as_ref().unwrap().opening, mem.opening);
    // without the requirement, or the requirement without the section: refused
    assert!(load(with(false, Some(sec.clone()))).is_err());
    assert!(load(with(true, None)).is_err());
    // a bad weight is refused
    let mut bad = sec.clone();
    bad["weight"] = json!("x");
    assert!(load(with(true, Some(bad))).is_err());
    // a story checkpoint without the operator loads without one
    assert!(load(with(false, None))
        .unwrap()
        .story
        .unwrap()
        .opening
        .is_none());
    let _ = std::fs::remove_dir_all(&dir);
}
