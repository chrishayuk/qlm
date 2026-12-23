//! Historical distribution fixtures applied one graph observation at a time.
use super::read::{AnswerRead, ValueKernel, ValueRead, ValueReadConfig, ValueReadState};
use crate::{AnswerTable, QuestionStatus, SpellVocab};
use serde_json::Value as J;
use std::collections::HashMap;
fn fixture() -> J {
    serde_json::from_str(include_str!("../../tests/fixtures/quantity.json")).unwrap()
}
pub fn lp_at(pos: usize, n: usize) -> Vec<f64> {
    let raw: Vec<f64> = (0..n)
        .map(|j| 2.0 * (0.53 * j as f64 + 0.21 * pos as f64).sin() + 0.3 * (1.7 * j as f64).cos())
        .collect();
    let lz = qlm_wgraph::linalg::logsumexp(&raw);
    raw.iter().map(|x| x - lz).collect()
}

pub fn session_fixture(f: &J) -> (ValueReadConfig, AnswerTable) {
    let s = &f["session"];
    let base: Vec<_> = s["base"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| w.as_str().unwrap().to_owned())
        .collect();
    let vocab = SpellVocab::new(
        base.len(),
        0,
        s["symbols"].as_str().unwrap().chars().collect(),
        s["fallback"].as_u64().unwrap() as usize,
    )
    .unwrap();
    let base_words: HashMap<String, u32> = base
        .iter()
        .enumerate()
        .map(|(i, w)| (w.clone(), i as u32))
        .collect();
    let cfg = ValueReadConfig {
        vocab,
        end: base_words["<end>"],
        base_words: std::sync::Arc::new(base_words),
        sign: "-".into(),
        min_lam: s["min_lam"].as_f64().unwrap(),
        post_mu: s["post_mu"].as_f64().unwrap(),
    };
    let table = (s["table"].as_object().unwrap().iter())
        .map(|(st, c)| {
            let c = c
                .as_object()
                .unwrap()
                .iter()
                .map(|(a, n)| (a.clone(), n.as_f64().unwrap()))
                .collect();
            (QuestionStatus::parse(st).unwrap(), c)
        })
        .collect();
    (
        cfg,
        AnswerTable::new(table, s["smoothing"].as_f64().unwrap()).unwrap(),
    )
}
#[test]
fn value_read_matches_the_reference() {
    let f = fixture();
    let (cfg, table) = session_fixture(&f);
    let n = cfg.vocab.len();
    let (spell, eow) = (cfg.vocab.spell_id(), cfg.vocab.eow_id());
    let mut checked = 0;
    for run in f["session"]["runs"].as_array().unwrap() {
        let kernel = ValueKernel::new(cfg.clone()).unwrap();
        let mut state = ValueReadState::default();
        let mut words = 0usize;
        let mut spelling = false;
        for (pos, (t, want)) in (run["tokens"].as_array().unwrap().iter())
            .zip(run["out"].as_array().unwrap())
            .enumerate()
        {
            let t = t.as_u64().unwrap() as u32;
            let lp = lp_at(pos, n);
            let read = match run["reads"].get(words.to_string()) {
                Some(r) => ValueRead {
                    lam: r[0].as_f64().unwrap(),
                    values: (r[1].as_array().unwrap().iter())
                        .map(|x| (x[0].as_str().unwrap().to_string(), x[1].as_f64().unwrap()))
                        .collect(),
                },
                None => ValueRead::default(),
            };
            let answer = (run["answers"].get(words.to_string())).and_then(|a| {
                let st = QuestionStatus::parse(a[1].as_str()?)?;
                Some(AnswerRead {
                    lam: a[0].as_f64().unwrap(),
                    answers: table.distribution(st)?,
                })
            });
            let got = kernel
                .next_recorded(&state, &lp, answer.as_ref(), &read, |_, _, _| {})
                .unwrap();
            let want: HashMap<usize, f64> = (want.as_array().unwrap().iter())
                .map(|x| (x[0].as_u64().unwrap() as usize, x[1].as_f64().unwrap()))
                .collect();
            for (j, &g) in got.iter().enumerate() {
                match want.get(&j) {
                    Some(&w) => assert!((g - w).abs() < 1e-12, "pos {pos} id {j}: {g} vs {w}"),
                    None => assert_eq!(g, f64::NEG_INFINITY),
                }
            }
            checked += 1;
            state = kernel
                .advance(state, t, &lp, answer.as_ref(), &read)
                .unwrap();
            if t == spell && !spelling {
                spelling = true;
            } else if spelling {
                if t == eow {
                    spelling = false;
                    words += 1;
                }
            } else {
                words += 1;
            }
            assert_eq!(state.spell.is_some(), spelling);
        }
    }
    assert!(checked > 40);
}
#[test]
fn value_read_contracts_and_errors() {
    let (cfg, _) = session_fixture(&fixture());
    let n = cfg.vocab.len();
    let lp = lp_at(0, n);
    let kernel = ValueKernel::new(cfg.clone()).unwrap();
    let mut state = ValueReadState::default();
    let project = |state: &ValueReadState, lp: &[f64], read: &ValueRead| {
        kernel.next_recorded(state, lp, None, read, |_, _, _| {})
    };
    // no read, or a read below min_lam: the backend unchanged
    assert_eq!(project(&state, &lp, &ValueRead::default()).unwrap(), lp);
    let weak = ValueRead {
        lam: 0.05,
        values: vec![("12".into(), 1.0)],
    };
    assert_eq!(project(&state, &lp, &weak).unwrap(), lp);
    for text in ["99é", "-99é"] {
        let invalid = ValueRead {
            lam: 0.5,
            values: vec![(text.into(), 1.)],
        };
        assert!(project(&state, &lp, &invalid)
            .unwrap_err()
            .contains("outside spelling alphabet"));
        assert!(kernel
            .advance(state.clone(), cfg.vocab.spell_id(), &lp, None, &invalid)
            .is_err());
        assert!(state.spell.is_none());
    }
    // a read: the mixture is normalised, and puts the value's mass on its word
    let r = ValueRead {
        lam: 0.5,
        values: vec![("12".into(), 0.5), ("999".into(), 0.5)],
    };
    let out = project(&state, &lp, &r).unwrap();
    let z: f64 = out.iter().map(|x| x.exp()).sum();
    assert!((z - 1.0).abs() < 1e-12);
    let i12 = cfg.base_words["12"] as usize;
    assert!((out[i12].exp() - (0.5 * lp[i12].exp() + 0.25)).abs() < 1e-12);
    // the spelled value's posterior carries to its digits: after SPELL, "9" is most likely
    state = kernel
        .advance(state, cfg.vocab.spell_id(), &lp, None, &r)
        .unwrap();
    let out = project(&state, &lp, &r).unwrap();
    let nine = cfg.vocab.first_char_id() as usize + cfg.vocab.symbol('9').unwrap();
    assert!(out[nine].exp() > 0.4);
    // errors: wrong length, a base token inside a spelled word, a token outside the vocabulary
    assert!(project(&state, &lp[1..], &r).is_err());
    assert!(kernel.advance(state.clone(), 3, &lp, None, &r).is_err());
    assert!(kernel
        .advance(state.clone(), n as u32, &lp, None, &r)
        .is_err());
    let mut bad = cfg.clone();
    bad.post_mu = 1.5;
    assert!(ValueKernel::new(bad).is_err());
    let mut bad = cfg.clone();
    std::sync::Arc::make_mut(&mut bad.base_words).insert("x".into(), n as u32);
    assert!(ValueKernel::new(bad).is_err());
}

#[test]
fn settlement_uses_only_the_current_offer_even_after_a_competing_read() {
    let (cfg, _) = session_fixture(&fixture());
    let token = cfg.base_words["12"];
    let lp = lp_at(0, cfg.vocab.len());
    let kernel = ValueKernel::new(cfg).unwrap();
    let offered = ValueRead {
        lam: 0.5,
        values: vec![("12".into(), 1.)],
    };
    let absent = ValueRead::default();
    let state = ValueReadState::default();
    let advance = |r| kernel.advance(state.clone(), token, &lp, None, r).unwrap();
    let expected = advance(&offered);
    assert!(expected.answered);
    kernel
        .next_recorded(&state, &lp, None, &offered, |_, _, _| {})
        .unwrap();
    assert!(!advance(&absent).answered);
    kernel
        .next_recorded(&state, &lp, None, &absent, |_, _, _| {})
        .unwrap();
    assert_eq!(advance(&offered), expected);
}
