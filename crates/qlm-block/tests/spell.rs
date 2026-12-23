//! The open vocabulary (qlm_block::spell):
//! - parity with the numpy reference (fixtures/spell.json, q-lm-arch v6/openvocab.py run
//!   unchanged on synthetic data): the character n-gram counted from the same words equals the
//!   reference's tables; every output distribution over the extended vocabulary to 1e-5 (f32
//!   keys, β up to 40) in three configurations (the ov-engine read; recency with max_len 4 and
//!   order 3; λ 0.97 with order 1);
//! - contracts: token extension, spelling and its inverse, Witten-Bell, word mode, the copy
//!   memory, the base pushes;
//! - errors and limits.

use qlm_block::{CharNgram, SpellParams, SpellSession, SpellVocab};
use serde_json::Value;
use std::collections::HashMap;

fn base_lp(pos: usize, v: usize) -> Vec<f64> {
    let raw: Vec<f64> = (0..v)
        .map(|j| 3.0 * (0.37 * j as f64 + 0.1 * pos as f64).sin())
        .collect();
    let lz = qlm_wgraph::linalg::logsumexp(&raw);
    raw.iter().map(|x| x - lz).collect()
}

fn vocab(f: &Value) -> SpellVocab {
    SpellVocab::new(
        f["base"].as_u64().unwrap() as usize,
        f["unk"].as_u64().unwrap() as u32,
        f["symbols"].as_str().unwrap().chars().collect(),
        f["fallback"].as_u64().unwrap() as usize,
    )
    .unwrap()
}

fn ctx_symbols(v: &SpellVocab, s: &str) -> Vec<u16> {
    s.chars()
        .map(|c| {
            if c == '^' {
                CharNgram::BOW
            } else {
                v.symbol(c).unwrap() as u16
            }
        })
        .collect()
}

#[test]
fn sessions_match_the_reference() {
    let f: Value = serde_json::from_str(include_str!("fixtures/spell.json")).unwrap();
    let v = vocab(&f);
    for (name, c) in f["configs"].as_object().unwrap() {
        let order = c["order"].as_u64().unwrap() as usize;
        let words: Vec<(Vec<u16>, f64)> = c["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| {
                // The frozen reference counted eé as e?. Verify its historical
                // numerical tables with those literal symbols, and independently
                // require lossless encoding to reject the original spelling.
                let s = match w.as_str().unwrap() {
                    "eé" => {
                        assert_eq!(
                            v.spell("eé"),
                            Err(qlm_block::spell::EncodeError::UnsupportedCharacter('é'))
                        );
                        "e?"
                    }
                    word => word,
                };
                (
                    s.chars().map(|ch| v.symbol(ch).unwrap() as u16).collect(),
                    1.0,
                )
            })
            .collect();
        let ng = CharNgram::count(&words, order, v.n_sym()).unwrap();
        let want: HashMap<Vec<u16>, Vec<f64>> = c["tables"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| {
                let mut counts = vec![0.0; v.n_sym()];
                for p in e[1].as_array().unwrap() {
                    counts[p[0].as_u64().unwrap() as usize] = p[1].as_f64().unwrap();
                }
                (ctx_symbols(&v, e[0].as_str().unwrap()), counts)
            })
            .collect();
        let got: HashMap<Vec<u16>, Vec<f64>> =
            ng.entries().map(|(k, c)| (k.clone(), c.clone())).collect();
        assert_eq!(got, want, "{name}: n-gram tables");
        let params = SpellParams {
            lam: c["lam"].as_f64().unwrap(),
            half: c["half"].as_f64().unwrap(),
            beta: c["beta"].as_f64().unwrap(),
            max_len: c["max_len"].as_u64().unwrap() as usize,
        };
        let mut worst = 0.0f64;
        for (doc, run) in f["docs"]
            .as_array()
            .unwrap()
            .iter()
            .zip(c["runs"].as_array().unwrap())
        {
            let mut s =
                SpellSession::new(v.clone(), ng.clone(), params, doc.as_array().unwrap().len())
                    .unwrap();
            let mut base_pos = 0;
            for (t, want) in doc.as_array().unwrap().iter().zip(run.as_array().unwrap()) {
                let lp = base_lp(base_pos, v.base);
                let out = s.next_log_probs(Some(&lp)).unwrap();
                let finite: Vec<(usize, f64)> = out
                    .iter()
                    .enumerate()
                    .filter(|(_, x)| x.is_finite())
                    .map(|(j, &x)| (j, x))
                    .collect();
                let want: Vec<(usize, f64)> = want
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|p| (p[0].as_u64().unwrap() as usize, p[1].as_f64().unwrap()))
                    .collect();
                assert_eq!(
                    finite.iter().map(|p| p.0).collect::<Vec<_>>(),
                    want.iter().map(|p| p.0).collect::<Vec<_>>(),
                    "{name}: support"
                );
                for (a, b) in finite.iter().zip(&want) {
                    worst = worst.max((a.1 - b.1).abs());
                }
                if s.push(t.as_u64().unwrap() as u32, None).unwrap().is_some() {
                    base_pos += 1;
                }
            }
        }
        // the copy weights use the reference's f32 keys and dot product; the reference's dot is
        // a BLAS sdot whose accumulation order is the library's: agreement is to f32 level times β
        assert!(worst < 1e-5, "{name}: max |diff| {worst}");
    }
}

// ---- contracts ----

fn small() -> SpellVocab {
    SpellVocab::new(5, 1, vec!['a', 'b', 'c', '?'], 3).unwrap()
}

#[test]
fn token_extension_and_spelling() {
    let v = small();
    assert_eq!(
        (v.spell_id(), v.eow_id(), v.first_char_id(), v.len()),
        (5, 6, 7, 11)
    );
    assert_eq!(
        v.spell("abz"),
        Err(qlm_block::spell::EncodeError::UnsupportedCharacter('z'))
    );
    assert_eq!(v.spell("ab?").unwrap(), vec![5, 7, 8, 10, 6]);
    assert_eq!(v.symbol('?'), Ok(3));
    assert_eq!(v.spelled_words(&[0, 5, 7, 8, 6, 2, 5, 9]), vec!["ab", "c"]);
    assert_eq!(v.char_symbol(6), None);
}

#[test]
fn witten_bell_backs_off_to_uniform() {
    let v = small();
    let ng = CharNgram::count(&[(vec![0, 1], 1.0)], 2, v.n_sym()).unwrap();
    // context "": a, b, EOW once each; T = 3, N = 3
    let p0 = ng.cond(&[2]); // context "c" unseen: the empty context's estimate
    let u = 1.0 / 5.0;
    assert!((p0[0] - (1.0 + 3.0 * u) / 6.0).abs() < 1e-15);
    assert!((p0[2] - (3.0 * u) / 6.0).abs() < 1e-15);
    assert!((ng.cond(&[0]).iter().sum::<f64>() - 1.0).abs() < 1e-12);
}

#[test]
fn word_mode_moves_unk_to_spell_and_tells_the_base_what_to_push() {
    let v = small();
    let ng = CharNgram::count(&[(vec![0, 1], 1.0)], 2, v.n_sym()).unwrap();
    let p = SpellParams {
        lam: 0.9,
        half: 1e9,
        beta: 0.0,
        max_len: 3,
    };
    let mut s = SpellSession::new(v.clone(), ng, p, 16).unwrap();
    let lp = vec![(0.2f64).ln(); 5];
    let out = s.next_log_probs(Some(&lp)).unwrap();
    assert_eq!(out[5], lp[1]);
    assert_eq!(out[1], f64::NEG_INFINITY);
    assert_eq!(s.push(0, None).unwrap(), Some(0));
    assert!(
        s.push(5, None).is_err(),
        "SPELL needs the base distribution here"
    );
    assert_eq!(s.push(5, Some(&lp)).unwrap(), None);
    assert!(s.spelling());
    let sp = s.next_log_probs(None).unwrap();
    assert_eq!(sp[6], f64::NEG_INFINITY, "no empty word");
    assert!((sp.iter().map(|x| x.exp()).sum::<f64>() - 1.0).abs() < 1e-12);
    for t in [7, 8, 9] {
        s.push(t, None).unwrap();
    }
    let at_max = s.next_log_probs(None).unwrap();
    assert_eq!(at_max[6], 0.0, "only EOW at max_len");
    assert_eq!(
        s.push(6, None).unwrap(),
        Some(1),
        "the base sees the unknown token"
    );
    assert_eq!(s.remembered(), vec![("abc".to_string(), 1)]);
    // the remembered word is copied: after SPELL, 'a' is likelier than under the n-gram alone
    s.next_log_probs(Some(&lp)).unwrap();
    s.push(5, None).unwrap();
    let again = s.next_log_probs(None).unwrap();
    assert!(again[7] > sp[7]);
}

// ---- errors and limits ----

#[test]
fn errors_and_limits() {
    assert!(SpellVocab::new(5, 5, vec!['a'], 0).is_err());
    assert!(SpellVocab::new(5, 1, vec!['a', 'a'], 0).is_err());
    assert!(SpellVocab::new(5, 1, vec!['a'], 1).is_err());
    let v = small();
    assert!(
        CharNgram::count(&[(vec![4], 1.0)], 2, v.n_sym()).is_err(),
        "EOW in a word"
    );
    assert!(CharNgram::count(&[], 0, v.n_sym()).is_err());
    assert!(CharNgram::from_tables(2, 5, vec![(vec![], vec![0.0; 5])]).is_err());
    assert!(CharNgram::from_tables(2, 5, vec![(vec![0, 1], vec![1.0; 5])]).is_err());
    let ng = CharNgram::count(&[(vec![0], 1.0)], 2, v.n_sym()).unwrap();
    let p = SpellParams {
        lam: 1.5,
        half: 1.0,
        beta: 0.0,
        max_len: 3,
    };
    assert!(SpellSession::new(v.clone(), ng.clone(), p, 16).is_err());
    let wrong = CharNgram::count(&[], 2, 3).unwrap();
    let ok = SpellParams { lam: 0.5, ..p };
    assert!(
        SpellSession::new(v.clone(), wrong, ok, 16).is_err(),
        "alphabet mismatch"
    );
    let mut s = SpellSession::new(v, ng, ok, 16).unwrap();
    assert!(s.next_log_probs(None).is_err(), "word mode needs the base");
    assert!(
        s.push(8, None).is_err(),
        "a character outside a spelled word"
    );
    let lp = vec![(0.2f64).ln(); 5];
    s.push(5, Some(&lp)).unwrap();
    assert!(s.push(6, None).is_err(), "an empty word");
    assert!(
        s.push(0, None).is_err(),
        "a base token inside a spelled word"
    );
}

#[test]
fn spelling_copy_uses_directed_occurrence_order_for_groups_and_age() {
    use qlm_block::compose::{spell_word, SpellStep, SPELL_LENGTH};
    use qlm_block::cycle::Operator;
    use qlm_wgraph::{sequence, Graph, Predict, StateBudgets};
    let vocab = small();
    let ng = CharNgram::count(&[(vec![0], 1.), (vec![1], 1.)], 2, vocab.n_sym()).unwrap();
    let a = vocab.first_char_id() as usize;
    let step = SpellStep::new(
        vocab,
        ng.into(),
        SpellParams {
            lam: 0.9,
            half: 1.,
            beta: 0.,
            max_len: 3,
        },
        None,
    )
    .unwrap();
    let lp = vec![0.2f64.ln(); 5];
    let run = |symbols: [f64; 3], order: &[usize]| {
        let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
        g.set_state_budgets(StateBudgets {
            max_nodes: 16,
            max_edges: 16,
            max_dense_values: 64,
        });
        let length = g.declare_dense(SPELL_LENGTH, 1).unwrap();
        let word = g.declare_dense(&spell_word(1), 1).unwrap();
        let precedes = g.types.id(sequence::PRECEDES);
        for (n, sym) in symbols.into_iter().enumerate() {
            g.add(1);
            g.set_dense(n, length, &[1.]).unwrap();
            g.set_dense(n, word, &[sym]).unwrap();
        }
        for pair in order.windows(2) {
            g.add_edge(pair[0], precedes, pair[1], 1.).unwrap();
        }
        let (_, goal, _) = step.begin(&mut g, &lp, None, 3)?;
        let row = step.apply(&g, goal, goal, &lp)?.row;
        Ok::<_, String>((step.remembered(&g)?, row))
    };
    let original = run([0., 1., 0.], &[0, 1, 2]).unwrap();
    assert_eq!(original.0, [("a".into(), 2), ("b".into(), 1)]);
    let permuted = run([1., 0., 0.], &[2, 0, 1]).unwrap();
    assert_eq!(original.0, permuted.0);
    assert_eq!(
        original.1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        permuted.1.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    let edited = run([0., 1., 0.], &[0, 2, 1]).unwrap();
    assert!(original.1[a] > original.1[a + 1]);
    assert!(edited.1[a] < edited.1[a + 1]);
    assert!(run([0., 1., 0.], &[0, 1])
        .unwrap_err()
        .contains("linear Token sequence"));
}

#[test]
fn last_successful_query_wins_and_limits_refuse_before_advancing() {
    let v = small();
    let ng = CharNgram::count(&[], 1, v.n_sym()).unwrap();
    let p = SpellParams {
        lam: 0.9,
        half: 5.,
        beta: 4.,
        max_len: 2,
    };
    let make = |ids, words| {
        SpellSession::shared(v.clone(), std::sync::Arc::new(ng.clone()), p, ids, words).unwrap()
    };
    let (a, b) = (
        [0., -3., -5., -9., f64::NEG_INFINITY],
        [-5., -3., 0., -9., f64::NEG_INFINITY],
    );
    let mut stored = make(9, Some(3));
    let mut direct = make(9, None);
    for (id, lp) in [(7, &a), (8, &b), (7, &a)] {
        stored.next_log_probs(Some(&b)).unwrap();
        stored.next_log_probs(Some(lp)).unwrap();
        assert!(stored.next_log_probs(Some(&lp[1..])).is_err());
        assert!(stored.next_log_probs(Some(&[f64::NAN; 5])).is_err());
        stored.push(5, Some(&b)).unwrap();
        direct.push(5, Some(lp)).unwrap();
        for s in [&mut stored, &mut direct] {
            assert!(s.push(6, None).is_err());
        }
        for t in [id, 6] {
            let row = direct.next_log_probs(None).unwrap();
            assert_eq!(stored.next_log_probs(None).unwrap(), row);
            assert_eq!(stored.next_log_probs(Some(&[])).unwrap(), row);
            assert_eq!(stored.push(t, None).unwrap(), direct.push(t, None).unwrap());
        }
    }
    assert_eq!(stored.remembered(), [("a".into(), 2), ("b".into(), 1)]);
    assert!(stored.push(0, None).unwrap_err().contains("id limit"));
    assert_eq!(stored.remembered(), direct.remembered());
    assert!(make(0, None).push(1, None).is_err());
    let mut capped = make(7, Some(2));
    for _ in 0..2 {
        for t in [5, 7, 6] {
            capped.push(t, Some(&a)).unwrap();
        }
    }
    assert!(capped
        .push(5, Some(&a))
        .unwrap_err()
        .contains("2 spelled words"));
    assert_eq!(capped.remembered(), [("a".into(), 2)]);
    assert_eq!(capped.push(0, None), Ok(Some(0)));
    let mut zero = make(1, Some(0));
    assert!(zero
        .push(5, Some(&a))
        .unwrap_err()
        .contains("0 spelled words"));
    assert_eq!(zero.push(2, None), Ok(Some(2)));
    let mut short = make(2, None);
    short.next_log_probs(Some(&b)).unwrap();
    short.push(5, None).unwrap();
    short.push(7, None).unwrap();
    let row = short.next_log_probs(None).unwrap();
    assert!(short.push(6, None).is_err());
    assert!(short.spelling());
    assert!(short.remembered().is_empty());
    assert_eq!(short.next_log_probs(None).unwrap(), row);
}
