//! The open vocabulary (qlm_block::spell):
//! - parity with the numpy reference (fixtures/spell.json, q-lm-arch v6/openvocab.py run
//!   unchanged on synthetic data): the character n-gram counted from the same words equals the
//!   reference's tables; every output distribution over the extended vocabulary to 1e-5 (f32
//!   keys, β up to 40) in three configurations (the ov-engine read; recency with max_len 4 and
//!   order 3; λ 0.97 with order 1);
//! - contracts: token extension, spelling and its inverse, Witten-Bell, word mode, the copy
//!   memory, the base pushes;
//! - errors and limits.

use qlm_block::{
    compose::SpellStep,
    cycle::{apply_writes, GraphWrite, Operator, Place},
    CharNgram, SpellParams, SpellVocab,
};
use qlm_wgraph::{sequence, Graph, Predict, StateBudgets};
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
            // The historical fixture supplies synthetic rows. Feed them
            // directly to the operator on a single test graph.
            let step = SpellStep::new(v.clone(), ng.clone().into(), params, None).unwrap();
            let n = doc.as_array().unwrap().len();
            let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
            g.set_state_budgets(StateBudgets {
                max_nodes: n,
                max_edges: 1,
                max_dense_values: step.document_room(n),
            });
            let precedes = g.types.id(sequence::PRECEDES);
            let mut region = None;
            let mut base_pos = 0;
            for (t, want) in doc.as_array().unwrap().iter().zip(run.as_array().unwrap()) {
                let lp = base_lp(base_pos, v.base);
                let out = step.apply(&g, 0, 0, &lp).unwrap().row;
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
                let id = t.as_u64().unwrap() as u32;
                if id == v.spell_id() {
                    region = Some(step.begin(&mut g, &lp, None, n).unwrap().0);
                } else if v.char_symbol(id).is_some() {
                    let goal = step.open(&g).unwrap();
                    step.push_symbol(&mut g, goal, id, None).unwrap();
                } else {
                    let word = if id == v.eow_id() { v.unk } else { id };
                    let settlement = step.settle(&g, 0, word).unwrap();
                    if let Some(r) = region.take() {
                        g.discard_region(&r).unwrap();
                    }
                    let last = g.current();
                    g.add(word.into());
                    let node = g.current().unwrap();
                    if let Some(last) = last {
                        g.add_edge(last, precedes, node, 1.).unwrap();
                    }
                    if let Some(rows) = settlement {
                        let writes: Vec<_> = rows
                            .rows
                            .into_iter()
                            .map(|(name, values)| GraphWrite::Row {
                                at: Place::Token,
                                name,
                                values,
                            })
                            .collect();
                        apply_writes(&mut g, Some(node), &writes).unwrap();
                    }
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
    assert!(SpellStep::new(v.clone(), ng.clone().into(), p, None).is_err());
    let wrong = CharNgram::count(&[], 2, 3).unwrap();
    let ok = SpellParams { lam: 0.5, ..p };
    assert!(
        SpellStep::new(v.clone(), wrong.into(), ok, None).is_err(),
        "alphabet mismatch"
    );
    let step = SpellStep::new(v, ng.into(), ok, None).unwrap();
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    assert!(step.begin(&mut g, &[], None, 4).is_err());
    assert!(step.begin(&mut g, &[f64::NAN; 5], None, 4).is_err());
    assert_eq!(g.open_regions(), 0);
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
        let connect = |g: &mut Graph, path: &[usize]| {
            for &src in order {
                g.remove_edges(src, precedes).unwrap();
            }
            for pair in path.windows(2) {
                g.add_edge(pair[0], precedes, pair[1], 1.).unwrap();
            }
        };
        let read = |g: &mut Graph| {
            let (region, goal, _) = step.begin(g, &lp, None, 3)?;
            let row = step.apply(g, goal, goal, &lp)?.row;
            g.discard_region(&region).unwrap();
            Ok::<_, String>((step.remembered(g)?, row))
        };
        connect(&mut g, order);
        let before = read(&mut g)?;
        let unrelated = g.types.id("unrelated");
        g.add_edge(0, unrelated, 2, 1.).unwrap();
        assert_eq!(read(&mut g)?, before);
        connect(&mut g, &[order[0], order[2], order[1]]);
        assert_ne!(read(&mut g)?.1, before.1);
        connect(&mut g, order);
        assert_eq!(read(&mut g)?, before);
        Ok::<_, String>(before)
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
