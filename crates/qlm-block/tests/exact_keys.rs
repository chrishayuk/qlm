//! Class keys of the exact-context memory (qlm_block::KeyClasses) and the linear exact mix as a composed stage:
//! - an identity class map is the lexical memory (equal tables and distributions); no class at any offset is no
//!   class keys;
//! - with classes at some offsets, the distribution equals an independent brute-force reference: raw counts at the
//!   top order and continuation counts below it, over the mixed (class, word) contexts, read with the same
//!   absolute-discount interpolation;
//! - malformed class keys are refused;
//! - the linear stage: its output is mix::linear with λ from the gate over the memory's evidence, applied by hand;
//!   its content id differs from the log-linear one; class keys enter the content id only when present.

use qlm_block::cycle::Operator;
use qlm_block::exact::{ExactConfig, ExactMemory, ExactMixConfig, ExactMixStep};
use qlm_block::mix::{self, ExactMix, Gate, GateFeature};
use qlm_block::KeyClasses;
use qlm_wgraph::{Graph, Predict, StateBudgets};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

const V: usize = 9;

fn stream() -> Vec<u32> {
    (0..600u32)
        .map(|i| (i * i + 3 * i + i / 5) % V as u32)
        .collect()
}

fn config(order: usize) -> ExactConfig {
    ExactConfig {
        order,
        discount: 0.7,
        floor: 0.3,
    }
}

/// Classes at offsets 2.. (the word at offset 1): three classes, by id modulo 3.
fn mod3(order: usize) -> KeyClasses {
    let mut offsets = vec![Some(0); order - 1];
    offsets[0] = None;
    KeyClasses {
        offsets,
        tables: vec![(0..V as u32).map(|t| t % 3).collect()],
    }
}

/// The reference: the context of length l before position i, each token read through the class keys.
fn ctx(s: &[u32], i: usize, l: usize, k: &KeyClasses) -> Vec<u32> {
    (0..l)
        .map(|j| {
            let offset = l - j;
            let t = s[i - offset];
            match k.offsets[offset - 1] {
                Some(c) => k.tables[c][t as usize],
                None => t,
            }
        })
        .collect()
}

/// The brute-force reference distribution after `h`.
fn reference(s: &[u32], order: usize, k: &KeyClasses, h: &[u32]) -> Vec<f64> {
    let c = config(order);
    // counts per order: order n (contexts of n - 1): raw at the top, continuation (distinct left extensions) below
    let mut counts: Vec<BTreeMap<(Vec<u32>, u32), u64>> = vec![BTreeMap::new(); order];
    let mut ext: Vec<BTreeMap<(Vec<u32>, u32), BTreeSet<u32>>> = vec![BTreeMap::new(); order];
    for i in 0..s.len() {
        for n in 1..=order {
            if i + 1 < n {
                continue;
            }
            let key = (ctx(s, i, n - 1, k), s[i]);
            if n == order {
                *counts[n - 1].entry(key).or_default() += 1;
            } else {
                let e = ext[n - 1].entry(key).or_default();
                if i >= n {
                    // the left extension: the next context offset, read as the longer context reads it
                    e.insert(ctx(s, i, n, k)[0]);
                }
            }
        }
    }
    for n in 1..order {
        for (key, e) in &ext[n - 1] {
            counts[n - 1].insert(key.clone(), e.len() as u64);
        }
    }
    let mut p = vec![c.floor; V];
    for ((_, w), n) in &counts[0] {
        p[*w as usize] += *n as f64;
    }
    let z: f64 = p.iter().sum();
    p.iter_mut().for_each(|x| *x /= z);
    for l in 1..order {
        if h.len() < l {
            break;
        }
        let hc = ctx(&[h, &[0]].concat(), h.len(), l, k);
        let rows: Vec<(u32, u64)> = (counts[l].iter())
            .filter(|((cx, _), _)| *cx == hc)
            .map(|((_, w), n)| (*w, *n))
            .collect();
        let tot: f64 = rows.iter().map(|r| r.1 as f64).sum();
        if rows.is_empty() || tot <= 0.0 {
            continue;
        }
        let back = c.discount * rows.len() as f64 / tot;
        p.iter_mut().for_each(|x| *x *= back);
        for (w, n) in rows {
            p[w as usize] += (n as f64 - c.discount).max(0.0) / tot;
        }
    }
    p
}

#[test]
fn an_identity_class_map_is_the_lexical_memory() {
    let s = stream();
    let plain = ExactMemory::build(&s, V, config(4)).unwrap();
    let id = KeyClasses {
        offsets: vec![Some(0); 3],
        tables: vec![(0..V as u32).collect()],
    };
    let keyed = ExactMemory::build_keyed(&s, V, config(4), Some(id)).unwrap();
    assert_eq!(plain.tables(), keyed.tables());
    for h in [vec![], vec![1], vec![2, 5], vec![4, 0, 7], vec![3, 3, 8, 1]] {
        assert_eq!(plain.dist(&h).unwrap(), keyed.dist(&h).unwrap());
    }
    // no class at any offset: no class keys
    let none = KeyClasses {
        offsets: vec![None; 3],
        tables: vec![],
    };
    let m = ExactMemory::build_keyed(&s, V, config(4), Some(none)).unwrap();
    assert!(m.classes().is_none());
    assert_eq!(m, plain);
}

#[test]
fn mixed_keys_equal_the_brute_force_reference() {
    let s = stream();
    for order in [2, 3, 4] {
        let k = mod3(order);
        let m = ExactMemory::build_keyed(&s, V, config(order), Some(k.clone())).unwrap();
        // the tables read back
        let again =
            ExactMemory::from_tables_keyed(V, config(order), m.tables().to_vec(), Some(k.clone()))
                .unwrap();
        assert_eq!(again, m);
        for h in [
            vec![],
            vec![2],
            vec![1, 4],
            vec![7, 2, 2],
            vec![8, 6, 0, 5],
            vec![0, 0, 0, 0],
        ] {
            let (got, want) = (m.dist(&h).unwrap(), reference(&s, order, &k, &h));
            assert!((got.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            for (a, b) in got.iter().zip(&want) {
                assert!((a - b).abs() < 1e-12, "order {order} h {h:?}: {a} vs {b}");
            }
        }
        if order > 2 {
            // classes at offset 2: two histories that differ only there in the same class read alike
            assert_eq!(m.dist(&[1, 4]).unwrap(), m.dist(&[7, 4]).unwrap());
            assert_ne!(m.dist(&[1, 4]).unwrap(), m.dist(&[2, 4]).unwrap());
        }
    }
}

#[test]
fn malformed_class_keys_are_refused() {
    let s = stream();
    let bad = |k: KeyClasses| ExactMemory::build_keyed(&s, V, config(3), Some(k)).unwrap_err();
    let t = || (0..V as u32).map(|t| t % 3).collect::<Vec<_>>();
    assert!(bad(KeyClasses {
        offsets: vec![None, Some(0), Some(0)],
        tables: vec![t()]
    })
    .contains("offsets"));
    assert!(bad(KeyClasses {
        offsets: vec![None, Some(1)],
        tables: vec![t()]
    })
    .contains("table 1"));
    assert!(bad(KeyClasses {
        offsets: vec![None, Some(0)],
        tables: vec![t(), t()]
    })
    .contains("tables"));
    assert!(bad(KeyClasses {
        offsets: vec![None, Some(0)],
        tables: vec![vec![0; V - 1]]
    })
    .contains("entries"));
    assert!(bad(KeyClasses {
        offsets: vec![None, Some(0)],
        tables: vec![vec![1 << 4; V]]
    })
    .contains("bits"));
}

fn graph(words: &[u32]) -> Graph {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 64,
        max_edges: 0,
        max_dense_values: 0,
    });
    words.iter().for_each(|&w| {
        g.add(w as i64);
    });
    g
}

fn row() -> Vec<f64> {
    let p: Vec<f64> = (0..V)
        .map(|i| (i as f64 + 1.0) * (i as f64 + 3.0))
        .collect();
    let z: f64 = p.iter().sum();
    p.iter().map(|x| (x / z).ln()).collect()
}

fn linear() -> ExactMix {
    ExactMix::Linear {
        floor: 1e-30,
        gate: Gate {
            bias: -0.4,
            coef: vec![0.3, -0.2],
        },
        features: vec![GateFeature::LogTotal(2), GateFeature::LogTypes(1)],
    }
}

#[test]
fn the_linear_stage_is_the_gated_linear_mixture() {
    let s = stream();
    let mem = Arc::new(ExactMemory::build_keyed(&s, V, config(3), Some(mod3(3))).unwrap());
    let op = ExactMixStep::new(
        mem.clone(),
        ExactMixConfig {
            mix: linear(),
            prefix: vec![8],
        },
    )
    .unwrap();
    assert_eq!(op.params().kind(), "exact_linear");
    let doc = [3u32, 1, 4, 1, 5];
    for n in 0..=doc.len() {
        let g = graph(&doc[..n]);
        let h = op.context(&g).unwrap();
        let ev = mem.evidence(&h);
        let x = [
            GateFeature::LogTotal(2).value(&ev),
            GateFeature::LogTypes(1).value(&ev),
        ];
        let lam = 1.0 / (1.0 + (-(-0.4 + 0.3 * x[0] - 0.2 * x[1])).exp());
        let by_hand = mix::linear(&row(), &mem.dist(&h).unwrap(), lam, 1e-30).unwrap();
        assert_eq!(op.apply(&g, 0, 0, &row()).unwrap().row, by_hand, "n {n}");
    }
}

#[test]
fn content_ids_cover_the_mix_kind_and_the_class_keys() {
    let s = stream();
    let plain = Arc::new(ExactMemory::build(&s, V, config(3)).unwrap());
    let keyed = Arc::new(ExactMemory::build_keyed(&s, V, config(3), Some(mod3(3))).unwrap());
    let ll = ExactMixConfig::log_linear(0.7, 0.3, 1e-30, vec![8]);
    let lin = ExactMixConfig {
        mix: linear(),
        prefix: vec![8],
    };
    let id = |m: &Arc<ExactMemory>, p: &ExactMixConfig| {
        ExactMixStep::new(m.clone(), p.clone()).unwrap().content()
    };
    let ids = [
        id(&plain, &ll),
        id(&plain, &lin),
        id(&keyed, &ll),
        id(&keyed, &lin),
    ];
    for i in 0..4 {
        for j in 0..i {
            assert_ne!(ids[i], ids[j], "{i} {j}");
        }
    }
    // a memory built with an all-lexical class map is the plain memory, with the plain memory's id
    let none = KeyClasses {
        offsets: vec![None; 2],
        tables: vec![],
    };
    let same = Arc::new(ExactMemory::build_keyed(&s, V, config(3), Some(none)).unwrap());
    assert_eq!(id(&same, &ll), ids[0]);
}
