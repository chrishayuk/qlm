//! The exact-context memory (qlm_block::exact) and the distribution mixtures (qlm_block::mix):
//! - parity with the numpy reference (fixtures/exact_memory.json, from q-lm-arch v6/ngram5.py
//!   and v6/ngram.py): equal supported rows from the same token stream, distributions and mixtures to
//!   1e-12;
//! - contracts: normalisation, backoff to the unigram, the role of each order, evidence;
//! - errors and limits: configuration, tokens outside the vocabulary, malformed tables.

use qlm_block::exact::{count_rows, key_bits};
use qlm_block::mix::{linear, log_add_exp, log_linear};
use qlm_block::{ExactConfig, ExactMemory, Gate, OrderRows};
use serde_json::Value;

fn fixture() -> Value {
    let s = include_str!("fixtures/exact_memory.json");
    serde_json::from_str(s).expect("fixture json")
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn reference_config(f: &Value) -> ExactConfig {
    ExactConfig {
        order: f["order"].as_u64().unwrap() as usize,
        discount: f["discount"].as_f64().unwrap(),
        floor: f["floor"].as_f64().unwrap(),
    }
}

fn reference_memory() -> (Value, ExactMemory) {
    let f = fixture();
    let m = ExactMemory::build(
        &ids(&f["stream"]),
        f["vocab"].as_u64().unwrap() as usize,
        reference_config(&f),
    )
    .unwrap();
    (f, m)
}

#[test]
fn tables_equal_the_reference_build() {
    let (f, m) = reference_memory();
    assert_eq!(
        m.bits(),
        14,
        "a 10000-id vocabulary packs at the reference's 14 bits"
    );
    for (k, (t, o)) in f["tables"]
        .as_array()
        .unwrap()
        .iter()
        .zip(m.tables())
        .enumerate()
    {
        let ctx: Vec<u64> = t["ctx"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap())
            .collect();
        let next = ids(&t["next"]);
        let count = ids(&t["count"]);
        let mut supported = OrderRows::default();
        for (i, &c) in count.iter().enumerate() {
            if k == 0 || c > 0 {
                supported.ctx.push(ctx[i]);
                supported.next.push(next[i]);
                supported.count.push(c);
            }
        }
        assert_eq!(o, &supported, "order {}", k + 1);
    }
}

#[test]
fn dist_matches_the_reference() {
    let (f, m) = reference_memory();
    let probe: Vec<usize> = ids(&f["probe"]).into_iter().map(|x| x as usize).collect();
    for d in f["dists"].as_array().unwrap() {
        let h = ids(&d["history"]);
        let p = m.dist(&h).unwrap();
        let want = floats(&d["p"]);
        for (&j, &w) in probe.iter().zip(&want) {
            assert!(
                (p[j] - w).abs() < 1e-12,
                "history {h:?} id {j}: {} vs {w}",
                p[j]
            );
        }
        let s: f64 = p.iter().sum();
        assert!((s - d["sum"].as_f64().unwrap()).abs() < 1e-12);
        assert!((s - 1.0).abs() < 1e-9, "sums to 1: {s}");
    }
}

#[test]
fn tables_round_trip_through_from_tables() {
    let (f, m) = reference_memory();
    let again =
        ExactMemory::from_tables(m.vocab(), reference_config(&f), m.tables().to_vec()).unwrap();
    assert_eq!(again, m);
}

fn base(phase: f64, n: usize) -> Vec<f64> {
    let raw: Vec<f64> = (0..n)
        .map(|j| 3.0 * (0.37 * j as f64 + phase).sin())
        .collect();
    let lz = qlm_wgraph::linalg::logsumexp(&raw);
    raw.iter().map(|x| x - lz).collect()
}

#[test]
fn mixtures_match_the_reference() {
    let (f, m) = reference_memory();
    let probe: Vec<usize> = ids(&f["probe"]).into_iter().map(|x| x as usize).collect();
    for x in f["mixes"].as_array().unwrap() {
        let lq = base(x["phase"].as_f64().unwrap(), m.vocab());
        let pn = m.dist(&ids(&x["history"])).unwrap();
        let w = x["w"].as_f64().unwrap();
        let lam = x["lam"].as_f64().unwrap();
        let ll = log_linear(&lq, &pn, 1.0 - w, w, 1e-30).unwrap();
        let li = linear(&lq, &pn, lam, 1e-30).unwrap();
        for (i, &j) in probe.iter().enumerate() {
            let a = floats(&x["loglin"])[i];
            let b = floats(&x["linear"])[i];
            assert!(
                (ll[j] - a).abs() < 1e-12,
                "log-linear id {j}: {} vs {a}",
                ll[j]
            );
            assert!((li[j] - b).abs() < 1e-12, "linear id {j}: {} vs {b}", li[j]);
        }
    }
}

// ---- contracts ----

fn cfg(order: usize) -> ExactConfig {
    ExactConfig {
        order,
        discount: 0.75,
        floor: 0.01,
    }
}

#[test]
fn unseen_context_backs_off_to_the_unigram() {
    let m = ExactMemory::build(&[0, 1, 2, 0, 1, 3], 6, cfg(3)).unwrap();
    // token 5 never occurs: no context ending in it has rows
    assert_eq!(m.dist(&[5]).unwrap(), m.unigram().to_vec());
    assert_eq!(m.dist(&[]).unwrap(), m.unigram().to_vec());
    // the unseen token keeps the floor's mass
    assert!(m.unigram()[5] > 0.0);
}

#[test]
fn order_one_is_the_smoothed_raw_unigram() {
    let m = ExactMemory::build(&[0, 0, 1], 3, cfg(1)).unwrap();
    let z = 3.0 + 3.0 * 0.01;
    let want = [2.01 / z, 1.01 / z, 0.01 / z];
    for (a, b) in m.dist(&[0, 1]).unwrap().iter().zip(want) {
        assert!((a - b).abs() < 1e-15);
    }
}

#[test]
fn seen_context_follows_its_counts() {
    // after 0, the stream always continues with 1: the bigram dominates
    let toks = [0, 1, 2, 0, 1, 3, 0, 1, 2];
    let m = ExactMemory::build(&toks, 4, cfg(2)).unwrap();
    let p = m.dist(&[0]).unwrap();
    let best = (0..4).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap();
    assert_eq!(best, 1);
    // one type, three counts: p(1|0) = (3 - D)/3 + (D·1/3)·p1(1)
    let want = (3.0 - 0.75) / 3.0 + 0.75 / 3.0 * m.unigram()[1];
    assert!((p[1] - want).abs() < 1e-15);
}

#[test]
fn continuation_counts_and_raw_counts() {
    let toks = [0, 1, 0, 1, 2, 1];
    let rows = count_rows(&toks, 2, key_bits(3));
    // order 2 (raw): (0,1) x2, (1,0) x1, (1,2) x1, (2,1) x1
    assert_eq!(rows[1].ctx, vec![0, 1, 1, 2]);
    assert_eq!(rows[1].next, vec![1, 0, 2, 1]);
    assert_eq!(rows[1].count, vec![2, 1, 1, 1]);
    // order 1 (continuation): 0 follows {1}; 1 follows {0, 2}; 2 follows {1}
    assert_eq!(rows[0].next, vec![0, 1, 2]);
    assert_eq!(rows[0].count, vec![1, 2, 1]);
}

#[test]
fn a_gram_only_at_the_start_keeps_a_zero_row() {
    let rows = count_rows(&[3, 0, 1], 2, key_bits(4));
    // token 3 is never preceded by anything: its unigram row has continuation count 0
    let i = rows[0].next.iter().position(|&w| w == 3).unwrap();
    assert_eq!(rows[0].count[i], 0);
}

#[test]
fn evidence_reports_types_and_totals() {
    let toks = [0, 1, 2, 0, 1, 3, 0, 1, 2];
    let m = ExactMemory::build(&toks, 4, cfg(3)).unwrap();
    let e = m.evidence(&[0, 1]);
    assert_eq!(e.len(), 2);
    // context [1] (order 2, continuation counts): 1 -> {2, 3}, each with one left extension (0)
    assert_eq!(e[0].length, 1);
    assert_eq!((e[0].types, e[0].total), (2, 2));
    // context [0, 1] (order 3, raw): 0 1 -> 2 (x2), 3 (x1)
    assert_eq!((e[1].length, e[1].types, e[1].total), (2, 2, 3));
    assert_eq!(m.evidence(&[]).len(), 0);
    assert_eq!(m.evidence(&[3]).first().unwrap().types, 1);
}

#[test]
fn every_distribution_sums_to_one() {
    // [1,2] occurs only at the start while [1,3] has a left extension.
    let ids = [1, 2, 1, 3];
    let mixed = ExactMemory::build(&ids, 4, cfg(3)).unwrap();
    assert_eq!(
        mixed,
        ExactMemory::build_documents(&[&ids], 4, cfg(3)).unwrap()
    );
    assert!((mixed.dist(&[1]).unwrap().iter().sum::<f64>() - 1.).abs() < 1e-12);
    let toks: Vec<u32> = (0..500u32).map(|i| (i * 7 + i / 3) % 11).collect();
    let m = ExactMemory::build(&toks, 12, cfg(4)).unwrap();
    for i in 0..60 {
        let p = m.dist(&toks[i..i + (i % 6)]).unwrap();
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(p.iter().all(|&x| x > 0.0));
    }
}

#[test]
fn nbytes_counts_rows_and_unigram() {
    let m = ExactMemory::build(&[0, 1, 2], 3, cfg(2)).unwrap();
    let rows: usize = m.tables().iter().map(OrderRows::len).sum();
    assert_eq!(m.nbytes(), rows * 16 + 3 * 8);
}

#[test]
fn mixtures_contracts() {
    let lq = base(0.3, 50);
    let p: Vec<f64> = (0..50).map(|j| if j < 5 { 0.2 } else { 0.0 }).collect();
    // w = 0 leaves the base; normalised output
    let same = log_linear(&lq, &p, 1.0, 0.0, 1e-30).unwrap();
    for (a, b) in same.iter().zip(&lq) {
        assert!((a - b).abs() < 1e-12);
    }
    let ll = log_linear(&lq, &p, 0.7, 0.3, 1e-30).unwrap();
    assert!((ll.iter().map(|x| x.exp()).sum::<f64>() - 1.0).abs() < 1e-12);
    // lam 0 and 1 are the endpoints
    let l0 = linear(&lq, &p, 0.0, 1e-30).unwrap();
    for (a, b) in l0.iter().zip(&lq) {
        assert!((a - b).abs() < 1e-12);
    }
    let l1 = linear(&lq, &p, 1.0, 1e-30).unwrap();
    assert!((l1[0] - 0.2f64.ln()).abs() < 1e-12);
    let li = linear(&lq, &p, 0.4, 1e-30).unwrap();
    assert!((li.iter().map(|x| x.exp()).sum::<f64>() - 1.0).abs() < 1e-12);
    assert_eq!(
        log_add_exp(f64::NEG_INFINITY, f64::NEG_INFINITY),
        f64::NEG_INFINITY
    );
    assert!((log_add_exp(0.0, 0.0) - 2f64.ln()).abs() < 1e-15);
}

#[test]
fn gate_is_a_logistic_of_its_features() {
    let g = Gate {
        bias: -1.0,
        coef: vec![0.5, 2.0],
    };
    let x = [2.0, 0.25];
    let want = 1.0 / (1.0 + (-(-1.0 + 1.0 + 0.5f64)).exp());
    assert!((g.weight(&x).unwrap() - want).abs() < 1e-15);
    assert!(g.weight(&[1.0]).is_err());
    assert!(g.weight(&[f64::INFINITY, 0.0]).is_err());
}

// ---- errors and limits ----

#[test]
fn configuration_errors() {
    let bad = |c: ExactConfig, v: usize| ExactMemory::build(&[0, 1], v, c).is_err();
    assert!(bad(cfg(0), 4));
    assert!(bad(
        ExactConfig {
            discount: 1.5,
            ..cfg(2)
        },
        4
    ));
    assert!(bad(
        ExactConfig {
            floor: -1.0,
            ..cfg(2)
        },
        4
    ));
    assert!(bad(cfg(2), 0));
    // 14 bits x 5 tokens = 70 > 64: contexts too wide for one key
    assert!(bad(cfg(6), 10000));
    assert!(ExactMemory::build(&[0, 1], 10000, cfg(5)).is_ok());
    // tokens outside the vocabulary, at build and at read
    assert!(ExactMemory::build(&[0, 9], 4, cfg(2)).is_err());
    let m = ExactMemory::build(&[0, 1], 4, cfg(2)).unwrap();
    assert!(m.dist(&[7]).is_err());
    // empty stream with floor 0: no mass
    assert!(ExactMemory::build(
        &[],
        4,
        ExactConfig {
            floor: 0.0,
            ..cfg(2)
        }
    )
    .is_err());
    // an empty stream with a floor is the uniform distribution
    let u = ExactMemory::build(&[], 4, cfg(3)).unwrap();
    assert!(u
        .dist(&[1, 2])
        .unwrap()
        .iter()
        .all(|&x| (x - 0.25).abs() < 1e-15));
}

#[test]
fn malformed_tables_are_refused() {
    let m = ExactMemory::build(&[0, 1, 2, 0, 1], 4, cfg(2)).unwrap();
    let t = m.tables().to_vec();
    let mut unsorted = t.clone();
    unsorted[1].ctx.swap(0, 1);
    unsorted[1].next.swap(0, 1);
    assert!(ExactMemory::from_tables(4, cfg(2), unsorted).is_err());
    let mut short = t.clone();
    short[1].count.pop();
    assert!(ExactMemory::from_tables(4, cfg(2), short).is_err());
    assert!(ExactMemory::from_tables(4, cfg(3), t.clone()).is_err());
    let mut wide = t.clone();
    wide[0].ctx[0] = 1; // order 1 has empty contexts
    assert!(ExactMemory::from_tables(4, cfg(2), wide).is_err());
    let mut outside = t;
    outside[1].next[0] = 9;
    assert!(ExactMemory::from_tables(4, cfg(2), outside).is_err());
}

#[test]
fn mixture_errors() {
    let a = vec![-1.0; 3];
    assert!(log_linear(&a, &[0.5; 2], 0.5, 0.5, 1e-30).is_err());
    assert!(log_linear(&a, &[0.5; 3], 0.5, 0.5, 0.0).is_err());
    assert!(log_linear(&a, &[0.5; 3], f64::NAN, 0.5, 1e-30).is_err());
    assert!(linear(&a, &[0.5; 3], 1.5, 1e-30).is_err());
    assert!(linear(&[], &[], 0.5, 1e-30).is_err());
}

#[test]
fn windows_reset_at_documents_but_keep_sentence_transitions() {
    let a = [0, 1, 4, 2, 4];
    let b = [3, 1, 4, 0, 4];
    let docs = ExactMemory::build_documents(&[&a, &b], 5, cfg(5)).unwrap();
    let flat = ExactMemory::build(&[a, b].concat(), 5, cfg(5)).unwrap();
    let count = |m: &ExactMemory| m.tables()[4].count.iter().sum::<u32>();
    assert_eq!((count(&flat), count(&docs)), (6, 2));
    assert_eq!(docs.evidence(&a[..4])[3].total, 1);
    assert_eq!(flat.evidence(&a[1..])[3].total, 1);
    assert_eq!(docs.evidence(&a[1..])[3].total, 0);
    let swapped = ExactMemory::build_documents(&[&b, &[], &a], 5, cfg(5)).unwrap();
    assert_eq!(docs.tables(), swapped.tables());
}

#[test]
fn document_continuations_are_distinct_and_only_positive_counts_are_discounted() {
    // 1 -> 2 occurs only at a start. 1 -> 3 has one distinct predecessor,
    // even though the same trigram occurs in two documents.
    let docs: &[&[u32]] = &[&[1, 2], &[0, 1, 3], &[0, 1, 3]];
    let m = ExactMemory::build_documents(docs, 4, cfg(3)).unwrap();
    let e = m.evidence(&[0, 1]);
    assert_eq!((e[0].types, e[0].total, e[1].total), (1, 1, 2));
    assert_eq!(m.unigram()[2], m.unigram()[3]);
    let roundtrip = ExactMemory::from_tables(4, cfg(3), m.tables().to_vec()).unwrap();
    for a in 0..4 {
        for b in 0..4 {
            let p = m.dist(&[a, b]).unwrap();
            assert!((p.iter().sum::<f64>() - 1.).abs() < 1e-12);
            assert_eq!(roundtrip.dist(&[a, b]).unwrap(), p);
        }
    }
}

#[test]
fn document_errors_identify_the_input_and_order_one_counts_occurrences() {
    use qlm_block::exact::DocumentError;
    assert_eq!(
        ExactMemory::build_documents(&[&[0, 1], &[1, 4]], 4, cfg(2)).unwrap_err(),
        DocumentError::Token {
            document: 1,
            offset: 1,
            id: 4,
            vocab: 4
        }
    );
    assert!(matches!(
        ExactMemory::build_documents(&[], 4, cfg(0)),
        Err(DocumentError::Config(_))
    ));
    assert_eq!(
        ExactMemory::build_documents(&[&[0, 1], &[1]], 2, cfg(1))
            .unwrap()
            .tables()[0]
            .count,
        [1, 2]
    );
}

#[test]
fn a_single_document_always_uses_the_same_normalized_counter() {
    let ids = [1, 2, 0, 1, 3];
    let m = ExactMemory::build(&ids, 4, cfg(3)).unwrap();
    assert_eq!(m, ExactMemory::build_documents(&[&ids], 4, cfg(3)).unwrap());
    assert_eq!(m.tables(), count_rows(&ids, 3, key_bits(4)));
    assert!((m.dist(&[1]).unwrap().iter().sum::<f64>() - 1.).abs() < 1e-12);
    // Loading a persisted table must not silently rewrite its evidence.
    let mut archived = m.tables().to_vec();
    let row = archived[1].range(1).start;
    archived[1].ctx.insert(row, 1);
    archived[1].next.insert(row, 2);
    archived[1].count.insert(row, 0);
    let loaded = ExactMemory::from_tables(4, cfg(3), archived.clone()).unwrap();
    assert_eq!(loaded.tables(), archived);
    assert_eq!(loaded.dist(&[1]), m.dist(&[1]));
    assert_eq!(loaded.evidence(&[1]), m.evidence(&[1]));
}

#[test]
fn count_overflow_is_refused_before_reading_the_corpus() {
    let chunk = vec![0; 65536];
    let docs = vec![chunk.as_slice(); 65536];
    assert_eq!(
        ExactMemory::build_documents(&docs, 2, cfg(1)).unwrap_err(),
        qlm_block::exact::DocumentError::Capacity
    );
}

#[test]
fn the_two_counted_rows_keep_their_own_exact_reduction_order() {
    use qlm_block::{AnswerTable, QuestionStatus::*};
    let n = 17;
    let raw: Vec<u32> = (0..n).map(|i| if i == 0 { u32::MAX } else { 0 }).collect();
    let counts = raw
        .iter()
        .enumerate()
        .map(|(i, &x)| (format!("w{i:02}"), f64::from(x)))
        .rev()
        .collect();
    let mut config = cfg(1);
    config.floor = 1e-7;
    let table = AnswerTable::new(
        [(Match, counts), (Mismatch, Default::default())].into(),
        config.floor,
    )
    .unwrap();
    let terms: Vec<_> = raw.iter().map(|&x| f64::from(x) + config.floor).collect();
    let seq: f64 = terms.iter().sum();
    let pair = qlm_wgraph::linalg::pairwise_sum(&terms);
    assert_ne!(seq.to_bits(), pair.to_bits());
    let exact = ExactMemory::from_tables(
        n,
        config,
        vec![OrderRows {
            ctx: vec![0],
            next: vec![0],
            count: vec![raw[0]],
        }],
    )
    .unwrap();
    for status in [Mismatch, Unknown] {
        assert!(table.counts(status).is_none());
        assert!(table.distribution(status).is_none());
    }
    for _ in 0..2 {
        let row = table.distribution(Match).unwrap();
        assert_eq!(row.len(), n);
        for (i, (label, p)) in row.iter().enumerate() {
            assert_eq!(*label, format!("w{i:02}"));
            assert_eq!(table.counts(Match).unwrap()[i], f64::from(raw[i]));
            assert_eq!(p.to_bits(), (terms[i] / pair).to_bits());
            assert_eq!(exact.unigram()[i].to_bits(), (terms[i] / seq).to_bits());
        }
    }
    let t = AnswerTable::new([(Match, [("w".into(), 0.)].into())].into(), 0.).unwrap();
    assert_eq!(t.counts(Match), Some([0.].as_slice()));
    assert_eq!(t.distribution(Match), None);
}

#[test]
fn a_nonfinite_outcome_cannot_become_a_distribution() {
    use qlm_block::{AnswerTable, QuestionStatus::Match};
    for (x, y, prior) in [
        (f64::MAX, f64::MAX, 0.),
        (f64::INFINITY, 1., 0.),
        (1., 1., f64::INFINITY),
        (f64::NAN, 1., 0.),
        (1., -1., 0.),
        (f64::MAX, 0., f64::MAX),
    ] {
        let counts = [("a".into(), x), ("b".into(), y)].into();
        assert!(AnswerTable::new([(Match, counts)].into(), prior).is_err());
    }
}

#[test]
fn exact_gate_and_prediction_consume_the_same_suffixes() {
    use qlm_block::{ExactMix, GateFeature::*};
    let stream = [0, 1, 2, 0, 1, 2, 1, 3, 2, 2, 1, 3, 0, 2, 2, 1, 1, 1];
    let m = ExactMemory::build(
        &stream,
        5,
        ExactConfig {
            order: 4,
            discount: 0.75,
            floor: 0.01,
        },
    )
    .unwrap();
    let base = [0.05f64, 0.35, 0.2, 0.2, 0.2].map(f64::ln);
    let gate = Gate {
        bias: -0.1,
        coef: vec![0.5, -1., 0.8, 0.12],
    };
    let features = vec![LogTypes(1), LogTotal(3), LogTypes(1), LogTotal(2)];
    let policy = ExactMix::Linear {
        gate: gate.clone(),
        features,
        floor: 0.12,
    };
    let fixed = ExactMix::LogLinear {
        k_base: 0.7,
        w: -0.25,
        floor: 1e-8,
    };
    for h in (0..=3).flat_map(|n| {
        (0..5u32.pow(n)).map(move |mut k| {
            (0..n)
                .map(|_| {
                    let t = k % 5;
                    k /= 5;
                    t
                })
                .collect::<Vec<_>>()
        })
    }) {
        // Isolate the pre-consolidation gate using forward key packing and
        // a linear table scan, including missing orders and repeated features.
        let counts = |l: usize, types: bool| {
            if h.len() < l {
                return 0.;
            }
            let key = h[h.len() - l..]
                .iter()
                .fold(0u64, |x, &t| (x << 3) | u64::from(t));
            let rows = &m.tables()[l];
            let n: u64 = rows
                .ctx
                .iter()
                .zip(&rows.count)
                .filter(|(k, _)| **k == key)
                .map(|(_, &c)| {
                    if types {
                        u64::from(c > 0)
                    } else {
                        u64::from(c)
                    }
                })
                .sum();
            (n as f64).ln_1p()
        };
        let x = [
            counts(1, true),
            counts(3, false),
            counts(1, true),
            counts(2, false),
        ];
        let p = m.dist(&h).unwrap();
        let expected = linear(&base, &p, gate.weight(&x).unwrap(), 0.12).unwrap();
        assert_eq!(policy.apply(&base, &m, &h).unwrap(), expected);
        assert_eq!(
            fixed.apply(&base, &m, &h).unwrap(),
            log_linear(&base, &p, 0.7, -0.25, 1e-8).unwrap()
        );
    }
    for mix in [policy, fixed] {
        assert!(mix.apply(&base, &m, &[6, 0, 0, 0]).is_err());
        assert!(mix.apply(&base[..4], &m, &[1, 2]).is_err());
    }
}

#[test]
fn reject_unaddressable_exact_contexts_and_never_truncate_a_key() {
    let cfg = ExactConfig {
        order: 3,
        discount: 0.5,
        floor: 0.01,
    };
    let m = ExactMemory::build(&[0, 1, 2, 0], 3, cfg).unwrap();
    for key in [3, 12, 15] {
        let mut orders = m.tables().to_vec();
        orders[2] = OrderRows {
            ctx: vec![key],
            next: vec![1],
            count: vec![1],
        };
        assert!(ExactMemory::from_tables(3, m.config(), orders).is_err());
    }
    assert_eq!(m.key(&[2; 32], 32), Some(0xaaaa_aaaa_aaaa_aaaa));
    assert_eq!(m.key(&[2; 33], 33), None);
    assert_eq!(m.key(&[3, 1, 2], 2), Some(6));
    assert_eq!(m.key(&[3, 1, 2], 3), None);
    assert_eq!(m.key(&[], 0), Some(0));
    assert!(ExactMemory::from_tables(
        3,
        ExactConfig {
            order: usize::MAX,
            ..m.config()
        },
        vec![]
    )
    .is_err());
}
