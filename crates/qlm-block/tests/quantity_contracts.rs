//! Computation over contextual state (qlm_block::quantity, counted_gate, compare): contracts,
//! errors and limits. Parity with the research code: tests/quantity.rs.

mod common;
#[path = "common/slot_reference.rs"]
mod slot_reference;
use slot_reference::SlotMemory;

use common::quantity::*;
use qlm_alu::{Alu, AluOp, Limits, Value};
use qlm_block::compare::{equal, member, Item};
use qlm_block::quantity::Record;
use qlm_block::{
    derive, AnswerTable, Comparison, CountedGate, Derivation, DerivationPolicy, Expression,
    GateParams, Operand, QuantityLexicon, QuantityState, QuestionStatus, SlotConfig,
};
use std::collections::HashMap;
use std::ops::Range;

/// One Entity per word, created at its first mention: the identity policy these tests declare (C3, S2a).
const IDENTITY: qlm_block::compose::IdentityPolicy = qlm_block::compose::IdentityPolicy {
    lexical: 1.0,
    introduced: 1.0,
    introduced_beside: 0.0,
    max_candidates: 1,
    max_assignments: 1,
};

fn toks(s: &str) -> Vec<String> {
    s.split(' ').map(|x| x.to_string()).collect()
}

#[test]
fn state_reads_exact_values_and_scales() {
    let f = fixture();
    let lex = lexicon(&f);
    let st = qlm_block::transitional::quantity_state(
        &toks("it was 33 % of $1,000.10 and half . what ?"),
        &lex,
        &alu(),
    )
    .unwrap();
    let v: Vec<Value> = st.records.iter().map(|r| r.value.clone()).collect();
    assert_eq!(
        v,
        vec![
            Value::ratio(33, 100).unwrap(),
            Value::ratio(100_010, 100).unwrap(),
            Value::ratio(1, 2).unwrap()
        ]
    );
    assert_eq!(st.question, Some(1));
    assert!(st.records[2].word && !st.records[0].word);
    // a numeral longer than max_chars is not read; nothing is built in
    let mut short = lex.clone();
    short.max_chars = 3;
    assert_eq!(
        qlm_block::transitional::quantity_state(&toks("1234 and 12"), &short, &alu())
            .unwrap()
            .records
            .len(),
        1
    );
    let empty = QuantityLexicon {
        max_chars: 40,
        ..QuantityLexicon::default()
    };
    let st = qlm_block::transitional::quantity_state(&toks("two and 3 . what ?"), &empty, &alu())
        .unwrap();
    assert_eq!(
        st.records,
        vec![Record {
            value: Value::int(3),
            sentence: 0,
            position: 2,
            word: false
        }]
    );
    assert_eq!(st.sentences.len(), 1);
    // a scale the ALU refuses under its limits drops the record
    let tiny = Alu::new(Limits::bounded(4, 4));
    assert!(
        qlm_block::transitional::quantity_state(&toks("99 %"), &lex, &tiny)
            .unwrap()
            .records
            .is_empty()
    );
}

/// Scores by level: a fixed table, for contracts.
struct ByLevel(Vec<f64>);

impl DerivationPolicy for ByLevel {
    fn identity(&self) -> qlm_block::PolicyIdentity {
        qlm_block::PolicyIdentity::Caller
    }
    fn score(
        &mut self,
        _: &QuantityState,
        items: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, qlm_block::PolicyError> {
        Ok(new
            .map(|i| self.0[items[i].level] + i as f64 * 1e-3)
            .collect())
    }
}

#[test]
fn derivations_are_exact_bounded_and_scored_by_the_policy() {
    let lex = lexicon(&fixture());
    let st =
        qlm_block::transitional::quantity_state(&toks("1 and 3 and 0 ."), &lex, &alu()).unwrap();
    let d = derive(
        &st,
        &mut ByLevel(vec![0.0, 1.0, 2.0]),
        &config(2, 2),
        &alu(),
    )
    .unwrap();
    // 3 records; 6 ordered pairs x 4 ops minus the 2 divisions by zero; 2 beam items x 1 record x 4 ops x 2 orders minus zero divisors
    assert_eq!(d.items.iter().filter(|x| x.level == 1).count(), 22);
    assert!(d
        .items
        .iter()
        .any(|x| x.value == Value::ratio(1, 3).unwrap()));
    assert!((d.probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    let lvl2: Vec<&Derivation> = d.items.iter().filter(|x| x.level == 2).collect();
    assert!(!lvl2.is_empty() && lvl2.iter().all(|x| x.used.len() == 3));
    // the beam takes the two best level-1 items (here the last ones enumerated)
    let parents: std::collections::BTreeSet<usize> = (lvl2.iter())
        .flat_map(|x| x.operands.iter())
        .filter_map(|o| match o {
            Operand::Derived(j) => Some(*j),
            _ => None,
        })
        .collect();
    assert_eq!(parents.len(), 2);
    assert!(parents.iter().all(|&j| j >= d.items.len() - lvl2.len() - 2));
    // depth 0: records only; the policy must give one score per item
    let d0 = derive(&st, &mut ByLevel(vec![0.0]), &config(2, 0), &alu()).unwrap();
    assert_eq!(d0.items.len(), 3);
    struct Bad;
    impl DerivationPolicy for Bad {
        fn identity(&self) -> qlm_block::PolicyIdentity {
            qlm_block::PolicyIdentity::Caller
        }
        fn score(
            &mut self,
            _: &QuantityState,
            _: &[Derivation],
            _: Range<usize>,
        ) -> Result<Vec<f64>, qlm_block::PolicyError> {
            Ok(vec![0.0])
        }
    }
    assert!(derive(&st, &mut Bad, &config(2, 1), &alu()).is_err());
    let mut bad = config(2, 1);
    bad.ops.push(AluOp::Neg);
    assert!(derive(&st, &mut ByLevel(vec![0.0; 3]), &bad, &alu()).is_err());
    // the ALU's result bound refuses (and counts) what the caller's limits exclude
    let big = qlm_block::transitional::quantity_state(&toks("100000 and 100000 ."), &lex, &alu())
        .unwrap();
    let small = Alu::new(Limits::bounded(20, 64));
    let d = derive(&big, &mut ByLevel(vec![0.0; 3]), &config(2, 1), &small).unwrap();
    assert!(
        d.refused >= 2
            && d.items
                .iter()
                .all(|x| x.value != Value::int(10_000_000_000i64))
    );
    // values group exactly
    let v = derive(&st, &mut ByLevel(vec![0.0; 3]), &config(2, 1), &alu())
        .unwrap()
        .values();
    let total: f64 = v.iter().map(|x| x.1).sum();
    assert!((total - 1.0).abs() < 1e-12);
    let mut seen = v.iter().map(|x| x.0.clone()).collect::<Vec<_>>();
    seen.dedup();
    assert_eq!(seen.len(), v.len());
}

#[test]
fn expression_says_integers_within_bounds() {
    let e = said();
    assert_eq!(e.text(&Value::int(-12)), Some("-12".into()));
    assert_eq!(e.text(&Value::ratio(1, 2).unwrap()), None);
    assert_eq!(e.text(&Value::int(2_000_000_000)), None);
    let e2 = Expression {
        max_abs: Value::int(10),
        max_places: 2,
    };
    assert_eq!(e2.text(&Value::ratio(5, 2).unwrap()), Some("2.5".into()));
    assert!(Expression {
        max_abs: Value::int(-1),
        max_places: 0
    }
    .check()
    .is_err());
    let d = e.distribution(&[
        (Value::int(3), 0.2),
        (Value::ratio(1, 3).unwrap(), 0.6),
        (Value::int(3), 0.2),
    ]);
    assert_eq!(d, vec![("3".to_string(), 1.0)]);
    assert!(e
        .distribution(&[(Value::ratio(1, 3).unwrap(), 1.0)])
        .is_empty());
}

#[test]
fn gate_errors_and_back_off() {
    let p = GateParams {
        a: 0.1,
        b: 20.0,
        s: 2.0,
        width: 3,
        coarse_len: 2,
        min_lam: 0.1,
    };
    let none: Vec<String> = Vec::new();
    let g = CountedGate::from_counts(
        &none,
        [
            (vec![Some("a"), Some(":"), Some("q1")], 10, 9),
            (vec![Some("a"), Some(":"), Some("q2")], 10, 1),
            (vec![None, Some(":"), Some("q1")], 4, 4),
            (vec![Some("a"), Some(":")], 6, 0),
        ],
        p,
    )
    .unwrap();
    // an unseen fine key backs off to its coarse key's estimate (all keys sharing "a :")
    let lc = (10.0 + 0.1) / (26.0 + 20.1);
    assert!((g.lam(&[Some("a"), Some(":"), Some("q3")]).unwrap() - lc).abs() < 1e-15);
    // a word outside the pool: an unseen key; outside the coarse key's words: the prior
    assert!((g.lam(&[Some("a"), Some(":"), Some("zz")]).unwrap() - lc).abs() < 1e-15);
    let prior = (2.0 * 0.1 / 20.1) / 2.0;
    assert_eq!(g.lam(&[Some("zz"), Some(":"), Some("q1")]).unwrap(), prior);
    // "no word", padding and a word are distinct
    let l_pad = g.lam(&[Some("a"), Some(":")]).unwrap();
    assert!((l_pad - (0.0 + 2.0 * lc) / 8.0).abs() < 1e-15);
    assert_ne!(l_pad, g.lam(&[Some("a"), Some(":"), None]).unwrap());
    assert_eq!(
        g.lam(&[None, Some(":"), Some("q1")]).unwrap(),
        (4.0 + 2.0 * (4.1 / 24.1)) / 6.0
    );
    assert!(
        g.lam(&[Some("a"), Some(":"), Some("q1")]).unwrap()
            > g.lam(&[Some("a"), Some(":"), Some("q2")]).unwrap()
    );
    // ids: the same as words
    let ids: Vec<u32> = ["a", ":", "q1"]
        .iter()
        .map(|w| g.symbol(Some(w)).unwrap())
        .collect();
    assert_eq!(
        g.lam_ids(&ids).unwrap(),
        g.lam(&[Some("a"), Some(":"), Some("q1")]).unwrap()
    );
    assert_eq!((g.len(), g.n_words()), (4, 4));
    assert!(g.nbytes() > 4 * 16);
    // errors: hits above n, a key longer than the width, parameters, too many words for the bits
    assert!(CountedGate::from_counts(&none, [(vec![Some("a")], 1, 2)], p).is_err());
    assert!(CountedGate::from_counts(&none, [(vec![None; 4], 1, 0)], p).is_err());
    assert!(g.lam(&[None; 4]).is_err());
    let e = Vec::<(Vec<Option<&str>>, u64, u64)>::new;
    assert!(CountedGate::from_counts(
        &none,
        e(),
        GateParams {
            a: 0.0,
            b: 0.0,
            ..p
        }
    )
    .is_err());
    assert!(CountedGate::from_counts(&none, e(), GateParams { s: 0.0, ..p }).is_err());
    assert!(CountedGate::from_counts(&none, e(), GateParams { coarse_len: 4, ..p }).is_err());
    assert!(CountedGate::from_counts(&none, e(), GateParams { width: 9, ..p }).is_err());
    let many: Vec<String> = (0..300).map(|i| format!("w{i}")).collect();
    assert!(CountedGate::from_counts(
        &many,
        e(),
        GateParams {
            width: 8,
            coarse_len: 1,
            ..p
        }
    )
    .is_err());
    assert!(CountedGate::from_counts(
        &many[..250],
        e(),
        GateParams {
            width: 8,
            coarse_len: 1,
            ..p
        }
    )
    .is_ok());
}

#[test]
fn comparison_primitives() {
    let a = alu();
    let n = |x: i64| Item::Number(Value::int(x));
    assert!(equal(&a, &n(2), &Item::Number(Value::ratio(4, 2).unwrap())).unwrap());
    assert!(!equal(&a, &n(2), &Item::Number(Value::ratio(5, 2).unwrap())).unwrap());
    assert!(equal(&a, &Item::Token(4), &Item::Token(4)).unwrap());
    assert!(equal(&a, &n(2), &Item::Token(2)).is_err());
    assert!(member(&a, &n(3), &[Item::Token(3), n(1), n(3)]).unwrap());
    assert!(!member(&a, &Item::Token(1), &[n(1)]).unwrap());
    // status against a SlotMemory: an entity with a value of the question word's kind
    let emb = vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.1, 0.9, 0.2, 0.0, 1.0];
    let content = vec![true; 5];
    let cmp = Comparison::new(emb, 2, true, content, 0.8).unwrap();
    let cfg = SlotConfig {
        slot_of: vec![0, 1, 0, 0, 1],
        value: vec![false, false, true, true, true],
        addressable: vec![false; 5],
        recency: 0.0,
        rho: 0.0,
        carry: false,
        consume: false,
    };
    let mut mem = SlotMemory::new(
        qlm_block::state::StateBudgets {
            max_nodes: 64,
            max_edges: 16,
            max_dense_values: 0,
        },
        4,
        IDENTITY,
        cfg.declared(),
    );
    mem.commit(0, &[2], &cfg).unwrap();
    let graph = mem.graph().clone();
    // The first holder supplies the answer. A later holder still has
    // to be valid, even when none of its values would be selected.
    mem.commit(1, &[4], &cfg).unwrap();
    let mut two = mem.graph().clone();
    let view = qlm_block::SlotView::of(&two);
    assert_eq!(
        cmp.status_in(&[0, 2, 1], &view).unwrap(),
        Some(QuestionStatus::Match)
    );
    let late = view.referent(4).unwrap().unwrap();
    let word = two.types.get(qlm_block::cycle::ENTITY_WORD).unwrap();
    two.set_attr(late, word, Value::Bool(true)).unwrap();
    let view = qlm_block::SlotView::of(&two);
    assert_eq!(
        cmp.status_in(&[0, 2], &view).unwrap(),
        Some(QuestionStatus::Match)
    );
    assert_eq!(
        cmp.status_in(&[0, 2, 1], &view),
        Err(qlm_block::slots::SlotWriteError::NotEntity(late))
    );
    let mem = qlm_block::SlotView::of(&graph);
    assert_eq!(
        cmp.status_in(&[0, 2], &mem).unwrap(),
        Some(QuestionStatus::Match)
    );
    assert_eq!(
        cmp.status_in(&[0, 3], &mem).unwrap(),
        Some(QuestionStatus::Mismatch)
    );
    assert_eq!(
        cmp.status_in(&[0, 1], &mem).unwrap(),
        Some(QuestionStatus::Unknown)
    );
    assert_eq!(cmp.status_in(&[1, 2], &mem).unwrap(), None);
    assert!(Comparison::new(vec![1.0; 5], 2, true, vec![], 0.4).is_err());
    // the answer table: smoothing over every answer; no entry, no read
    let t = AnswerTable::new(
        [
            (
                QuestionStatus::Match,
                [("yes".to_string(), 3.0)].into_iter().collect(),
            ),
            (
                QuestionStatus::Mismatch,
                [("no".to_string(), 1.0)].into_iter().collect(),
            ),
        ]
        .into_iter()
        .collect(),
        0.5,
    )
    .unwrap();
    assert_eq!(t.answers(), ["no", "yes"]);
    assert_eq!(
        t.distribution(QuestionStatus::Match).unwrap(),
        vec![("no".to_string(), 0.125), ("yes".to_string(), 0.875)]
    );
    assert!(t.distribution(QuestionStatus::Unknown).is_none());
    assert!(AnswerTable::new(HashMap::new(), -1.0).is_err());
}

/// The value read's question frame and the latest question (gate keys, Boolean read) are two
/// functions, not one duplicated: on the same words they give different spans.
#[test]
fn question_frame_and_latest_question_are_different_functions() {
    let lex = lexicon(&fixture());
    let span = qlm_block::compose::QuestionSpan {
        delimiters: toks(". ? !"),
        mark: "?".into(),
    };
    let w = toks("q : a has 3 . how many ? then b");
    // the frame starts after the last label pair and runs to the question mark, included
    assert_eq!(qlm_block::quantity::frame(&w, &lex), 2..9);
    // the latest question starts after the last delimiter before the mark, mark excluded
    assert_eq!(span.find(&w), Some((6, 8)));
    assert_eq!(span.words(&w).to_vec(), toks("how many"));
    // without a question mark: the frame is still a range (to the end); there is no question
    let w = toks("q : a has 3 .");
    assert_eq!(qlm_block::quantity::frame(&w, &lex), 2..6);
    assert_eq!(span.find(&w), None);
    assert!(span.words(&w).is_empty());
}

#[test]
fn compiled_prefix_rates_preserve_backoff_rounding_and_coarse_overflow() {
    let p = GateParams {
        a: 0.17,
        b: 2.03,
        s: 1.9,
        width: 2,
        coarse_len: 1,
        min_lam: 0.,
    };
    let cells = [
        (vec![Some("a"), Some("b")], 7, 4),
        (vec![Some("a"), None], 2, 1),
    ];
    let g = CountedGate::from_counts(&[], cells, p).unwrap();
    let (keys, n, hits) = g.fine_counts();
    let decoded =
        CountedGate::from_packed(g.pool(), keys.to_vec(), n.to_vec(), hits.to_vec(), p).unwrap();
    let mut differs = false;
    for a in [Some("a"), Some("b"), Some("missing"), None] {
        for b in [Some("a"), Some("b"), Some("missing"), None] {
            let (n, h) = if a == Some("a") { (9., 5.) } else { (0., 0.) };
            let primary = (h + p.a) / (n + p.a + p.b);
            let (n, h) = match (a, b) {
                (Some("a"), Some("b")) => (7., 4.),
                (Some("a"), None) => (2., 1.),
                _ => (0., 0.),
            };
            let expected = (h + p.s * primary) / (n + p.s);
            differs |= n == 0. && primary.to_bits() != expected.to_bits();
            for t in [&g, &decoded] {
                assert_eq!(t.lam(&[a, b]).unwrap().to_bits(), expected.to_bits());
            }
        }
    }
    assert!(differs);
    let bad = CountedGate::from_counts(
        &[],
        [
            (vec![None, None], u32::MAX as u64, 1),
            (vec![None, Some("b")], 1, 0),
        ],
        p,
    );
    assert_eq!(bad.unwrap_err(), "count 4294967296 exceeds u32");
    assert_eq!(
        CountedGate::from_packed(g.pool(), keys.to_vec(), vec![u32::MAX, 1], vec![0, 0], p)
            .unwrap_err(),
        "count 4294967296 exceeds u32"
    );
}

#[test]
fn unknown_inside_a_coarse_key_never_matches_a_short_padded_prefix() {
    let params = GateParams {
        a: 1.,
        b: 1.,
        s: 2.,
        width: 3,
        coarse_len: 2,
        min_lam: 0.,
    };
    let prefix = Some("known");
    let gate = CountedGate::from_counts(
        &[],
        [(vec![prefix], 6, 6), (vec![prefix, None], 6, 0)],
        params,
    )
    .unwrap();
    let (keys, n, hits) = gate.fine_counts();
    let decoded = CountedGate::from_packed(
        gate.pool(),
        keys.to_vec(),
        n.to_vec(),
        hits.to_vec(),
        params,
    )
    .unwrap();
    for table in [&gate, &decoded] {
        // Distinguish physical padding, an explicit NO_WORD, and an unseen symbol.
        assert_eq!(table.lam(&[prefix]).unwrap(), 7.75 / 8.);
        assert_eq!(table.lam(&[prefix, None]).unwrap(), 0.25 / 8.);
        assert_eq!(table.lam(&[prefix, Some("unknown")]).unwrap(), 0.5);
    }
}

#[path = "dependencies/panel.rs"]
mod dependency_panel;
#[test]
fn dependency_answer() {
    use dependency_panel::{probe, Rows};
    use qlm_block::compare::{AnswerTable, QuestionStatus::*};
    let run = |&(a, b, smoothing): &(f64, f64, f64)| -> Result<Rows, String> {
        let t = AnswerTable::new(
            [
                (Match, [("yes".into(), a), ("no".into(), b)].into()),
                (Mismatch, [("no".into(), 3.)].into()),
            ]
            .into(),
            smoothing,
        )?;
        assert_eq!(t.distribution(Unknown), None);
        let probs = |k| {
            t.distribution(k)
                .unwrap()
                .into_iter()
                .map(|(_, v)| v.to_bits())
                .collect()
        };
        Ok((probs(Mismatch), probs(Match)))
    };
    let b = (6., 2., 0.1);
    assert_eq!(
        probe("B1.9", "yes", &b, [0., 6.1, 1.], |x, v| x.0 = v, run),
        ["downstream"; 3]
    );
    probe("B1.9", "no", &b, [0., 2.1, 9.], |x, v| x.1 = v, run);
    probe("B1.9", "smoothing", &b, [0., 0.11, 1.], |x, v| x.2 = v, run);
}
