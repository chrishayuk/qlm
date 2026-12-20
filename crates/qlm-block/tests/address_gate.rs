//! The minimal native E3 selection (compose::AddressTable): the numeric reads' weights keyed by graph features.
//! - parity: an address table keyed on today's key (the two words back, each its own class) gives today's
//!   word-keyed gate exactly, every distribution bit-equal;
//! - the key is the rows' features (one implementation), written on the graph beside the read with its weight;
//! - refusals of a malformed table.

use qlm_alu::{AluOp, Value};
use qlm_block::bench_data;
use qlm_block::compose::*;
use qlm_block::quantity::NumeralTokens;
use qlm_block::spell::SpellParams;
use qlm_block::DerivationPolicy;
use qlm_block::*;
use std::ops::Range;
use std::sync::Arc;

const UNK: u32 = 3;
const W: [(u32, &str); 11] = [
    (10, "question"),
    (11, ":"),
    (12, "3"),
    (13, "4"),
    (14, "and"),
    (15, "?"),
    (16, "answer"),
    (17, "7"),
    (18, "-"),
    (19, "how"),
    (20, "many"),
];
const DIGITS: &str = "0123456789";

fn id(w: &str) -> u32 {
    W.iter().find(|x| x.1 == w).unwrap().0
}

fn model() -> Arc<Model> {
    Arc::new(bench_data::model(bench_data::Sizes::SMALL, false, 21))
}

fn words(m: &Model) -> Vec<String> {
    let mut w: Vec<String> = (0..m.v1()).map(|i| format!("x{i}")).collect();
    for (i, s) in W {
        w[i as usize] = s.to_string();
    }
    w
}

fn numeric_cfg() -> NumericReadConfig {
    let cap: Value = "1000000000".parse().unwrap();
    NumericReadConfig {
        derive: DeriveConfig {
            ops: vec![AluOp::Add, AluOp::Sub, AluOp::Mul, AluOp::Div],
            depth: 1,
            beam: 20,
            max_abs: Some(cap.clone()),
            bound_from: 2,
            capabilities: Vec::new(),
            max_expansions: 100_000,
            max_work: 1 << 40,
        },
        result_bits: 4096,
        work_bits: 1 << 16,
        expression: Expression {
            max_abs: cap,
            max_places: 0,
        },
        min_lam: 0.1,
        post_n: 0.0,
        sign: "-".into(),
        tokens: NumeralTokens {
            prefixes: vec!["$".into()],
            group_sep: Some(','),
            group_len: 3,
            decimal_sep: Some('.'),
        },
        question: QuestionSpan {
            delimiters: [".", "?", "!", ":", "\n"].map(String::from).to_vec(),
            mark: "?".into(),
        },
        // today's key without question words: the two words back
        value_key: QuestionKey {
            question_words: 0,
            empty_as_none: false,
        },
        bool_key: QuestionKey {
            question_words: 1,
            empty_as_none: true,
        },
        end_word: "\n".into(),
        max_offered: None,
    }
}

fn lexicon() -> QuantityLexicon {
    QuantityLexicon {
        max_chars: 40,
        sentence_end: [".", "?", "!"].map(String::from).into(),
        question_end: ["?".to_string()].into(),
        frame_labels: ["question".to_string()].into(),
        label_sep: ":".into(),
        frame_window: 200,
        ..Default::default()
    }
}

fn params(width: usize) -> GateParams {
    GateParams {
        a: 1.0,
        b: 3.0,
        s: 2.0,
        width,
        coarse_len: 1,
        min_lam: 0.1,
    }
}

/// Counts under the two words back (None: before the start).
fn counted() -> Vec<([Option<&'static str>; 2], u64, u64)> {
    vec![
        ([Some("question"), Some(":")], 9, 1),
        ([Some(":"), Some("3")], 4, 0),
        ([Some("4"), Some("?")], 6, 1),
        ([Some("?"), Some("\n")], 5, 1),
        ([Some("answer"), Some(":")], 20, 18),
        ([Some("\n"), Some("answer")], 3, 0),
        ([None, Some("question")], 7, 0),
    ]
}

fn ngram() -> CharNgram {
    let words: Vec<(Vec<u16>, f64)> = ["12", "3", "45", "100"]
        .iter()
        .map(|w| (w.bytes().map(|b| (b - b'0') as u16).collect(), 1.0))
        .collect();
    CharNgram::count(&words, 3, DIGITS.len() + 2).unwrap()
}

fn config(m: &Model) -> ComposeConfig {
    let mut symbols: Vec<char> = DIGITS.chars().collect();
    symbols.push('?');
    ComposeConfig {
        end: m.end() as u32,
        unk: Some(UNK),
        stages: vec![],
        spell: Some(SpellStageConfig {
            symbols,
            fallback: 10,
            params: SpellParams {
                lam: 0.9,
                half: 1e9,
                beta: 5.0,
                max_len: 6,
            },
            max_words: None,
        }),
        top: vec![TopStageConfig::Numeric(numeric_cfg())],
    }
}

/// The word gate (today's) and its counts as an address table over the identity class map: word id i is class i.
fn compositions(m: &Model) -> (Composition, Composition) {
    let w = words(m);
    let word_gate = Arc::new(
        CountedGate::from_counts(
            &w,
            counted().into_iter().map(|(k, n, h)| (k.to_vec(), n, h)),
            params(2),
        )
        .unwrap(),
    );
    let class_of = |s: &str| match s {
        "\n" => format!("c{}", m.end()),
        s => format!("c{}", w.iter().position(|x| x == s).unwrap()),
    };
    let keys: Vec<(Vec<Option<String>>, u64, u64)> = (counted().into_iter())
        .map(|(k, n, h)| (k.iter().map(|x| x.map(class_of)).collect(), n, h))
        .collect();
    let address_gate = CountedGate::from_counts(
        &[],
        keys.iter()
            .map(|(k, n, h)| (k.iter().map(|x| x.as_deref()).collect(), *n, *h)),
        params(2),
    )
    .unwrap();
    let data = |address: Option<AddressTable>| ComposeData {
        char_ngram: Some(Arc::new(ngram())),
        numeric: Some(NumericData {
            address,
            lexicon: Arc::new(lexicon()),
            value_gate: word_gate.clone(),
            boolean: None,
        }),
        words: Some(Arc::new(w.clone())),
        ..Default::default()
    };
    let table = AddressTable::new(
        vec!["c2".into(), "c1".into()],
        vec![vec![], vec![]],
        Arc::new((0..m.v1() as u32).map(|i| i + 1).collect()),
        Arc::new(address_gate),
        None,
        m.v1(),
    )
    .unwrap();
    let c = |d| Composition::new(config(m), d, m.v1()).unwrap();
    (c(data(None)), c(data(Some(table))))
}

/// Scores every derivation 0.
struct Flat;
impl ReadPolicy for Flat {
    fn initial(&self) -> Box<dyn ReadPolicy> {
        Box::new(Flat)
    }
    fn begin(&mut self, _: &str) -> Result<(), String> {
        Ok(())
    }
}

impl DerivationPolicy for Flat {
    fn identity(&self) -> qlm_block::PolicyIdentity {
        qlm_block::PolicyIdentity::Caller
    }
    fn score(
        &mut self,
        _: &QuantityState,
        _: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, qlm_block::PolicyError> {
        Ok(vec![0.0; new.len()])
    }
}

fn document(m: &Model) -> Vec<u32> {
    let mut ids: Vec<u32> = ["question", ":", "3", "and", "4", "?"].map(id).to_vec();
    ids.push(m.end() as u32);
    ids.extend(["answer", ":"].map(id));
    ids.push(id("7"));
    ids.push(m.end() as u32);
    ids
}

#[test]
fn an_identity_class_table_gives_todays_gate_exactly() {
    let m = model();
    let (today, address) = compositions(&m);
    let s = |c: &Composition| {
        c.session_with(m.clone(), Policy::Threshold, 64, Some(Box::new(Flat)))
            .unwrap()
    };
    let (mut a, mut b) = (s(&today), s(&address));
    let bits = |x: &[f64]| x.iter().map(|y| y.to_bits()).collect::<Vec<_>>();
    for t in document(&m) {
        let (p, q) = (a.next_log_probs().unwrap(), b.next_log_probs().unwrap());
        assert_eq!(bits(&p), bits(&q), "before id {t}");
        assert_eq!(a.push(t).unwrap().to_bits(), b.push(t).unwrap().to_bits());
    }
    // the read applied somewhere (the counted answer key), and the address read wrote its weight and key
    let g = b.document().graph();
    let (read, key) = (
        g.types.get(NUMERIC_READ).unwrap(),
        g.types.get(NUMERIC_READ_KEY).unwrap(),
    );
    let rows: Vec<(f64, Vec<f64>)> = (g.token_nodes().iter())
        .filter_map(|&n| Some((g.dense(n, read)?[0], g.dense(n, key)?.to_vec())))
        .collect();
    // every word start read, the last pushed word's not yet (it is read at the next word start)
    assert_eq!(rows.len(), document(&m).len() - 1);
    assert!(rows.iter().any(|r| r.0 > 0.5));
    let ga = a.document().graph();
    assert!(ga.types.get(NUMERIC_READ_KEY).is_none());
    // the weights equal today's at every Token
    let ra = ga.types.get(NUMERIC_READ).unwrap();
    let today_lams: Vec<f64> = (ga.token_nodes().iter())
        .filter_map(|&n| ga.dense(n, ra).map(|r| r[0]))
        .collect();
    assert_eq!(
        bits(&today_lams),
        bits(&rows.iter().map(|r| r.0).collect::<Vec<_>>())
    );
}

#[test]
fn the_key_is_the_rows_features_and_the_weight_is_the_tables() {
    let m = model();
    let (_, address) = compositions(&m);
    let s = address
        .session_with(m.clone(), Policy::Threshold, 64, Some(Box::new(Flat)))
        .unwrap();
    let mut s = s;
    let cfg = InvokeRowsConfig {
        top_k: 3,
        every: false,
        positions: RowPositions::All,
        classes: None,
        evidence: None,
    };
    let rows = s.invoke_rows(&document(&m), &cfg).unwrap();
    assert!(!rows.is_empty());
    let table = address
        .data()
        .numeric
        .as_ref()
        .unwrap()
        .address
        .clone()
        .unwrap();
    let w = words(&m);
    for r in &rows {
        let j = r.to_json();
        let key: Vec<Option<String>> =
            serde_json::from_value(j["features"]["key"].clone()).unwrap();
        // c2, c1: the identity classes of the two words back, as the rows report the words
        let class = |x: &serde_json::Value| {
            x.as_str().map(|s| match s {
                "\n" => format!("c{}", m.end()),
                s => format!("c{}", w.iter().position(|y| y == s).unwrap()),
            })
        };
        assert_eq!(
            key,
            [class(&j["features"]["w2"]), class(&j["features"]["w1"])],
            "{j}"
        );
        let lam = table.lam(&key, false).unwrap().unwrap();
        assert_eq!(lam.to_bits(), r.value.lam.to_bits());
    }
}

#[test]
fn every_family_keys_from_the_graph() {
    let m = model();
    let w = words(&m);
    let gate = CountedGate::from_counts(&[], std::iter::empty(), params(6)).unwrap();
    let mut classes = vec![0u32; m.v1()];
    classes[id("3") as usize] = 5;
    let table = AddressTable::new(
        ["R", "Q", "P", "K", "c1", "c2"].map(String::from).to_vec(),
        vec![
            vec![0, 1, 2],
            vec![0, 1],
            vec![0, 1],
            vec![],
            vec![],
            vec![],
        ],
        Arc::new(classes),
        Arc::new(gate),
        None,
        m.v1(),
    )
    .unwrap();
    let f = Features {
        records: 5,
        question: None,
        said: 0,
        kind: "number",
        w1: Some(Some(id("3"))),
        w2: None,
    };
    let key = table.key(&f);
    assert_eq!(
        key,
        [
            Some("2".into()),
            Some("N".into()),
            Some("0".into()),
            Some("number".into()),
            Some("c4".into()),
            None
        ]
    );
    assert_eq!(table.key_of_row(&table.row(&f)), key);
    let f = Features {
        question: Some(3),
        w1: Some(None),
        w2: Some(Some(id("and"))),
        ..f
    };
    assert_eq!(table.key(&f)[1], Some("1".into()));
    assert_eq!(table.key(&f)[4], Some(String::new()));
    assert_eq!(table.key(&f)[5], Some(String::new()));
    let _ = w;
}

#[test]
fn a_malformed_table_is_refused() {
    let m = model();
    let g =
        |width| Arc::new(CountedGate::from_counts(&[], std::iter::empty(), params(width)).unwrap());
    let classes = Arc::new(vec![0u32; m.v1()]);
    let t = |f: &[&str], b: Vec<Vec<u64>>, c: Arc<Vec<u32>>, width| {
        AddressTable::new(
            f.iter().map(|s| s.to_string()).collect(),
            b,
            c,
            g(width),
            None,
            m.v1(),
        )
    };
    assert!(t(&["R"], vec![vec![0, 1]], classes.clone(), 1).is_ok());
    assert!(t(&["X"], vec![vec![]], classes.clone(), 1).is_err());
    assert!(t(&["R", "R"], vec![vec![0], vec![0]], classes.clone(), 2).is_err());
    assert!(t(&["R"], vec![vec![1, 2]], classes.clone(), 1).is_err());
    assert!(t(&["R"], vec![vec![0, 2, 2]], classes.clone(), 1).is_err());
    assert!(t(&["K"], vec![vec![0]], classes.clone(), 1).is_err());
    assert!(t(&["R"], vec![vec![0]], Arc::new(vec![0; 3]), 1).is_err());
    assert!(t(&["R"], vec![vec![0]], classes.clone(), 2).is_err());
    assert!(t(&[], vec![], classes, 1).is_err());
}

/// The construction path for model data: a table from its counts equals one from built gates.
#[test]
fn a_table_from_counts_equals_one_from_gates() {
    let m = model();
    let (_, address) = compositions(&m);
    let built = address
        .data()
        .numeric
        .as_ref()
        .unwrap()
        .address
        .clone()
        .unwrap();
    let w = words(&m);
    let class_of = |s: &str| match s {
        "\n" => format!("c{}", m.end()),
        s => format!("c{}", w.iter().position(|x| x == s).unwrap()),
    };
    let cells: Vec<(Vec<Option<String>>, u64, u64)> = (counted().into_iter())
        .map(|(k, n, h)| (k.iter().map(|x| x.map(class_of)).collect(), n, h))
        .collect();
    let classes: Vec<Option<u32>> = (0..m.v1() as u32).map(Some).collect();
    let p = params(2);
    let est = AddressEstimator {
        a: p.a,
        b: p.b,
        s: p.s,
        coarse_len: p.coarse_len,
        min_lam: p.min_lam,
    };
    let fam = || vec!["c2".to_string(), "c1".to_string()];
    let t = AddressTable::from_counts(fam(), vec![vec![], vec![]], &classes, &cells, None, est)
        .unwrap();
    assert_eq!(t, built);
    // refused as `new` refuses, and a class index past u32
    assert!(
        AddressTable::from_counts(fam(), vec![vec![0], vec![]], &classes, &cells, None, est)
            .is_err()
    );
    let over = vec![Some(u32::MAX); m.v1()];
    assert!(
        AddressTable::from_counts(fam(), vec![vec![], vec![]], &over, &cells, None, est).is_err()
    );
}

/// After a sign word the read continues: no new read is made at the next word start, so its weight is the read's
/// posterior after the sign word, λ·m / ((1 − λ)·p + λ·m), with m the read's share of negative values among its sayable
/// values and p the sign word's probability below the read (the
/// sequence mixture's Bayes update, carried on the graph as numeric.continues), not the table's value under that word
/// start's key. This is the one row of mid-training's 200-row parity fixture that differs from the table, by design.
#[test]
fn a_read_across_a_sign_word_keeps_its_weight() {
    let m = model();
    let (_, address) = compositions(&m);
    let table = address
        .data()
        .numeric
        .as_ref()
        .unwrap()
        .address
        .clone()
        .unwrap();
    let mut ids: Vec<u32> = ["question", ":", "3", "and", "4", "?"].map(id).to_vec();
    ids.push(m.end() as u32);
    ids.extend(["answer", ":", "-", "7"].map(id));
    let mut s = address
        .session_with(m.clone(), Policy::Threshold, 64, Some(Box::new(Flat)))
        .unwrap();
    let cfg = InvokeRowsConfig {
        top_k: 1000,
        every: false,
        positions: RowPositions::All,
        classes: None,
        evidence: None,
    };
    let rows = s.invoke_rows(&ids, &cfg).unwrap();
    let (at_sign, after) = (&rows[ids.len() - 2], &rows[ids.len() - 1]);
    assert_eq!(at_sign.y, id("-"));
    assert!(
        !at_sign.continues && at_sign.value.lam >= at_sign.min_lam,
        "the read applies at the sign word"
    );
    assert!(after.continues, "the read continues across the sign word");
    let lam = at_sign.value.lam;
    let mass: f64 = (at_sign.value.top.iter())
        .filter(|c| c.value.starts_with('-'))
        .map(|c| c.q)
        .sum();
    assert!(
        mass > 0.0 && at_sign.value.count <= 1000,
        "every value is in top: {}",
        at_sign.value.count
    );
    // the kernel's update (ValueReadSession::push): the read's mass on negative values among its sayable values,
    // against the distribution below the read
    let mass = mass / at_sign.value.sayable;
    let p = at_sign.log_p_lang.exp();
    let post = lam * mass / ((1.0 - lam) * p + lam * mass);
    assert!(
        (after.value.lam - post).abs() < 1e-12,
        "{post} vs {}",
        after.value.lam
    );
    assert_ne!(after.value.lam.to_bits(), lam.to_bits());
    // the key reported there is the word start's own, and the table gives it another weight
    let key: Vec<Option<String>> = serde_json::from_value(after.features["key"].clone()).unwrap();
    let own = table.lam(&key, false).unwrap().unwrap();
    assert_ne!(own.to_bits(), after.value.lam.to_bits(), "{own}");
}
