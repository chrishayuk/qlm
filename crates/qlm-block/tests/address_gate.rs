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
            end_prior: qlm_block::compose::EndPrior::new(
                word_gate.params().a,
                word_gate.params().b,
            )
            .unwrap(),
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
    let key = table.key(&f).unwrap();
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
    assert_eq!(table.key_of_row(&table.row(&f).unwrap()).unwrap(), key);
    let f = Features {
        question: Some(3),
        w1: Some(None),
        w2: Some(Some(id("and"))),
        ..f
    };
    assert_eq!(table.key(&f).unwrap()[1], Some("1".into()));
    assert_eq!(table.key(&f).unwrap()[4], Some(String::new()));
    assert_eq!(table.key(&f).unwrap()[5], Some(String::new()));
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
    assert!(t(&["R"], vec![vec![0, 1 << 53, 1 << 54]], classes.clone(), 1).is_ok());
    for bad in [(1 << 53) + 1, u64::MAX] {
        assert!(t(&["R"], vec![vec![0, bad]], classes.clone(), 1).is_err());
    }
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
    // the kernel's update (ValueKernel::advance): the read's mass on negative values among its sayable values,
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

/// A live K table. Different counts make checking the actual weight
/// independent of merely echoing a plausible key in the report.
fn kinds(m: &Model, skip: bool) -> Composition {
    let mut data = compositions(m).1.data().clone();
    let w = Arc::make_mut(data.words.as_mut().unwrap());
    w[id("how") as usize] = "4?5!".into();
    w[id("many") as usize] = "both".into();
    let numeric = data.numeric.as_mut().unwrap();
    let lex = Arc::make_mut(&mut numeric.lexicon);
    lex.number_words.insert("both".into(), Value::int(2));
    if skip {
        lex.not_in_question.insert("both".into());
    }
    let counts = CountedGate::from_counts(
        &[],
        [(vec![Some("number")], 10, 9), (vec![Some("word")], 10, 1)],
        params(1),
    )
    .unwrap();
    numeric.address = Some(
        AddressTable::new(
            vec!["K".into()],
            vec![vec![]],
            Arc::new(vec![0; m.v1()]),
            Arc::new(counts),
            None,
            m.v1(),
        )
        .unwrap(),
    );
    Composition::new(config(m), data, m.v1()).unwrap()
}

#[test]
fn lexical_kind_follows_the_graph_token_including_after_the_frame() {
    use qlm_block::compose::edit_request::GraphEditRequest;
    let m = model();
    for skip in [false, true] {
        let c = kinds(&m, skip);
        let table = c.data().numeric.as_ref().unwrap().address.as_ref().unwrap();
        let session = || {
            c.session_with(m.clone(), Policy::Threshold, 64, Some(Box::new(Flat)))
                .unwrap()
        };
        let check = |s: &mut ComposedSession<Arc<Model>>, expected: &str| {
            let row = s
                .next_log_probs()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>();
            let g = s.document().graph();
            let n = *g.token_nodes().last().unwrap();
            let key = table
                .key_of_row(g.dense(n, g.types.get(NUMERIC_READ_KEY).unwrap()).unwrap())
                .unwrap();
            assert_eq!(key, vec![Some(expected.into())]);
            let weight = g.dense(n, g.types.get(NUMERIC_READ).unwrap()).unwrap()[0];
            assert_eq!(
                weight.to_bits(),
                table.lam(&key, false).unwrap().unwrap().to_bits()
            );
            drop(g);
            assert_eq!(s.replay_difference().unwrap(), None);
            (weight.to_bits(), row)
        };
        for (word, kind) in [
            ("3", "number"),
            ("how", "number"),
            ("many", if skip { "word" } else { "number" }),
            ("and", "word"),
        ] {
            for after in [false, true] {
                let mut s = session();
                if after {
                    s.push_unscored(id("?")).unwrap();
                }
                s.push_unscored(id(word)).unwrap();
                check(&mut s, kind);
            }
        }
        // Losing the optional Form does not rewrite the observed Token.
        let mut detached = session();
        detached.push_unscored(id("3")).unwrap();
        let token = detached.document().graph().token_nodes()[0];
        detached
            .apply_graph_edit(GraphEditRequest::FormLink {
                token,
                attached: false,
            })
            .unwrap();
        let mut attached = session();
        attached.push_unscored(id("3")).unwrap();
        assert_eq!(
            check(&mut detached, "number"),
            check(&mut attached, "number")
        );

        // Inside the frame the same edit may create a new productive read.
        // Such a transition cannot replace a differently shaped history.
        let mut unaligned = session();
        unaligned.push_unscored(id("and")).unwrap();
        unaligned.push_unscored(m.end() as u32).unwrap();
        let node = unaligned.document().graph().token_nodes()[0];
        let before = (
            unaligned.record(),
            unaligned.document().graph().mutation_revision(),
        );
        assert!(matches!(
            unaligned.apply_graph_edit(GraphEditRequest::TokenSet {
                node,
                token: id("3")
            }),
            Err(qlm_block::compose::edit_request::GraphEditError::Reconstruct(_))
        ));
        assert_eq!(
            before,
            (
                unaligned.record(),
                unaligned.document().graph().mutation_revision()
            )
        );
        assert_eq!(unaligned.replay_difference().unwrap(), None);

        let mut s = session();
        for id in c.vocab().unwrap().spell("12").unwrap() {
            s.push_unscored(id).unwrap();
        }
        check(&mut s, "spelled");
        let mut s = session();
        s.push_unscored(m.end() as u32).unwrap();
        check(&mut s, "end");
        let mut s = session();
        // Outside the frame the edit changes the lexical key without
        // creating a new operand and changing the count of read transitions.
        s.push_unscored(id("?")).unwrap();
        s.push_unscored(id("and")).unwrap();
        let node = s.document().graph().token_nodes()[1];
        let edit = GraphEditRequest::TokenSet {
            node,
            token: id("3"),
        };
        assert!(matches!(
            s.apply_graph_edit(edit.clone()),
            Err(qlm_block::compose::edit_request::GraphEditError::OpenSentence { .. })
        ));
        // Token edits reconstruct the read at the changed occurrence.
        // Close the sentence first so the edit is legal.
        s.push_unscored(m.end() as u32).unwrap();
        let saved = |s: &ComposedSession<Arc<Model>>| {
            let g = s.document().graph();
            let n = g.token_nodes()[1];
            (
                table
                    .key_of_row(g.dense(n, g.types.get(NUMERIC_READ_KEY).unwrap()).unwrap())
                    .unwrap(),
                g.dense(n, g.types.get(NUMERIC_READ).unwrap()).unwrap()[0].to_bits(),
            )
        };
        let initial = saved(&s);
        assert_eq!(initial.0, [Some("word".into())]);
        s.apply_graph_edit(edit).unwrap();
        let changed = saved(&s);
        assert_eq!(changed.0, [Some("number".into())]);
        assert_ne!(initial.1, changed.1);
        let mut fresh = session();
        fresh.push_unscored(id("?")).unwrap();
        fresh.push_unscored(id("3")).unwrap();
        fresh.push_unscored(m.end() as u32).unwrap();
        assert_eq!(changed, saved(&fresh));
        assert_eq!(check(&mut s, "end"), check(&mut fresh, "end"));
    }
}

/// Isolate the recorded observation from the frozen estimator. Only the
/// test feature can write past the normal logged edit boundary.
#[test]
fn settlement_uses_the_observed_weight_for_both_addresses() {
    let m = model();
    let (word, graph) = compositions(&m);
    for c in [word, graph] {
        let mut s = c
            .session_with(m.clone(), Policy::Threshold, 64, Some(Box::new(Flat)))
            .unwrap();
        for &t in &document(&m)[..9] {
            s.push(t).unwrap();
        }
        s.next_log_probs().unwrap();
        {
            let mut g = s.document().graph_mut();
            let n = *g.token_nodes().last().unwrap();
            let read = g.types.get(NUMERIC_READ).unwrap();
            assert_ne!(g.dense(n, read).unwrap()[0], 0.625);
            g.set_dense(n, read, &[0.625]).unwrap();
        }
        s.push(id("7")).unwrap();
        assert_eq!(s.traces().last().unwrap().lam, 0.625);
    }
}

#[path = "dependencies/numeric.rs"]
mod dependencies;

#[test]
fn graph_session_and_replay_release_the_inactive_word_table() {
    let m = model();
    let (_, c) = compositions(&m);
    let inactive = Arc::downgrade(&c.data().numeric.as_ref().unwrap().value_gate);
    let mut s = c
        .session_with(m.clone(), Policy::Threshold, 64, Some(Box::new(Flat)))
        .unwrap();
    drop(c);
    assert!(inactive.upgrade().is_none());
    for t in document(&m) {
        s.push(t).unwrap();
    }
    assert!(s.replay_difference().unwrap().is_none());
    assert_eq!(s.traces().last().unwrap().value, "7");
}

#[path = "dependencies/context.rs"]
mod context;

/// Intervene before the first read on '?' so no earlier offer is invalidated.
/// A different allocation of the same text supplies the reference result.
#[test]
fn successor_order_controls_both_numeric_addresses() {
    use qlm_block::state::sequence::PRECEDES;
    let m = model();
    let (word, graph) = compositions(&m);
    for c in [word, graph] {
        let observe = |reversed: bool, edit: bool, restore: bool| {
            let mut s = c
                .session_with(m.clone(), Policy::Threshold, 64, Some(Box::new(Flat)))
                .unwrap();
            let mut ids = document(&m)[..6].to_vec();
            if reversed {
                ids.swap(2, 4);
            }
            for &t in &ids {
                s.push_unscored(t).unwrap();
            }
            let nodes = s.document().graph().token_nodes().to_vec();
            let set_order = |s: &ComposedSession<Arc<Model>>, order: &[usize]| {
                let mut g = s.document().graph_mut();
                let p = g.types.get(PRECEDES).unwrap();
                for &n in &nodes {
                    g.remove_edges(n, p).unwrap();
                }
                for w in order.windows(2).rev() {
                    g.add_edge(nodes[w[0]], p, nodes[w[1]], 1.).unwrap();
                }
                assert_eq!(g.token_nodes(), nodes);
            };
            assert_eq!(s.words().unwrap()[2], if reversed { "4" } else { "3" });
            if edit {
                set_order(&s, &[0, 1, 4, 3, 2]);
                assert!(s.words().is_err());
                set_order(&s, &[0, 1, 4, 3, 2, 5]);
                assert_eq!(s.words().unwrap()[2], if reversed { "3" } else { "4" });
                if restore {
                    set_order(&s, &[0, 1, 2, 3, 4, 5]);
                }
            }
            s.next_log_probs().unwrap();
            let g = s.document().graph();
            let row = |name| {
                g.types
                    .get(name)
                    .and_then(|t| g.dense(nodes[5], t))
                    .map(|r| r.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
            };
            (
                s.words().unwrap(),
                row(NUMERIC_READ).unwrap(),
                row(NUMERIC_READ_KEY),
            )
        };
        let original = observe(false, false, false);
        let alternate = observe(true, false, false);
        assert_ne!(original.1, alternate.1);
        assert_eq!(observe(false, true, false), alternate);
        assert_eq!(observe(true, true, false), original);
        assert_eq!(observe(false, true, true), original);
    }
}

#[test]
fn invalid_declarations_and_partial_observations_cannot_choose_another_key() {
    let m = model();
    let (_, c) = compositions(&m);
    let table = c.data().numeric.as_ref().unwrap().address.as_ref().unwrap();
    let features = Features {
        w1: Some(Some(id("3"))),
        w2: None,
        records: 0,
        question: None,
        said: 0,
        kind: "number",
    };
    let row = table.row(&features).unwrap();
    assert_eq!(row, [-1., f64::from(id("3") + 1)]);
    assert!(table.key_of_row(&row[..1]).is_err());
    for bad in [f64::NAN, f64::INFINITY, 0.5, -2., f64::from(u32::MAX) + 1.] {
        assert!(table.key_of_row(&[0., bad]).is_err());
    }
    for field in 0..4 {
        // Mutate valid data *after* initial construction to check admission.
        let mut edited = table.clone();
        match field {
            0 => edited.families[0] = "typo".into(),
            1 => edited.families[0] = edited.families[1].clone(),
            2 => edited.bins.clear(),
            _ => {
                Arc::make_mut(&mut edited.classes).pop();
            }
        }
        assert!(c.with_address(Some(edited)).is_err(), "{field}");
    }
    assert!(table
        .key(&Features {
            w1: Some(Some(m.v1() as u32)),
            ..features
        })
        .is_err());
    for key in [None, Some([0.5, 1.]), Some([-1., f64::from(id("3") + 1)])] {
        let mut s = c
            .session_with(m.clone(), Policy::Threshold, 64, Some(Box::new(Flat)))
            .unwrap();
        s.push_unscored(id("3")).unwrap();
        {
            let mut g = s.document().graph_mut();
            let n = g.token_sequence().unwrap()[0];
            let read = g.declare_dense(NUMERIC_READ, 1).unwrap();
            g.set_dense(n, read, &[0.25]).unwrap();
            if let Some(x) = key {
                let t = g.declare_dense(NUMERIC_READ_KEY, 2).unwrap();
                g.set_dense(n, t, &x).unwrap();
            }
        }
        let rev = s.document().graph().mutation_revision();
        let got = s.next_log_probs();
        if key == Some([-1., f64::from(id("3") + 1)]) {
            got.unwrap();
        } else {
            assert!(got.unwrap_err().to_string().contains("address key"));
            assert_eq!(rev, s.document().graph().mutation_revision());
        }
    }
}

#[test]
fn absent_prefix_cannot_allocate_an_unbounded_key() {
    let m = model();
    let (old, graph) = compositions(&m);
    let mut cfg = config(&m);
    let TopStageConfig::Numeric(n) = &mut cfg.top[0];
    n.value_key.question_words = usize::MAX;
    for (c, active) in [(&old, true), (&graph, false)] {
        let mut s = match Composition::new(cfg.clone(), c.data().clone(), m.v1()) {
            Ok(c) => c
                .session_with(m.clone(), Policy::Threshold, 64, Some(Box::new(Flat)))
                .unwrap(),
            Err(e) => panic!("unexpected configuration error {e}"),
        };
        if active {
            assert!(s
                .next_log_probs()
                .unwrap_err()
                .to_string()
                .contains("width overflow"));
        } else {
            s.next_log_probs().unwrap();
        }
    }
}

#[test]
fn a_transfer_needs_one_goal_even_if_the_sign_is_unchanged() {
    let m = model();
    let (lexical, address) = compositions(&m);
    for c in [lexical, address] {
        for fault in 0..6 {
            let mut s = c
                .session_with(m.clone(), Policy::Threshold, 64, Some(Box::new(Flat)))
                .unwrap();
            for t in document(&m).into_iter().take(9).chain([id("-")]) {
                s.push(t).unwrap();
            }
            {
                let mut g = s.document().graph_mut();
                let n = g.token_sequence().unwrap()[9];
                let offer = g.types.get(NUMERIC_OFFER).unwrap();
                let e = g.edges(n, offer)[0];
                if fault != 1 {
                    g.remove_edges(n, offer).unwrap();
                }
                match fault {
                    0 => {}
                    1 => g.add_edge(n, offer, e.dst, e.weight).unwrap(),
                    2 => g.add_edge(n, offer, n, e.weight).unwrap(),
                    3 => g.add_edge(n, offer, e.dst, e.weight).unwrap(),
                    4 => g
                        .add_qualified_edge(n, offer, e.dst, e.weight, Some(offer))
                        .unwrap(),
                    _ => {
                        g.add_edge(n, offer, e.dst, e.weight).unwrap();
                        let marker = g.types.get(NUMERIC_CONTINUES).unwrap();
                        g.set_attr(n, marker, Value::Bool(false)).unwrap();
                    }
                }
            }
            let before = s.document().graph().mutation_revision();
            let got = s.next_log_probs();
            if fault == 3 {
                got.unwrap();
            } else {
                assert!(got.unwrap_err().to_string().contains("numeric"));
                assert_eq!(s.document().graph().mutation_revision(), before);
            }
        }
    }
}

#[test]
fn a_recorded_offer_cannot_silently_drop_trailing_mass_or_edge_weight() {
    let m = model();
    let (c, _) = compositions(&m);
    for fault in [0, 1] {
        let mut s = c
            .session_with(m.clone(), Policy::Threshold, 64, Some(Box::new(Flat)))
            .unwrap();
        if fault == 0 {
            s.push_unscored(id("3")).unwrap();
            let mut g = s.document().graph_mut();
            let token = g.token_sequence().unwrap()[0];
            let read = g.declare_dense(NUMERIC_READ, 2).unwrap();
            g.set_dense(token, read, &[0.25, 0.75]).unwrap();
        } else {
            for token in document(&m).into_iter().take(9) {
                s.push(token).unwrap();
            }
            s.next_log_probs().unwrap();
            let mut g = s.document().graph_mut();
            let token = g.token_sequence().unwrap()[8];
            let offer = g.types.get(NUMERIC_OFFER).unwrap();
            let goal = g.edges(token, offer)[0].dst;
            g.remove_edges(token, offer).unwrap();
            g.add_edge(token, offer, goal, 0.5).unwrap();
        }
        let rev = s.document().graph().mutation_revision();
        let err = s.next_log_probs().unwrap_err().to_string();
        assert!(err.contains("numeric"), "{err}");
        assert_eq!(rev, s.document().graph().mutation_revision());
    }
}

#[path = "cases/observation_integrity.rs"]
mod observation_integrity;
