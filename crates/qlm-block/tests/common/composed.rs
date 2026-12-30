//! A composition with every stage of the delivered kind over a small synthetic model: exact memory, a mask term, slots
//! with their rules, open vocabulary and the numeric read. Shared by the tests that run it and those that save it.
use qlm_block::bench_data;
use qlm_block::compose::*;
use qlm_block::spell::SpellParams;
use qlm_block::*;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

/// One Entity per word, created at its first mention: the identity policy these tests declare (C3, S2a).
pub const IDENTITY: qlm_block::compose::IdentityPolicy = qlm_block::compose::IdentityPolicy {
    lexical: 1.0,
    introduced: 1.0,
    introduced_beside: 0.0,
    max_candidates: 1,
    max_assignments: 1,
};

pub const UNK: u32 = 3;
pub const DIGITS: &str = "0123456789";

pub fn model() -> Arc<Model> {
    Arc::new(bench_data::model(bench_data::Sizes::SMALL, false, 21))
}

/// The model vocabulary (V words; a few carry text the numeric read uses).
pub fn vocab(m: &Model) -> Vec<String> {
    let mut w: Vec<String> = (0..m.v).map(|i| format!("x{i}")).collect();
    // the row the spell section configures as unknown ([`UNK`])
    w[UNK as usize] = "<unk>".into();
    for (i, s) in [(10, "question"), (11, ":"), (12, "3"), (13, "4"), (14, "?")] {
        w[i] = s.to_string();
    }
    w
}

pub fn words(m: &Model) -> Vec<String> {
    let mut w = vocab(m);
    w.push("\n".into());
    w
}

pub fn tables(v1: usize) -> ReadTables {
    let mut t = ReadTables {
        context: 2,
        a: 0.1,
        b: 4.0,
        n_classes: 3,
        post_k: 50.0,
        beta: 0.25,
        ..Default::default()
    };
    for k in [vec![-1i64, 2], vec![2, 3], vec![5, 1]] {
        let x = (k[1] + 2) as f64;
        t.n.insert(k.clone(), 3.0 * x);
        t.hit.insert(k.clone(), x);
        t.lam.insert(k.clone(), 0.1 * x);
        t.classes
            .insert((k.clone(), None), BTreeMap::from([(0, 2.0), (2, x)]));
        t.post
            .insert(k, BTreeMap::from([(1, x), ((v1 - 2) as u32, 1.0)]));
    }
    t
}

/// The numeric read: one operation deep, in whole numbers.
fn numeric_read() -> compose::NumericReadConfig {
    let most: qlm_alu::Value = "1000000000".parse().unwrap();
    let mut derive = quantity::DeriveConfig {
        ops: vec![
            qlm_alu::AluOp::Add,
            qlm_alu::AluOp::Sub,
            qlm_alu::AluOp::Mul,
            qlm_alu::AluOp::Div,
        ],
        depth: 1,
        beam: 20,
        max_abs: Some(most.clone()),
        bound_from: 2,
        capabilities: vec![],
        max_expansions: compose::NUMERIC_READ_MAX_EXPANSIONS,
        max_work: 0,
    };
    derive.max_work = compose::numeric_read_max_work(&derive).unwrap();
    compose::NumericReadConfig {
        derive,
        result_bits: 4096,
        work_bits: 65536,
        expression: quantity::Expression {
            max_abs: most,
            max_places: 0,
        },
        min_lam: 0.1,
        post_n: 100.0,
        sign: "-".into(),
        tokens: quantity::NumeralTokens {
            prefixes: vec!["$".into()],
            group_sep: Some(','),
            group_len: 3,
            decimal_sep: Some('.'),
        },
        question: compose::QuestionSpan {
            delimiters: [".", "?", "!", ":", "\n"].map(String::from).to_vec(),
            mark: "?".into(),
        },
        value_key: compose::QuestionKey {
            question_words: 2,
            empty_as_none: false,
        },
        bool_key: compose::QuestionKey {
            question_words: 1,
            empty_as_none: true,
        },
        end_word: "\n".into(),
        max_offered: None,
    }
}

pub fn config(m: &Model) -> ComposeConfig {
    let end = m.end() as u32;
    let mut symbols: Vec<char> = DIGITS.chars().collect();
    symbols.push('?');
    ComposeConfig {
        end,
        unk: Some(UNK),
        stages: vec![
            StageConfig::Exact(ExactMixConfig {
                k_base: 0.7,
                w: 0.3,
                floor: 1e-30,
                prefix: vec![end],
            }),
            StageConfig::Evidence(MaskEvidenceConfig {
                g_new: -1.5,
                g_old: 0.4,
                after_segments: 1,
            }),
            StageConfig::Slots(SlotStageConfig {
                recency: 0.5,
                rho: 0.5,
                carry: true,
                consume: false,
                rules: SlotRulesConfig {
                    max_versions: 4,
                    identity: IDENTITY,
                    topic: true,
                    pronouns: vec![20, 21],
                    label: Some(11),
                    question: Some(14),
                },
            }),
        ],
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
        numeric: Some(numeric_read()),
    }
}

pub fn data(m: &Model) -> ComposeData {
    let v1 = m.v1();
    let toks: Vec<u32> = (0..2000u32).map(|i| (i * 7 + i / 3) % v1 as u32).collect();
    let exact = ExactMemory::build(
        &toks,
        v1,
        ExactConfig {
            order: 3,
            discount: 0.75,
            floor: 0.01,
        },
    )
    .unwrap();
    let digits: Vec<(Vec<u16>, f64)> = ["12", "3", "45", "100"]
        .iter()
        .map(|w| (w.bytes().map(|b| (b - b'0') as u16).collect(), 1.0))
        .collect();
    let w = words(m);
    let gate = CountedGate::from_counts(
        &w[..w.len() - 1],
        [(vec![Some(":"), Some("3"), None, None], 5u64, 4u64)],
        GateParams {
            a: 1.0,
            b: 3.0,
            s: 2.0,
            width: 4,
            coarse_len: 2,
            min_lam: 0.1,
        },
    )
    .unwrap();
    let mut lexicon = QuantityLexicon {
        max_chars: 40,
        sentence_end: [".", "?", "!"].map(String::from).into(),
        question_end: ["?".to_string()].into(),
        frame_labels: ["question".to_string()].into(),
        label_sep: ":".into(),
        frame_window: 200,
        ..Default::default()
    };
    lexicon
        .number_words
        .insert("x30".into(), "2".parse().unwrap());
    ComposeData {
        exact: Some(Arc::new(exact)),
        evidence_mask: Some(Arc::new((0..v1).map(|i| i % 4 == 1).collect())),
        slots: Some(SlotData {
            slots: SlotConfig {
                slot_of: (0..v1 as u32).map(|w| w % 3).collect(),
                value: (0..v1).map(|w| w % 2 == 1 && w + 1 < v1).collect(),
                addressable: (0..v1).map(|w| w % 5 == 2).collect(),
                recency: 0.0,
                rho: 0.0,
                carry: false,
                consume: false,
            },
            tables: Arc::new(tables(v1).resolve().unwrap()),
        }),
        char_ngram: Some(Arc::new(
            CharNgram::count(&digits, 3, DIGITS.len() + 2).unwrap(),
        )),
        words: Some(Arc::new(w)),
        numeric: Some(NumericData {
            address: None,
            lexicon: Arc::new(lexicon),
            end_prior: qlm_block::compose::EndPrior::new(gate.params().a, gate.params().b).unwrap(),
            value_gate: Arc::new(gate),
            boolean: None,
        }),
        scorer: None,
        order: Vec::new(),
    }
}

pub struct Flat;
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
