//! A model with every section at once: each stage, a step, the read policy with its templates, and programs with their
//! address and contracts. Nobody fitted it.
use crate::library::{address, contracts, library};
use qlm_block::{
    compose,
    sections::{self, CompositionStage as St, ReadTemplates},
    *,
};
use serde_json::json;
use std::{collections::BTreeMap, sync::Arc};

/// One Entity per word, created at its first mention.
const IDENTITY: compose::IdentityPolicy = compose::IdentityPolicy {
    lexical: 1.0,
    introduced: 1.0,
    introduced_beside: 0.0,
    max_candidates: 1,
    max_assignments: 1,
};
/// The words of the vocabulary, and the outcomes: those and END.
pub const V: usize = 7;
pub const V1: usize = V + 1;
pub const END: u32 = V as u32;

pub fn words() -> Vec<String> {
    (0..V).map(|i| format!("w{i}")).collect()
}
pub fn model() -> Model {
    let sizes = bench_data::Sizes {
        v: V,
        ..bench_data::Sizes::SMALL
    };
    bench_data::model(sizes, false, 21)
}
fn stream() -> Vec<u32> {
    (0..400u32).map(|i| (i * 7 + i / 3) % V1 as u32).collect()
}

pub fn exact() -> ExactMemory {
    let c = ExactConfig {
        order: 3,
        discount: 0.75,
        floor: 0.01,
    };
    ExactMemory::build(&stream(), V1, c).unwrap()
}

pub fn mask(f: impl Fn(usize) -> bool) -> Vec<bool> {
    (0..V1).map(f).collect()
}

fn tables(reverse: bool) -> ReadTables {
    let mut keys: Vec<Vec<i64>> = vec![vec![-1, 2], vec![2, 3], vec![3, 4], vec![5, 1]];
    if reverse {
        keys.reverse();
    }
    let mut t = ReadTables {
        context: 2,
        a: 0.1,
        b: 4.0,
        n_classes: 3,
        post_k: 50.0,
        beta: 0.25,
        ..Default::default()
    };
    for k in keys.iter() {
        let x = (k[1] + 2) as f64;
        t.n.insert(k.clone(), 3.0 * x);
        t.hit.insert(k.clone(), x);
        if k[0] >= 0 {
            t.lam.insert(k.clone(), 0.1 * x);
        }
        let cond = if k[1] % 2 == 0 { None } else { Some(4) };
        t.classes
            .insert((k.clone(), cond), BTreeMap::from([(0, 2.0), (2, x)]));
        t.post.insert(k.clone(), BTreeMap::from([(1, x), (5, 1.0)]));
    }
    t
}

pub fn slots(reverse: bool) -> SlotSection {
    SlotSection {
        config: SlotConfig {
            slot_of: (0..V1 as u32).map(|w| w % 3).collect(),
            value: mask(|w| w % 2 == 1 && w < V),
            addressable: mask(|w| w == 2 || w == 4),
            recency: 0.5,
            rho: 0.5,
            carry: true,
            consume: false,
        },
        end: END,
        read: SlotRead::Learned(Arc::new(tables(reverse).resolve().unwrap())),
    }
}

fn spell() -> SpellSection {
    let vocab = SpellVocab::new(V1, 1, "abc?".chars().collect(), 3).unwrap();
    let words: Vec<(Vec<u16>, f64)> = ["ab", "cab", "a", "bbc", "ca"]
        .iter()
        .map(|w| {
            (
                w.chars().map(|c| vocab.symbol(c).unwrap() as u16).collect(),
                1.0,
            )
        })
        .collect();
    SpellSection {
        ngram: Arc::new(CharNgram::count(&words, 3, vocab.n_sym()).unwrap()),
        vocab,
        params: SpellParams {
            lam: 0.9,
            half: 1e9,
            beta: 40.0,
            max_len: 6,
        },
        text: "sentences/1".into(),
        max_words: None,
    }
}

pub fn read_templates() -> ReadTemplates {
    let params =
        json!({"theta": "theta", "dense": "w", "word_classes": "classes", "word_vectors": "e"});
    let templates = include_str!("../../fixtures/read_scorer/templates.json");
    ReadTemplates {
        params: serde_json::from_value(params).unwrap(),
        templates: serde_json::from_str(templates).unwrap(),
    }
}

/// A small evidence read placed after the mask terms (one bucket, one fade, a state of two columns).
fn step() -> sections::StepSection {
    use qlm_block::evidence_read::{EvidenceParams, Trust};
    use qlm_block::state_read::StateSpec;
    let (v, d, s) = (V1, 1, 2);
    let seq =
        |n: usize, k: f64| -> Vec<f64> { (0..n).map(|i| k * (i as f64 + 1.0) / 8.0).collect() };
    sections::StepSection {
        name: "read".into(),
        after: sections::StepPlace::Stage(St::MaskTerms),
        reads: Vec::new(),
        from: "prediction/below".into(),
        to: "prediction/read".into(),
        read: sections::StepRead::Evidence(Arc::new(EvidenceParams {
            words: v,
            d,
            vectors: seq(v * d, 1.0),
            bias: seq(v, -0.5),
            rec: seq(1, 0.25),
            rec_word: seq(d, 2.0),
            word_free: seq(v, 0.125),
            count: seq(1, -1.0),
            gate: seq(s, 0.5),
            state_word: seq(s * d, -0.25),
            match1: seq(1, 3.0),
            match1_word: seq(d, 1.5),
            match2: seq(1, -2.0),
            context: seq(d * d, 0.75),
            topic: seq(d * d, -0.375),
            topic_scale: vec![1.5; d],
            fades: vec![0.5],
            scale: 0.1,
            floor: Some(-700.0),
            state_scale: vec![2.0; s],
            edges: vec![],
            window: 4,
            end: END,
            cleared: vec![1],
            trust: vec![
                (qlm_block::state::Mode::Observed, Trust::zero(1)),
                (
                    qlm_block::state::Mode::Statistical,
                    Trust {
                        recency: vec![0.5],
                        ..Trust::zero(1)
                    },
                ),
            ],
            state: StateSpec {
                leading: "block.x".into(),
                groups: vec![],
                scale: vec![],
                single: false,
            },
        })),
    }
}

pub fn parameter(shape: Vec<usize>, data: Vec<f64>) -> sections::Parameter {
    sections::Parameter { shape, data }
}

/// Every section. The tables of the slot memory's read are filled in one order, or in the other.
pub fn all(reverse: bool) -> Sections {
    Sections {
        graph_calls: None,
        clauses: None,
        selected: None,
        occurrences: None,
        steps: vec![step()],
        exact: Some(Arc::new(exact())),
        mixture: Some(Mixture {
            exact: Some(ExactMix::LogLinear {
                k_base: 0.75,
                w: 0.5,
                floor: 1e-30,
            }),
            mask_terms: vec![MaskTerm {
                mask: mask(|w| w == 3 || w == 5),
                g_unseen: -1.77,
                g_seen: 0.119,
                after_end: Some(END),
            }],
        }),
        slots: Some(slots(reverse)),
        spell: Some(spell()),
        numeric: Some(numeric()),
        execution_contracts: Some(contracts()),
        read_policy: Some(ReadPolicySection {
            name: "test/1".into(),
            description: json!({"features": ["op", "op x word"], "dims": 3}),
            params: vec![
                ("theta".into(), parameter(vec![3], vec![0.5, -1.25, 2.0])),
                (
                    "w".into(),
                    parameter(vec![2, 2], vec![1.0, 0.0, -0.5, 0.25]),
                ),
            ],
        }),
        read_templates: Some(read_templates()),
        capabilities: Some(library().0),
        capability_address: Some(address()),
        composition: vec![
            St::ExactMemory,
            St::MaskTerms,
            St::Slots,
            St::Spell,
            St::NumericRead,
        ],
        exact_prefix: vec![END],
        slot_rules: Some(compose::SlotRulesConfig {
            max_versions: 4,
            identity: IDENTITY,
            topic: true,
            pronouns: vec![2, 6],
            label: Some(4),
            question: Some(5),
        }),
    }
}

/// The settings of a numeric read, two operations deep.
pub fn numeric_read() -> compose::NumericReadConfig {
    let most: qlm_alu::Value = "1000000000".parse().unwrap();
    let mut derive = quantity::DeriveConfig {
        ops: vec![qlm_alu::AluOp::Add, qlm_alu::AluOp::Sub],
        depth: 2,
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
        post_n: 8716.0,
        sign: "-".into(),
        tokens: quantity::NumeralTokens {
            prefixes: vec!["$".into()],
            group_sep: Some(','),
            group_len: 3,
            decimal_sep: Some('.'),
        },
        question: compose::QuestionSpan {
            delimiters: [".", "?"].map(String::from).to_vec(),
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

/// A numeric read with counted gates (one key naming a word outside the vocabulary), the
/// Boolean read's comparison and answer table.
fn numeric() -> NumericSection {
    let vocab: Vec<String> = (0..V).map(|i| format!("w{i}")).collect();
    let p = GateParams {
        a: 0.1,
        b: 20.0,
        s: 2.0,
        width: 3,
        coarse_len: 2,
        min_lam: 0.1,
    };
    let entries = vec![
        (vec![Some("w1"), Some("w2"), None], 10, 4),
        (vec![Some("w1"), Some("w2"), Some("is")], 6, 1),
        (vec![Some("w3"), None, Some("w0")], 3, 3),
    ];
    let gate = CountedGate::from_counts(&vocab, entries, p).unwrap();
    let mut lexicon = QuantityLexicon {
        max_chars: 400,
        prefixes: vec!["$".into()],
        sentence_end: [".", "?"].map(String::from).into(),
        question_end: ["?".to_string()].into(),
        not_in_question: ["half".to_string()].into(),
        frame_labels: ["question".to_string()].into(),
        label_sep: ":".into(),
        frame_window: 200,
        ..Default::default()
    };
    lexicon
        .number_words
        .insert("two".into(), "2".parse().unwrap());
    lexicon
        .scale_after
        .insert("%".into(), "1/100".parse().unwrap());
    let table = std::collections::HashMap::from([
        (
            QuestionStatus::Match,
            std::collections::HashMap::from([("yes".to_string(), 9.0), ("no".to_string(), 1.0)]),
        ),
        (
            QuestionStatus::Unknown,
            std::collections::HashMap::from([("no".to_string(), 2.0)]),
        ),
    ]);
    NumericSection {
        config: numeric_read(),
        data: compose::NumericData {
            address: None,
            lexicon: Arc::new(lexicon),
            end_prior: qlm_block::compose::EndPrior::new(gate.params().a, gate.params().b).unwrap(),
            value_gate: Arc::new(gate.clone()),
            boolean: Some(compose::BooleanData {
                gate: Arc::new(gate),
                comparison: Arc::new(
                    Comparison::new(
                        (0..V1 * 2).map(|i| (i as f64 * 0.3).cos()).collect(),
                        2,
                        true,
                        mask(|w| w % 2 == 0),
                        0.4,
                    )
                    .unwrap(),
                ),
                table: Arc::new(AnswerTable::new(table, 0.5).unwrap()),
            }),
        },
    }
}

/// Log-probabilities that differ from position to position.
pub fn lp(pos: usize) -> Vec<f64> {
    let raw: Vec<f64> = (0..V1)
        .map(|j| (0.37 * j as f64 + 0.3 * pos as f64).sin())
        .collect();
    let lz = qlm_block::maths::logsumexp(&raw);
    raw.iter().map(|x| x - lz).collect()
}
