//! Shared helpers of the quantity tests: the fixture (fixtures/quantity.json, from
//! fixtures/quantity.py), the caller's lexicon and configurations, the stand-in backend.

use num_traits::ToPrimitive;
use qlm_alu::{Alu, AluOp, Limits, Value};
use qlm_block::{
    AnswerTable, DeriveConfig, Expression, QuantityLexicon, QuestionStatus, SpellVocab,
    ValueReadConfig,
};
use serde_json::Value as J;
use std::collections::HashMap;

pub fn fixture() -> J {
    serde_json::from_str(include_str!("../fixtures/quantity.json")).unwrap()
}

pub fn alu() -> Alu {
    Alu::new(Limits::bounded(4096, 1 << 16))
}

pub fn f64_of(v: &Value) -> f64 {
    v.as_rational().unwrap().to_f64().unwrap()
}

/// Exact value of a decimal written by the fixture (number words are integers or halves).
pub fn exact(x: f64) -> Value {
    let scaled = (x * 1e6).round() as i64;
    Value::ratio(scaled, 1_000_000).unwrap()
}

pub fn lexicon(f: &J) -> QuantityLexicon {
    let s = |xs: &[&str]| xs.iter().map(|x| x.to_string()).collect();
    QuantityLexicon {
        number_words: (f["numeral_words"].as_object().unwrap().iter())
            .map(|(w, v)| (w.clone(), exact(v.as_f64().unwrap())))
            .collect(),
        max_chars: 40,
        prefixes: vec!["$".into()],
        scale_after: [("%", 100), ("percent", 100)]
            .into_iter()
            .map(|(w, d)| (w.to_string(), Value::ratio(1, d).unwrap()))
            .collect(),
        sentence_end: s(&[".", "?", "!"]),
        question_end: s(&["?"]),
        not_in_question: s(&["half", "double", "twice", "triple"]),
        frame_labels: s(&["question", "q"]),
        label_sep: ":".into(),
        frame_window: 200,
    }
}

pub fn strs(v: &J) -> Vec<String> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap().to_string())
        .collect()
}

pub const OPS: [AluOp; 4] = [AluOp::Add, AluOp::Sub, AluOp::Mul, AluOp::Div];

pub fn config(beam: usize, depth: usize) -> DeriveConfig {
    DeriveConfig {
        ops: OPS.to_vec(),
        depth,
        beam,
        max_abs: Some(Value::int(1_000_000_000)),
        bound_from: 2,
        capabilities: Vec::new(),
        max_expansions: 100_000,
        max_work: 1 << 40,
    }
}

pub fn said() -> Expression {
    Expression {
        max_abs: Value::int(1_000_000_000),
        max_places: 0,
    }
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
    let base = strs(&s["base"]);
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
