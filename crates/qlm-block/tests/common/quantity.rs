//! Shared helpers of the quantity tests: the fixture (fixtures/quantity.json, from
//! fixtures/quantity.py), the caller's lexicon and configurations, the stand-in backend.

use num_traits::ToPrimitive;
use qlm_alu::{Alu, AluOp, Limits, Value};
use qlm_block::{DeriveConfig, Expression, QuantityLexicon};
use serde_json::Value as J;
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
