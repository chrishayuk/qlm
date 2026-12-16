//! Open symbols (opt-in): a character outside the spelling alphabet keeps its identity at encoding, as a reserved
//! id past the extended vocabulary, while prediction reads it as the fallback symbol.
//! - the vocabulary: reserved ids, the prediction id, round trips, and nothing changed without the option;
//! - the text layer: text with symbols outside the alphabet round-trips;
//! - the composed session: a reserved id scores and predicts exactly as its fallback, and the word's Token keeps
//!   the characters as written; refusals; the configuration's JSON form.

use qlm_block::bench_data;
use qlm_block::compose::*;
use qlm_block::spell::{SpellParams, TextLayer};
use qlm_block::*;
use std::sync::Arc;

const UNK: u32 = 3;

fn model() -> Arc<Model> {
    Arc::new(bench_data::model(bench_data::Sizes::SMALL, false, 21))
}

fn ngram() -> CharNgram {
    let words: Vec<(Vec<u16>, f64)> = ["ab", "abc", "ba", "cab", "bb"]
        .iter()
        .map(|w| (w.bytes().map(|b| (b - b'a') as u16).collect(), 1.0))
        .collect();
    CharNgram::count(&words, 3, 5).unwrap()
}

fn spell_cfg(open_symbols: bool) -> SpellStageConfig {
    SpellStageConfig {
        symbols: vec!['a', 'b', 'c', '?'],
        fallback: 3,
        params: SpellParams {
            lam: 0.9,
            half: 1e9,
            beta: 5.0,
            max_len: 6,
        },
        max_words: None,
        open_symbols,
    }
}

fn composition(m: &Model, open_symbols: bool) -> Composition {
    let cfg = ComposeConfig {
        end: m.end() as u32,
        unk: UNK,
        stages: vec![],
        spell: Some(spell_cfg(open_symbols)),
        top: vec![],
    };
    let data = ComposeData {
        char_ngram: Some(Arc::new(ngram())),
        ..Default::default()
    };
    Composition::new(cfg, data, m.v1()).unwrap()
}

fn vocab(open: bool) -> SpellVocab {
    let v = SpellVocab::new(10, UNK, "abc?".chars().collect(), 3).unwrap();
    match open {
        true => v.with_open_symbols().unwrap(),
        false => v,
    }
}

#[test]
fn reserved_ids_keep_the_character_and_predict_the_fallback() {
    let (closed, open) = (vocab(false), vocab(true));
    let c = |v: &SpellVocab, k: u32| v.first_char_id() + k;
    // without the option a character outside the alphabet is the fallback, as always
    assert_eq!(
        closed.spell("a+b"),
        [10, c(&closed, 0), c(&closed, 3), c(&closed, 1), 11]
    );
    assert_eq!(closed.spelled_words(&closed.spell("a+b")), ["a?b"]);
    assert!(
        !closed.holds(closed.len() as u32) && closed.literal(closed.len() as u32 + 43).is_none()
    );
    // with it, '+' keeps a reserved id past the extended vocabulary
    let plus = open.len() as u32 + '+' as u32;
    assert_eq!(open.spell("a+b"), [10, c(&open, 0), plus, c(&open, 1), 11]);
    assert_eq!(open.literal(plus), Some('+'));
    assert_eq!(open.char_of(plus), Some('+'));
    assert_eq!(open.predicted(plus), c(&open, 3));
    assert!(open.holds(plus));
    assert_eq!(open.spelled_words(&open.spell("a+b")), ["a+b"]);
    assert_eq!(open.spelled_words(&open.spell("x²=ü")), ["x²=ü"]);
    // characters of the alphabet, the fallback's own included, and ids below the size are unchanged
    for w in ["abc", "a?c", "cab"] {
        assert_eq!(open.spell(w), closed.spell(w), "{w}");
    }
    for id in 0..open.len() as u32 {
        assert_eq!(open.predicted(id), id);
        assert_eq!(open.literal(id), None);
    }
    assert_eq!(open.len(), closed.len());
}

#[test]
fn the_text_layer_round_trips_symbols_outside_the_alphabet() {
    let words: Vec<String> = ["<unk>", "a", "."].iter().map(|s| s.to_string()).collect();
    let sv = |open: bool| {
        let v = SpellVocab::new(4, 0, "abc?".chars().collect(), 3).unwrap();
        if open {
            v.with_open_symbols().unwrap()
        } else {
            v
        }
    };
    let text = "a + b = c";
    let closed = TextLayer::open(words.clone(), sv(false), "sentences/1").unwrap();
    let open = TextLayer::open(words, sv(true), "sentences/1").unwrap();
    assert_eq!(
        closed.decode(&closed.encode(text).unwrap()).unwrap(),
        "a ? b ? c"
    );
    let ids = open.encode(text).unwrap();
    assert_eq!(open.decode(&ids).unwrap(), text);
    // the same ids, where the alphabet holds the character
    let (a, b) = (
        closed.encode("a b c").unwrap(),
        open.encode("a b c").unwrap(),
    );
    assert_eq!(a, b);
}

#[test]
fn a_reserved_id_scores_as_its_fallback_and_the_token_keeps_the_character() {
    let m = model();
    let (open, closed) = (composition(&m, true), composition(&m, false));
    let v = open.vocab().unwrap().clone();
    let mut s = open.session(m.clone(), Policy::Threshold, 100).unwrap();
    let mut r = closed.session(m.clone(), Policy::Threshold, 100).unwrap();
    let mut ids = vec![5u32];
    ids.extend(v.spell("c+b"));
    ids.push(7);
    ids.extend(v.spell("c+b"));
    ids.extend(v.spell("ab"));
    let bits = |x: &[f64]| x.iter().map(|y| y.to_bits()).collect::<Vec<_>>();
    for &t in &ids {
        let (got, want) = (s.next_log_probs().unwrap(), r.next_log_probs().unwrap());
        assert_eq!(bits(&got), bits(&want), "before id {t}");
        let (x, y) = (s.push(t).unwrap(), r.push(v.predicted(t)).unwrap());
        assert_eq!(x.to_bits(), y.to_bits(), "id {t}");
    }
    // prediction remembers the fallback in both
    assert_eq!(s.remembered(), r.remembered());
    assert_eq!(s.remembered()[0], ("c?b".to_string(), 2));
    // the open session's Tokens keep the characters as written, only where one is outside the alphabet
    let lit = |s: &ComposedSession<Arc<Model>>| {
        let g = s.document().graph();
        let t = g.types.get(&spell_literal(3));
        (g.token_nodes().iter())
            .filter_map(|&n| t.and_then(|t| g.dense(n, t)))
            .map(|r| {
                r.iter()
                    .map(|&c| char::from_u32(c as u32).unwrap())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(lit(&s), ["c+b", "c+b"]);
    assert!(lit(&r).is_empty());
    assert!((s.document().graph().types.get(&spell_literal(2))).is_none());
}

#[test]
fn reserved_ids_are_refused_without_the_option_and_outside_a_word() {
    let m = model();
    let (open, closed) = (composition(&m, true), composition(&m, false));
    let plus = open.vocab().unwrap().len() as u32 + '+' as u32;
    let mut r = closed.session(m.clone(), Policy::Threshold, 100).unwrap();
    assert!(r.push(plus).is_err());
    let mut s = open.session(m.clone(), Policy::Threshold, 100).unwrap();
    // outside a spelled word a character id is refused, a reserved one too
    assert!(s.push(plus).is_err());
    assert!(s.push_unscored(plus).is_err());
    assert_eq!(s.pushed(), 0);
}

#[test]
fn the_option_is_in_the_configuration_only_when_on() {
    let m = model();
    let (open, closed) = (composition(&m, true), composition(&m, false));
    let (jo, jc) = (open.config().to_json(), closed.config().to_json());
    assert_eq!(jo["spell"]["open_symbols"], serde_json::json!(true));
    assert!(jc["spell"].get("open_symbols").is_none());
    assert_eq!(ComposeConfig::from_json(&jo).unwrap(), *open.config());
    assert_eq!(ComposeConfig::from_json(&jc).unwrap(), *closed.config());
    let mut bad = jc.clone();
    bad["spell"]["open_symbols"] = serde_json::json!("yes");
    assert!(ComposeConfig::from_json(&bad).is_err());
    // a different content id for the step: its meaning differs
    let id = |c: &Composition| {
        let v = c.vocab().unwrap().clone();
        let s = SpellStep::new(v, Arc::new(ngram()), spell_cfg(false).params, None).unwrap();
        qlm_block::cycle::Operator::content(&s)
    };
    assert_ne!(id(&open), id(&closed));
}
