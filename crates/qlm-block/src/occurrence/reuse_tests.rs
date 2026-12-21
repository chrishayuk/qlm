use super::*;
use crate::compose::Document;
use crate::lexical::{write_occurrence, FormLimits, LexicalIdentity};
use qlm_wgraph::{Mode, Provenance, StateBudgets};

const UNKNOWN_ID: u32 = 4;
const END: u32 = 5;
const WIDTH: usize = 6;

fn read(paths: &[(Path, f64)]) -> Reuse {
    Reuse {
        version: VERSION,
        text: crate::spell::SENTENCES_1.into(),
        width: WIDTH,
        unknown: Some(UNKNOWN_ID),
        max_tokens: 16,
        rarity_floor: 0.01,
        paths: (paths.iter())
            .map(|&(path, weight)| Weighted { path, weight })
            .collect(),
        rarity: vec![1.0, 2.0, 3.0, 4.0, 0.0, 0.5],
        rows: Rows::of(WIDTH).into(),
    }
}
/// A document of these Tokens, each written and given its form by the engine's own writers.
fn document(ids: &[u32]) -> Document {
    let mut d = Document::new(StateBudgets {
        max_nodes: 64,
        max_edges: 8,
        max_dense_values: 0,
    });
    for &t in ids {
        d.push(t).unwrap();
        if t != UNKNOWN_ID {
            let mut g = d.graph_mut();
            let token = g.current().unwrap();
            let limits = FormLimits::for_document(ids.len());
            write_occurrence(&mut g, token, &LexicalIdentity::entry(t), limits).unwrap();
        }
    }
    d
}
fn base() -> Vec<f64> {
    [0.1, 0.2, 0.05, 0.25, 0.3, 0.1_f64].map(f64::ln).to_vec()
}
fn bits(row: &[f64]) -> Vec<u64> {
    row.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn without_a_known_used_word_the_row_is_untouched() {
    let r = read(&[(Path::Used, 3.0)]);
    for ids in [&[][..], &[UNKNOWN_ID, UNKNOWN_ID], &[END]] {
        let d = document(ids);
        assert_eq!(
            bits(&r.predict(&d.graph(), &base()).unwrap()),
            bits(&base()),
            "{ids:?}"
        );
    }
}

#[test]
fn a_used_word_gains_and_the_rest_keep_their_ratios() {
    let r = read(&[(Path::Used, 1.5)]);
    let row = r.predict(&document(&[2, 1, 2]).graph(), &base()).unwrap();
    // two uses are two witnesses of one path, not two contributions
    let raised = 1.5_f64.exp();
    let z = 1.0 - 0.25 + 0.25 * raised;
    for (i, p) in base().iter().enumerate() {
        let up = if i == 1 || i == 2 { raised } else { 1.0 };
        assert!((row[i].exp() - p.exp() * up / z).abs() < 1e-12, "{i}");
    }
}

#[test]
fn an_unknown_word_is_neither_a_candidate_nor_a_matching_context() {
    let r = read(&[(Path::Link1, 1.0)]);
    let Found {
        candidates: c,
        unresolved,
        ..
    } = r
        .candidates(&document(&[UNKNOWN_ID, 1, UNKNOWN_ID]).graph(), &base())
        .unwrap();
    assert_eq!(c.iter().map(|c| c.word).collect::<Vec<_>>(), [1]);
    assert_eq!(c[0].values, [0.0]);
    assert_eq!(unresolved.len(), 2);
    // the control: a known word in the same places is a matching context
    let Found { candidates: c, .. } = r
        .candidates(&document(&[3, 1, 3]).graph(), &base())
        .unwrap();
    assert_eq!(c[0].values, [1.0]);
}

/// The word is what the edge says: with no edge there is no fall-back to the Token's own word.
#[test]
fn a_token_without_a_form_is_unresolved_whatever_its_word() {
    let mut d = Document::new(StateBudgets {
        max_nodes: 8,
        max_edges: 8,
        max_dense_values: 0,
    });
    d.push(1).unwrap();
    let Found {
        candidates: c,
        unresolved,
        ..
    } = read(&[(Path::Used, 1.0)])
        .candidates(&d.graph(), &base())
        .unwrap();
    assert!(c.is_empty());
    assert_eq!(unresolved.len(), 1);
}

#[test]
fn recency_and_counts_follow_the_document() {
    let r = read(&[
        (Path::SameSentence, 1.0),
        (Path::Gap1, 1.0),
        (Path::Uses2, 1.0),
        (Path::LastWord, 1.0),
        (Path::SentenceStart, 1.0),
    ]);
    let Found { candidates: c, .. } = r
        .candidates(&document(&[0, 1, END, 1, 2]).graph(), &base())
        .unwrap();
    let values: Vec<_> = c
        .iter()
        .map(|c| (c.word, c.witnesses.len(), c.values.clone()))
        .collect();
    assert_eq!(
        values,
        [
            (0, 1, vec![0.0, 1.0, 0.0, 0.0, 0.0]),
            (1, 2, vec![1.0, 0.0, 1.0, 0.0, 0.0]),
            (2, 1, vec![1.0, 0.0, 0.0, 1.0, 0.0]),
        ]
    );
}

#[test]
fn a_word_the_base_rules_out_stays_ruled_out() {
    let mut row = base();
    row[1] = f64::NEG_INFINITY;
    let r = read(&[(Path::BaseLogp, -1.0), (Path::Used, 1.0)]);
    let out = r.predict(&document(&[1, 2]).graph(), &row).unwrap();
    assert_eq!(out[1], f64::NEG_INFINITY);
    assert!(out.iter().all(|x| !x.is_nan()));
}

#[test]
fn limits_and_malformed_policies_are_refused() {
    let r = read(&[(Path::Used, 1.0)]);
    assert_eq!(
        r.predict(&document(&[1; 17]).graph(), &base()),
        Err(ReadError::TokenLimit)
    );
    assert!(r.predict(&document(&[9]).graph(), &base()).is_err());
    assert!(r.predict(&document(&[1]).graph(), &base()[1..]).is_err());
    let good = serde_json::to_value(&r).unwrap();
    let back = Reuse::header(&good).unwrap();
    assert_eq!(back.paths, r.paths);
    let with = |k: &str, v: Value| {
        let mut x = good.clone();
        x[k] = v;
        Reuse::header(&x)
    };
    assert!(with("max_tokens", json!(0)).is_none());
    assert!(with("version", json!(3)).is_none());
    assert!(with("unknown", json!(END)).is_none());
    assert!(with("extra", json!(1)).is_none());
    let path = |w: &str| json!({"path": "used", "weight": w});
    assert!(with("paths", json!([])).is_none());
    assert!(with("paths", json!([path("NaN")])).is_none());
    assert!(
        with("paths", json!([path("1.00")])).is_none(),
        "one spelling"
    );
    assert!(with("paths", json!([path("1.0"), path("2.0")])).is_none());
    assert!(with("rarity_floor", json!("0.0")).is_none());
    let mut rare = r.clone();
    rare.rarity[0] = 5.0;
    assert!(rare.check(WIDTH).is_err(), "rarer than the floor");
    let mut short = r.clone();
    short.rarity.pop();
    assert!(short.check(WIDTH).is_err());
}

/// What makes detaching one word a controlled edit: another candidate's values see only its own uses, the base, and
/// the pending position. The words before the pending position are the one exception, as context.
#[test]
fn a_candidates_values_do_not_depend_on_which_other_words_are_candidates() {
    let paths: Vec<_> = Path::ALL.iter().map(|&p| (p, 1.0)).collect();
    let r = read(&paths);
    let of = |ids: &[u32], word: u32| {
        let Found { candidates: c, .. } = r.candidates(&document(ids).graph(), &base()).unwrap();
        let c = c.into_iter().find(|c| c.word == word).unwrap();
        (c.witnesses.len(), c.values)
    };
    // 3 is resolved, then unresolved in the same place; the last three words are 0, 1, 2
    let with = of(&[3, 0, END, 3, 1, 2, 1, 0, 1, 2], 1);
    let without = of(&[UNKNOWN_ID, 0, END, UNKNOWN_ID, 1, 2, 1, 0, 1, 2], 1);
    assert_eq!(with, without);
    // the exception: the detached word stands among the last three
    let with = of(&[3, 1, 0, 3], 1);
    let without = of(&[UNKNOWN_ID, 1, 0, UNKNOWN_ID], 1);
    assert_ne!(with, without);
}

#[test]
fn a_link_in_this_sentence_is_told_apart_from_one_in_an_earlier_sentence() {
    let r = read(&[
        (Path::Link1, 1.0),
        (Path::Link1SameSentence, 1.0),
        (Path::Link2SameSentence, 1.0),
    ]);
    let of = |ids: &[u32]| {
        let Found { candidates: c, .. } = r.candidates(&document(ids).graph(), &base()).unwrap();
        c.into_iter().find(|c| c.word == 2).unwrap().values
    };
    assert_eq!(of(&[3, 1, 2, 0, 3, 1]), [1.0, 1.0, 1.0]);
    assert_eq!(of(&[3, 1, 2, END, 0, 3, 1]), [1.0, 0.0, 0.0]);
    assert_eq!(of(&[0, 1, 2, 3, 1]), [1.0, 1.0, 0.0]);
}

/// The model's own repeat is no second sighting, in count, recency or link; its first mention is a use; and an observed
/// repeat still counts. The Token keeps its form.
#[test]
fn a_generated_repeat_adds_no_evidence() {
    let r = read(&[
        (Path::Uses2, 1.0),
        (Path::Gap1, 1.0),
        (Path::Link1, 1.0),
        (Path::LastWord, 1.0),
    ]);
    // "0 1 END 2 0 1 0": the last four written by `mode`
    let of = |mode| {
        let d = document(&[0, 1, END, 2, 0, 1, 0]);
        let order = d.graph().token_sequence().unwrap();
        for &n in &order[3..] {
            let by = Provenance {
                mode,
                by: None,
                op: "test".into(),
            };
            d.graph_mut().set_provenance(n, by).unwrap();
        }
        let found = r.candidates(&d.graph(), &base()).unwrap();
        let values = found
            .candidates
            .iter()
            .map(|c| (c.word, c.witnesses.len(), c.values.clone()));
        (values.collect::<Vec<_>>(), found.dependent == order[4..])
    };
    let (said, dependent) = of(Mode::Observed);
    assert!(!dependent);
    assert_eq!(said[0], (0, 3, vec![0.0, 0.0, 0.0, 1.0]));
    assert_eq!(said[1], (1, 2, vec![1.0, 0.0, 1.0, 0.0]));
    let (own, dependent) = of(Mode::Statistical);
    assert!(dependent);
    assert_eq!(own[0], (0, 1, vec![0.0, 1.0, 0.0, 1.0]));
    assert_eq!(own[1], (1, 1, vec![0.0, 1.0, 1.0, 0.0]));
    assert_eq!(own[2], (2, 1, vec![0.0, 0.0, 0.0, 0.0]));
}
