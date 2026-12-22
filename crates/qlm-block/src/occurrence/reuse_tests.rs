use super::*;
use crate::compose::form_edit::link_form;
use crate::compose::Document;
use crate::lexical::{write_occurrence, FormLimits, LexicalIdentity};
use qlm_wgraph::StateBudgets;

const UNKNOWN_ID: u32 = 4;
const END: u32 = 5;
const WIDTH: usize = 6;

/// A read whose gate keeps the base's own odds of reuse.
fn read(paths: &[(Path, f64)]) -> Reuse {
    gated(&[(Input::NativeOdds, 1.0)], paths)
}
fn weighted<T: Copy>(types: &[(T, f64)]) -> Vec<Weighted<T>> {
    let one = |&(evidence, weight): &(T, f64)| Weighted {
        evidence,
        scale: 1.0,
        weight,
    };
    types.iter().map(one).collect()
}
fn gated(gate: &[(Input, f64)], paths: &[(Path, f64)]) -> Reuse {
    Reuse {
        version: VERSION,
        text: crate::spell::SENTENCES_1.into(),
        width: WIDTH,
        unknown: Some(UNKNOWN_ID),
        max_tokens: 16,
        rarity_floor: 0.01,
        gate: weighted(gate),
        fitted_words: 2,
        paths: weighted(paths),
        run_limit: None,
        rarity: vec![1.0, 2.0, 3.0, 4.0, 0.0, 0.5],
        rows: crate::lexical::closed_rows((0..END).map(|t| t.to_string()).collect()),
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
            let limits = FormLimits::for_document(ids.len(), 16);
            write_occurrence(
                &mut g,
                token,
                &if t == END {
                    LexicalIdentity::end()
                } else {
                    LexicalIdentity::word(&t.to_string())
                },
                limits,
            )
            .unwrap();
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
    let r = gated(&[(Input::Constant, 3.0)], &[(Path::Rarity, 3.0)]);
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
fn the_gate_shares_what_end_and_the_unknown_row_leave() {
    let r = gated(&[(Input::Constant, 1.5)], &[(Path::Uses2, 1.0)]);
    let row = r.predict(&document(&[2, 1, 2]).graph(), &base()).unwrap();
    let p: Vec<f64> = row.iter().map(|x| x.exp()).collect();
    for kept in [UNKNOWN_ID as usize, END as usize] {
        assert_eq!(row[kept].to_bits(), base()[kept].to_bits());
    }
    assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    let used = 0.6 / (1.0 + (-1.5_f64).exp());
    assert!((p[1] + p[2] - used).abs() < 1e-12);
    // two uses are two witnesses of one path, not two contributions
    assert!((p[2] / p[1] - 0.05 / 0.2 * 1.0_f64.exp()).abs() < 1e-12);
    // new words keep the base's proportions
    assert!((p[3] / p[0] - 2.5).abs() < 1e-12);
}

#[test]
fn an_unknown_word_is_no_candidate_and_is_reported() {
    let d = document(&[UNKNOWN_ID, 1, UNKNOWN_ID]);
    let found = read(&[(Path::Uses2, 1.0)])
        .read(&d.graph(), &base())
        .unwrap();
    assert_eq!(found.candidates.len(), 1);
    assert_eq!(found.candidates[0].word, 1);
    assert_eq!(found.unresolved.len(), 2);
}

/// Renaming the words changes no input of the gate when the base gives them the same probability.
#[test]
fn the_gate_sees_the_position_and_no_word() {
    let every: Vec<_> = Input::ALL.iter().map(|&i| (i, 1.0)).collect();
    let mut r = gated(&every, &[(Path::Rarity, 1.0)]);
    r.run_limit = Some(16);
    let flat = [1.0_f64 / 6.0; 6].map(f64::ln);
    let gate = |ids: &[u32]| {
        let found = r.read(&document(ids).graph(), &flat).unwrap();
        found.gate.unwrap()
    };
    assert_eq!(gate(&[0, 1, END, 1]), gate(&[3, 2, END, 2]));
    let words = 2.0_f64.ln_1p();
    assert_eq!(gate(&[0, 1, END]), [1.0, 0.0, 0.0, words, 0.0, 1.0, 0.0]);
    assert_eq!(gate(&[0, 1, END, 1])[5], 0.0);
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
    let found = read(&[(Path::Rarity, 1.0)])
        .read(&d.graph(), &base())
        .unwrap();
    assert!(found.candidates.is_empty() && found.gate.is_none());
    assert_eq!(found.unresolved.len(), 1);
}

#[test]
fn recency_and_counts_follow_the_document() {
    let r = read(&[
        (Path::SameSentence, 1.0),
        (Path::Gap1, 1.0),
        (Path::Uses2, 1.0),
        (Path::LastWord, 1.0),
    ]);
    let found = r
        .read(&document(&[0, 1, END, 1, 2]).graph(), &base())
        .unwrap();
    let values: Vec<_> = (found.candidates)
        .iter()
        .map(|c| (c.word, c.witnesses.len(), c.values.clone()))
        .collect();
    assert_eq!(
        values,
        [
            (0, 1, vec![0.0, 1.0, 0.0, 0.0]),
            (1, 2, vec![1.0, 0.0, 1.0, 0.0]),
            (2, 1, vec![1.0, 0.0, 0.0, 1.0]),
        ]
    );
}

#[test]
fn a_word_the_base_rules_out_stays_ruled_out() {
    let mut row = base();
    row[1] = f64::NEG_INFINITY;
    let r = read(&[(Path::BaseLogp, -1.0), (Path::Rarity, 1.0)]);
    let out = r.predict(&document(&[1, 2]).graph(), &row).unwrap();
    assert_eq!(out[1], f64::NEG_INFINITY);
    assert!(out.iter().all(|x| !x.is_nan()));
}

#[test]
fn limits_and_malformed_policies_are_refused() {
    let r = read(&[(Path::Rarity, 1.0)]);
    assert_eq!(
        r.predict(&document(&[1; 17]).graph(), &base()),
        Err(ReadError::TokenLimit)
    );
    assert!(r.predict(&document(&[9]).graph(), &base()).is_err());
    assert!(r.predict(&document(&[1]).graph(), &base()[1..]).is_err());
    let good = serde_json::to_value(&r).unwrap();
    let back = Reuse::header(&good).unwrap();
    assert_eq!((back.paths, back.gate), (r.paths.clone(), r.gate.clone()));
    let with = |k: &str, v: Value| {
        let mut x = good.clone();
        x[k] = v;
        Reuse::header(&x)
    };
    assert!(with("max_tokens", json!(0)).is_none());
    assert!(with("version", json!(2)).is_none());
    assert!(with("unknown", json!(END)).is_none());
    assert!(with("extra", json!(1)).is_none());
    let path = |w: &str| json!({"evidence": "rarity", "scale": "1.0", "weight": w});
    assert!(with("paths", json!([])).is_none());
    assert!(with("gate", json!([])).is_none());
    assert!(
        with("gate", json!([path("1.0")])).is_none(),
        "no gate input"
    );
    assert!(with("paths", json!([path("NaN")])).is_none());
    assert!(
        with("paths", json!([path("1.00")])).is_none(),
        "one spelling"
    );
    assert!(with("paths", json!([path("1.0"), path("2.0")])).is_none());
    assert!(with("rarity_floor", json!("0.0")).is_none());
    let unscaled = json!([{"evidence": "rarity", "scale": "0.0", "weight": "1.0"}]);
    assert!(with("paths", unscaled).is_none());
    let mut rare = r.clone();
    rare.rarity[0] = 5.0;
    assert!(rare.check(WIDTH).is_err(), "rarer than the floor");
    let mut short = r.clone();
    short.rarity.pop();
    assert!(short.check(WIDTH).is_err());
}

/// What makes detaching one word a controlled edit: another candidate's values see only its own uses, the base, and
/// the pending position.
#[test]
fn a_candidates_values_do_not_depend_on_which_other_words_are_candidates() {
    let paths: Vec<_> = Path::ALL.iter().map(|&p| (p, 1.0)).collect();
    let r = read(&paths);
    let of = |ids: &[u32], word: u32| {
        let found = r.read(&document(ids).graph(), &base()).unwrap();
        let c = found.candidates.into_iter().find(|c| c.word == word);
        c.map(|c| (c.witnesses.len(), c.values)).unwrap()
    };
    // 3 is resolved, then unresolved in the same places
    let with = of(&[3, 0, END, 3, 1, 2, 1, 0, 3], 1);
    let without = of(&[UNKNOWN_ID, 0, END, UNKNOWN_ID, 1, 2, 1, 0, UNKNOWN_ID], 1);
    assert_eq!(with, without);
}

/// The numbers are written from the design before any run: reused and new share M = 0.6, the odds are
/// 0.5 + ln(reused / new) under the base, and a new word gets its share of the base's mass over new words.
#[test]
fn detaching_the_only_use_of_a_word_makes_it_new_and_one_of_two_changes_only_its_evidence() {
    let r = gated(
        &[(Input::Constant, 0.5), (Input::NativeOdds, 1.0)],
        &[(Path::Uses2, 1.0)],
    );
    let p = |d: &Document| -> Vec<f64> {
        let row = r.predict(&d.graph(), &base()).unwrap();
        row.iter().map(|x| x.exp()).collect()
    };
    let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} {b}");
    let used = |mass: f64| {
        let odds = 0.5_f64.exp() * mass / (0.6 - mass);
        0.6 * odds / (1.0 + odds)
    };
    let d = document(&[1, 2]);
    let only = d.graph().token_sequence().unwrap()[0];
    let before = p(&d);
    close(before[1], used(0.25) * 0.2 / 0.25);
    link_form(&mut d.graph_mut(), only, false).unwrap();
    let after = p(&d);
    close(after[1], (0.6 - used(0.05)) * 0.2 / 0.55);
    close(after[2], used(0.05));
    link_form(&mut d.graph_mut(), only, true).unwrap();
    assert_eq!(bits(&before), bits(&p(&d)), "undone");

    let d = document(&[1, 2, 1]);
    let first = d.graph().token_sequence().unwrap()[0];
    let e = 1.0_f64.exp();
    let before = p(&d);
    close(before[1], used(0.25) * 0.2 * e / (0.2 * e + 0.05));
    link_form(&mut d.graph_mut(), first, false).unwrap();
    let after = p(&d);
    close(after[1], used(0.25) * 0.2 / 0.25);
    close(after[0], before[0]);
}

#[test]
fn the_bases_own_odds_and_no_evidence_give_the_base_back() {
    let r = read(&[(Path::Rarity, 0.0)]);
    let row = r.predict(&document(&[1, 2]).graph(), &base()).unwrap();
    for (a, b) in row.iter().zip(base()) {
        assert!((a - b).abs() < 1e-14);
    }
}

#[test]
fn a_spelled_word_is_reported_and_is_no_candidate() {
    let mut d = document(&[1]);
    d.push(UNKNOWN_ID).unwrap();
    let mut g = d.graph_mut();
    let token = g.current().unwrap();
    let surface = LexicalIdentity::word("zorbin");
    write_occurrence(&mut g, token, &surface, FormLimits::for_document(2, 16)).unwrap();
    drop(g);
    let found = read(&[(Path::Rarity, 1.0)])
        .read(&d.graph(), &base())
        .unwrap();
    assert_eq!(found.candidates.len(), 1);
    assert_eq!(found.unresolved, [token]);
}

#[test]
fn a_scale_divides_its_value_and_more_words_than_were_fitted_are_reported() {
    let mut r = read(&[(Path::Rarity, 1.0)]);
    r.paths[0].scale = 4.0;
    let of = |ids: &[u32]| r.evidence(&document(ids).graph(), &base()).unwrap().1;
    let e = of(&[1, 2]);
    assert_eq!(e["candidates"][0]["terms"]["rarity"], json!(0.5));
    assert_eq!(e["gate"]["beyond_fit"], json!(false));
    assert_eq!(of(&[0, 1, 2])["gate"]["beyond_fit"], json!(true));
}

/// A read of the four copy-run values and the longest run, traced back over at most `limit` Tokens.
fn runs(limit: usize) -> Reuse {
    let mut r = gated(
        &[(Input::NativeOdds, 1.0), (Input::LongestRun, 0.0)],
        &[
            (Path::CopyRun, 0.0),
            (Path::RunCrossesEnd, 0.0),
            (Path::CopyRunShifted, 0.0),
            (Path::RunCrossesEndShifted, 0.0),
        ],
    );
    r.run_limit = Some(limit);
    r
}
fn by_word(r: &Reuse, ids: &[u32]) -> BTreeMap<u32, (Vec<f64>, Run)> {
    let d = document(ids);
    let found = r.read(&d.graph(), &base()).unwrap();
    (found.candidates.into_iter())
        .map(|c| (c.word, (c.values, c.run)))
        .collect()
}

#[test]
fn a_copy_run_is_the_stretch_before_a_witness_that_equals_the_stretch_before_the_pending_position()
{
    let r = runs(16);
    // "0 1 . 0 _": the Token before 1 equals the last Token, so 1 continues a copy of one Token; 0 continues none
    let c = by_word(&r, &[0, 1, END, 0]);
    assert_eq!((c[&1].1.length, c[&1].1.crosses_end), (1, false));
    assert_eq!(c[&1].0[0], 2f64.ln());
    assert_eq!((c[&0].1, c[&0].0[0]), (Run::default(), 0.0));
    let d = document(&[0, 1, END, 0]);
    let order = d.graph().token_sequence().unwrap();
    assert_eq!(c[&1].1.witness, Some(order[1]));
    // "0 . 1 0 . _": the stretch before 1 is "0 ." and so is the stretch before the pending position, across an end
    let c = by_word(&r, &[0, END, 1, 0, END]);
    assert_eq!((c[&1].1.length, c[&1].1.crosses_end), (2, true));
    assert_eq!(c[&1].0[1], 1.0);
    // the caller's budget bounds the trace-back
    let c = by_word(&runs(1), &[0, END, 1, 0, END]);
    assert_eq!((c[&1].1.length, c[&1].1.crosses_end), (1, true));
}

#[test]
fn a_token_whose_word_is_not_known_continues_no_copy() {
    let c = by_word(&runs(16), &[UNKNOWN_ID, 1, UNKNOWN_ID]);
    assert_eq!(c[&1].1, Run::default());
}

#[test]
fn the_gate_sees_the_longest_run_and_the_control_takes_the_next_forms_run() {
    let r = runs(16);
    let d = document(&[0, 1, END, 0]);
    let found = r.read(&d.graph(), &base()).unwrap();
    assert_eq!(found.gate.as_ref().unwrap()[1], 2f64.ln());
    // two forms: each takes the other's run
    let c = by_word(&r, &[0, 1, END, 0]);
    assert_eq!((c[&0].0[2], c[&1].0[2]), (c[&1].0[0], c[&0].0[0]));
    assert_eq!((c[&0].0[3], c[&1].0[3]), (c[&1].0[1], c[&0].0[1]));
}

#[test]
fn the_runs_need_a_caller_budget_and_only_where_they_are_read() {
    let mut r = runs(16);
    assert!(r.check(WIDTH).is_ok());
    r.run_limit = None;
    assert!(r.check(WIDTH).is_err());
    r.run_limit = Some(0);
    assert!(r.check(WIDTH).is_err());
    let mut plain = read(&[(Path::SameSentence, 1.0)]);
    assert!(plain.check(WIDTH).is_ok());
    plain.run_limit = Some(16);
    assert!(plain.check(WIDTH).is_err());
    // a policy without runs is spelled as before, and holds no more per Token
    let v = serde_json::to_value(read(&[(Path::SameSentence, 1.0)])).unwrap();
    assert!(v.get("run_limit").is_none());
    // the sequence, the witnesses' places and a run per form are held beside the path values, only when read
    assert_eq!(
        runs(16).held_per_token(),
        (PER_TOKEN + 4 + RUN_PER_TOKEN) as u64
    );
    assert_eq!(plain.held_per_token(), (PER_TOKEN + 1) as u64);
    // the trace-back is declared work: at most run_limit comparisons per witness, one witness per Token
    let (a, b) = (runs(4), runs(8));
    assert_eq!(b.work() - a.work(), (16 * (8 - 4)) as u64);
    let mut capped = runs(64);
    capped.run_limit = Some(64);
    assert_eq!(capped.work() - runs(16).work(), 0);
}
