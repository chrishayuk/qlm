use super::*;
use crate::compose::form_edit::link_form;
use crate::compose::Document;
use crate::lexical::{write_occurrence, FormLimits, LexicalIdentity};
use crate::saved::content::settings::taken;
use crate::state::StateBudgets;

pub(super) const UNKNOWN_ID: u32 = 4;
pub(super) const END: u32 = 5;
pub(super) const WIDTH: usize = 6;

/// A read whose gate keeps the base's own odds of reuse.
pub(super) fn read(paths: &[(Path, f64)]) -> Reuse {
    gated(&[(Input::NativeOdds, 1.0)], paths)
}
pub(super) fn weighted<T: Copy>(types: &[(T, f64)]) -> Vec<Weighted<T>> {
    let one = |&(evidence, weight): &(T, f64)| Weighted {
        evidence,
        scale: 1.0,
        weight,
    };
    types.iter().map(one).collect()
}
pub(super) fn gated(gate: &[(Input, f64)], paths: &[(Path, f64)]) -> Reuse {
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
        declared: None,
        rarity: vec![1.0, 2.0, 3.0, 4.0, 0.0, 0.5],
        rows: crate::lexical::closed_rows((0..END).map(|t| t.to_string()).collect()),
    }
}
/// A document of these Tokens, each written and given its form by the engine's own writers.
pub(super) fn document(ids: &[u32]) -> Document {
    let mut d = Document::new(StateBudgets {
        max_nodes: 64,
        max_edges: 20,
        max_dense_values: 0,
    });
    // sentences as a session writes them: END closes one and the next begins at once
    d.begin_sentence().unwrap();
    for &t in ids {
        d.push(t).unwrap();
        if t == END {
            d.begin_sentence().unwrap();
        }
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
    if ids.len() <= 16 && ids.iter().all(|&t| t < WIDTH as u32) {
        prepare(&mut d.graph_mut());
    }
    d
}
pub(super) fn prepare(g: &mut Graph) {
    g.prepare_runs(
        crate::lexical::FORM,
        crate::state::runs::Demand {
            width: WIDTH,
            input_width: WIDTH,
            limit: 16,
            depth: 16,
        },
    )
    .unwrap();
}
pub(super) fn base() -> Vec<f64> {
    [0.1, 0.2, 0.05, 0.25, 0.3, 0.1_f64].map(f64::ln).to_vec()
}
pub(super) fn bits(row: &[f64]) -> Vec<u64> {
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
        max_edges: 20,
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
    let sound = |v: &Value| taken::<Reuse>(v).ok().filter(|r| r.check_policy().is_ok());
    let back = sound(&good).unwrap();
    assert_eq!((back.paths, back.gate), (r.paths.clone(), r.gate.clone()));
    let with = |k: &str, v: Value| {
        let mut x = good.clone();
        x[k] = v;
        sound(&x)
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
    // not the runs: a control reads its neighbour's on purpose, and no policy reads them without a limit
    let independent = Path::ALL.iter().filter(|p| !p.needs_runs());
    let paths: Vec<_> = independent.map(|&p| (p, 1.0)).collect();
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
    prepare(&mut d.graph_mut());
    let after = p(&d);
    close(after[1], (0.6 - used(0.05)) * 0.2 / 0.55);
    close(after[2], used(0.05));
    link_form(&mut d.graph_mut(), only, true).unwrap();
    prepare(&mut d.graph_mut());
    assert_eq!(bits(&before), bits(&p(&d)), "undone");

    let d = document(&[1, 2, 1]);
    let first = d.graph().token_sequence().unwrap()[0];
    let e = 1.0_f64.exp();
    let before = p(&d);
    close(before[1], used(0.25) * 0.2 * e / (0.2 * e + 0.05));
    link_form(&mut d.graph_mut(), first, false).unwrap();
    prepare(&mut d.graph_mut());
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

#[test]
fn detached_end_preserves_structure_but_breaks_a_form_match() {
    let d = document(&[END, 0, 1, END, 0]);
    let order = d.graph().token_sequence().unwrap();
    let inspect = |g: &Graph, depth| {
        let row = sequence(g, WIDTH, 16).unwrap().runs(depth).unwrap();
        assert_eq!(row.revision(), g.mutation_revision());
        assert_eq!(row.provenance(2), g.provenance(order[2]));
        assert_eq!(row.at(order.len()), None);
        let (token, span) = row.at(2).unwrap();
        assert_eq!(token, order[2]);
        span
    };
    let before = inspect(&d.graph(), 2);
    assert_eq!((before.length, before.forms), (2, 2));
    assert!(before.crosses_end());
    assert!(!inspect(&d.graph(), 1).crosses_end());
    link_form(&mut d.graph_mut(), order[0], false).unwrap();
    prepare(&mut d.graph_mut());
    let detached = inspect(&d.graph(), 2);
    assert_eq!((detached.length, detached.forms), (2, 1));
    assert!(detached.crosses_end());
    link_form(&mut d.graph_mut(), order[0], true).unwrap();
    prepare(&mut d.graph_mut());
    assert_eq!(inspect(&d.graph(), 2), before);
}

#[test]
fn each_follower_survives_pooling_and_the_longer_witness_can_be_removed_and_replayed() {
    let ids = [0, 1, 2, END, 1, 2, 0, 1];
    let d = document(&ids);
    let order = d.graph().token_sequence().unwrap();
    let mut r = runs(8);
    r.paths[0].weight = 1.0;
    let score = |g: &Graph| {
        let reading = r.read(g, &base()).unwrap();
        let c = reading.candidates.iter().find(|c| c.word == 2).unwrap();
        (c.run, bits(&r.predict(g, &base()).unwrap()))
    };
    let before = score(&d.graph());
    assert_eq!(before.0.witness, Some(order[2]));
    assert_eq!(before.0.length, 2);
    let snapshot = |g: &Graph| {
        let row = sequence(g, WIDTH, 16).unwrap().runs(8).unwrap();
        (0..ids.len())
            .map(|i| (row.sources()[i], row.at(i).unwrap().1))
            .collect::<Vec<_>>()
    };
    let initial = snapshot(&d.graph());
    assert_eq!(initial[2].0.form, initial[5].0.form);
    assert_ne!(initial[2].0.token, initial[5].0.token);
    assert_eq!((initial[2].1.length, initial[5].1.length), (2, 1));
    for i in [3, 2, 5] {
        link_form(&mut d.graph_mut(), order[i], false).unwrap();
        prepare(&mut d.graph_mut());
        let after = snapshot(&d.graph());
        assert_eq!(after[i].0.token, order[i]);
        assert_eq!(after[i].0.form, None);
        assert_eq!(after[i].1, initial[i].1);
        let result = score(&d.graph());
        if i == 2 {
            assert_eq!(result.0.witness, Some(order[5]));
            assert_ne!(result.1, before.1);
        } else {
            assert_eq!(result.0, before.0);
            assert_eq!(result.1, before.1);
        }
        link_form(&mut d.graph_mut(), order[i], true).unwrap();
        prepare(&mut d.graph_mut());
        assert_eq!(score(&d.graph()), before);
        assert_eq!(snapshot(&d.graph()), initial);
    }
    assert_eq!(score(&document(&ids).graph()), before);
    link_form(&mut d.graph_mut(), order[1], false).unwrap();
    prepare(&mut d.graph_mut());
    assert_eq!(snapshot(&d.graph())[2].1.length, 0);
    let after = score(&d.graph());
    assert!(f64::from_bits(after.1[2]) < f64::from_bits(before.1[2]));
    assert_eq!(&after.1[3..], &before.1[3..]);
    let odds = |row: &[u64]| f64::from_bits(row[1]) - f64::from_bits(row[0]);
    assert!((odds(&after.1) - odds(&before.1)).abs() < 1e-14);
}

#[test]
fn a_changed_source_can_leave_the_distribution_unchanged_when_the_gate_is_closed() {
    let d = document(&[0, 1, 2, 3, 1, 2, 0, 1]);
    let mut r = runs(8);
    r.paths[0].weight = 1.;
    let before = r.read(&d.graph(), &base()).unwrap();
    assert!(before.gate.is_none());
    let original = r.predict(&d.graph(), &base()).unwrap();
    let witness = before.candidates[2].run.witness.unwrap();
    link_form(&mut d.graph_mut(), witness, false).unwrap();
    prepare(&mut d.graph_mut());
    let after = r.read(&d.graph(), &base()).unwrap();
    assert_ne!(before.candidates[2].run, after.candidates[2].run);
    assert_eq!(
        bits(&original),
        bits(&r.predict(&d.graph(), &base()).unwrap())
    );
}

#[test]
fn equal_stretches_have_distinct_followers_even_after_reordering() {
    for (a, b) in [(2, 3), (3, 2)] {
        let d = document(&[0, 1, a, END, 0, 1, b, END, 0, 1]);
        let g = d.graph();
        let row = sequence(&g, WIDTH, 16).unwrap().runs(2).unwrap();
        let (left, x) = row.at(2).unwrap();
        let (right, y) = row.at(6).unwrap();
        assert_ne!(left, right);
        assert_eq!((x.length, y.length), (2, 2));
        assert_eq!(
            (g.token(left), g.token(right)),
            (Some(a.into()), Some(b.into()))
        );
        assert_eq!(row.at(0).unwrap().1.length, 0);
    }
}

#[cfg(test)]
#[path = "relation_tests.rs"]
mod relation;

#[test]
fn dependency_reuse() {
    use crate::dependency_panel::{probe, Rows};
    let mut r = runs(16);
    for p in &mut r.paths {
        p.weight = 0.6;
    }
    r.gate[1].weight = 0.5;
    let run = |r: &Reuse| -> Result<Rows, String> {
        r.check(WIDTH).map_err(|e| format!("{e:?}"))?;
        let d = document(&[0, 1, END, 2, 0, 1, 2, 0]);
        let g = d.graph();
        let found = r.read(&g, &base()).map_err(|e| format!("{e:?}"))?;
        let row = r.predict(&g, &base()).map_err(|e| format!("{e:?}"))?;
        assert_eq!(row[END as usize].to_bits(), base()[END as usize].to_bits());
        Ok((bits(found.gate.as_deref().unwrap()), bits(&row)))
    };
    let ids = "B1.11,B2.6,B3.4";
    for i in 0..r.paths.len() {
        probe(
            ids,
            &format!("path{i}.weight"),
            &r,
            [0., 0.61, 2.],
            |x, v| x.paths[i].weight = v,
            run,
        );
        probe(
            ids,
            &format!("path{i}.scale"),
            &r,
            [0., 1.1, 2.],
            |x, v| x.paths[i].scale = v,
            run,
        );
    }
    for i in 0..r.gate.len() {
        probe(
            ids,
            &format!("gate{i}.weight"),
            &r,
            [0., 0.51, 1.4],
            |x, v| x.gate[i].weight = v,
            run,
        );
        probe(
            ids,
            &format!("gate{i}.scale"),
            &r,
            [0., 1.1, 2.],
            |x, v| x.gate[i].scale = v,
            run,
        );
    }
    probe(
        ids,
        "run_limit",
        &r,
        [None, Some(15), Some(1)],
        |x, v| x.run_limit = v,
        run,
    );
    probe(
        ids,
        "rarity_floor",
        &r,
        [0., 0.012, 0.15],
        |x, v| x.rarity_floor = v,
        run,
    );
}

/// Both crossing weights were silent in all three arms of the B1.11/B2.6/B3.4
/// panel. Keep its original control and supply a witness that crosses END.
#[test]
fn crossing_and_shifted_crossing_choose_opposite_followers() {
    let mut policy = runs(16);
    for path in &mut policy.paths {
        path.weight = 0.6;
    }
    policy.gate[1].weight = 0.5;
    let control = document(&[0, 1, END, 2, 0, 1, 2, 0]);
    let crossing = document(&[0, END, 1, 0, END]);
    let score = |r: &Reuse, d: &Document| {
        let g = d.graph();
        let read = r.read(&g, &base()).unwrap();
        let row = r.predict(&g, &base()).unwrap();
        (bits(read.gate.as_deref().unwrap()), row)
    };
    let quiet = score(&policy, &control);
    let (gate, row) = score(&policy, &crossing);
    // The matching suffix "0 END" precedes 1. The shifted control
    // assigns its crossing flag to 0, the other eligible word.
    for (index, beneficiary) in [(1, 1), (3, 0)] {
        for weight in [0., 0.61, 2.] {
            let mut edited = policy.clone();
            edited.paths[index].weight = weight;
            let (control_gate, control_row) = score(&edited, &control);
            assert_eq!(control_gate, quiet.0);
            assert_eq!(bits(&control_row), bits(&quiet.1));
            let (same_gate, moved) = score(&edited, &crossing);
            assert_eq!(same_gate, gate);
            for i in [0, 1] {
                let increase = (weight > 0.6) == (i == beneficiary);
                assert_ne!(moved[i], row[i]);
                assert_eq!(moved[i] > row[i], increase);
            }
            assert_eq!(bits(&moved[2..]), bits(&row[2..]));
            assert_eq!(bits(&score(&policy, &crossing).1), bits(&row));
        }
    }
}

#[test]
fn a_masked_form_can_supply_run_evidence_without_receiving_mass() {
    let ids = [0, 1, END, 0];
    let d = document(&ids);
    let order = d.graph().token_sequence().unwrap();
    let row = [0.1, 0.0, 0.25, 0.25, 0.3, 0.1_f64].map(f64::ln);
    let control = runs(16);
    let mut active = runs(16);
    active.gate[1].weight = 1.0; // LongestRun. The shifted path still has zero weight.
    let observe = |g: &Graph| {
        let read = active.read(g, &row).unwrap();
        assert_eq!(read.candidates.len(), 1);
        let member = &read.candidates[0];
        assert_eq!(member.word, 0);
        assert_eq!(member.witnesses, [order[0], order[3]]);
        let outcome = active.predict(g, &row).unwrap();
        assert_eq!(outcome[1], f64::NEG_INFINITY);
        let neutral = control.predict(g, &row).unwrap();
        (read, bits(&outcome), bits(&neutral))
    };
    let before = observe(&d.graph());
    assert_eq!(before.0.distinct_words, 2);
    assert_eq!(before.0.gate.as_ref().unwrap()[1], 1f64.ln_1p());
    assert_eq!(before.0.candidates[0].values[2], 1f64.ln_1p());

    link_form(&mut d.graph_mut(), order[1], false).unwrap();
    prepare(&mut d.graph_mut());
    let after = observe(&d.graph());
    assert_eq!(after.0.distinct_words, 1);
    assert_eq!(after.0.unresolved, [order[1]]);
    assert_eq!(after.0.gate.as_ref().unwrap()[1], 0.0);
    assert_eq!(after.0.candidates[0].values[2], 0.0);
    assert!(f64::from_bits(before.1[0]) > f64::from_bits(after.1[0]));
    assert_eq!(before.2, after.2);

    link_form(&mut d.graph_mut(), order[1], true).unwrap();
    prepare(&mut d.graph_mut());
    assert_eq!(observe(&d.graph()), before);
    assert_eq!(observe(&document(&ids).graph()), before);
}

#[test]
fn masked_evidence_can_move_the_split_at_fixed_reuse_mass() {
    let ids = [0, 1, END, 2, END, 0];
    let d = document(&ids);
    let order = d.graph().token_sequence().unwrap();
    let row = [0.2, 0.0, 0.2, 0.2, 0.3, 0.1_f64].map(f64::ln);
    let neutral = runs(16);
    let mut shifted = neutral.clone();
    shifted.paths[2].weight = 1.0;
    // The longest-run coefficient stays zero. Only the shifted path
    // assigns the masked form's match to the previous form in use order.
    let observe = |g: &Graph| {
        let read = shifted.read(g, &row).unwrap();
        let [left, right] = read.candidates.as_slice() else {
            panic!("expected two eligible forms");
        };
        assert_eq!((left.word, right.word), (0, 2));
        assert_eq!(left.witnesses, [order[0], order[5]]);
        assert_eq!(right.witnesses, [order[3]]);
        assert_eq!((left.run.length, right.run.length), (0, 0));
        assert_eq!(right.values[2], 0.0);
        let output = shifted.predict(g, &row).unwrap();
        assert_eq!(output[1], f64::NEG_INFINITY);
        assert!((output[0].exp() + output[2].exp() - 0.4).abs() < 1e-15);
        let control = neutral.predict(g, &row).unwrap();
        (read, bits(&output), bits(&control))
    };
    let before = observe(&d.graph());
    assert_eq!(before.0.candidates[0].values[2], 1f64.ln_1p());
    // Let 1 receive mass from the complement without editing the graph.
    // Both continuing candidates must still read exactly the same evidence.
    let open = [0.2, 0.1, 0.2, 0.1, 0.3, 0.1_f64].map(f64::ln);
    let visible = shifted.read(&d.graph(), &open).unwrap();
    assert_eq!(visible.distinct_words, before.0.distinct_words);
    assert_eq!(visible.candidates.len(), 3);
    assert_eq!(visible.candidates[0], before.0.candidates[0]);
    assert_eq!(visible.candidates[2], before.0.candidates[1]);
    assert_eq!(visible.candidates[1].run.witness, Some(order[1]));
    assert!(shifted.predict(&d.graph(), &open).unwrap()[1].is_finite());
    assert_eq!(observe(&d.graph()), before);

    let odds = f64::from_bits(before.1[0]) - f64::from_bits(before.1[2]);
    assert!((odds - std::f64::consts::LN_2).abs() < 1e-15);

    link_form(&mut d.graph_mut(), order[1], false).unwrap();
    prepare(&mut d.graph_mut());
    let after = observe(&d.graph());
    assert_eq!(after.0.candidates[0].values[2], 0.0);
    assert_eq!(after.1[0], after.1[2]);
    assert_eq!(after.1, after.2);
    assert_eq!(before.2, after.2);
    assert_eq!(before.1[3..], after.1[3..]);

    link_form(&mut d.graph_mut(), order[1], true).unwrap();
    prepare(&mut d.graph_mut());
    assert_eq!(observe(&d.graph()), before);
    assert_eq!(observe(&document(&ids).graph()), before);
}

/// The open sentence and the sentences after an occurrence, as paths along the sentences the session wrote, against
/// END counted directly in the Tokens, at every position of generated documents (DB-70: the END counts they replace
/// were proved equal bit for bit before they were deleted).
#[test]
fn the_open_sentence_and_the_sentences_after_an_occurrence_equal_the_end_counts() {
    use crate::declared::{Pick, Quantity, Reach, Shape};
    use crate::occurrence::paths;
    let open = Feature::new(Quantity::Count(paths::open_sentence()), Shape::Identity);
    let after = Path::Gap1.declaration().unwrap();
    let Quantity::Measure { measure, .. } = after.of else {
        panic!("Gap1 is a measure at the latest use")
    };
    let after = Feature::new(
        Quantity::Measure {
            reach: Reach::Uses {
                relation: crate::lexical::FORM.into(),
            },
            pick: Pick::Latest,
            measure,
        },
        Shape::Identity,
    );
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = |bound: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % bound
    };
    let (mut positions, mut closed, mut values) = (0, 0, 0);
    for _ in 0..300 {
        let length = 1 + next(14) as usize;
        // words 0..3, the unknown word and END, END more often than any one word
        let ids: Vec<u32> = (0..length)
            .map(|_| match next(8) {
                w @ 0..=3 => w as u32,
                4 => UNKNOWN_ID,
                _ => END,
            })
            .collect();
        for k in 0..=ids.len() {
            let seen = &ids[..k];
            let d = document(seen);
            let g = d.graph();
            let paths: Vec<&crate::declared::Path> = [&open, &after]
                .into_iter()
                .flat_map(|f| f.paths())
                .collect();
            let frame = Frame::read(&g, &[crate::lexical::FORM], &paths, WIDTH, 16, None).unwrap();
            let ends = |from: usize| seen[from..].iter().filter(|&&t| t == END).count() as f64;
            let since = seen.iter().rposition(|&t| t == END).map_or(0, |i| i + 1);
            let value = |f: &Feature, s: &Subject| match frame.value(f, s).unwrap() {
                Outcome::Value(v) => v,
                Outcome::Absent => panic!("{seen:?}: absent"),
            };
            assert_eq!(
                value(&open, &Subject::default()),
                (k - since) as f64,
                "{seen:?}"
            );
            for (node, group) in frame.groups() {
                let subject = Subject {
                    node: Some(node),
                    ..Subject::default()
                };
                let last = *group.at.last().unwrap();
                assert_eq!(
                    value(&after, &subject),
                    ends(last + 1),
                    "{seen:?} at {last}"
                );
                values += 1;
            }
            positions += 1;
            closed += usize::from(seen.last() == Some(&END));
        }
    }
    assert!(
        positions > 1000 && closed > 200 && values > 2000,
        "{positions} {closed} {values}"
    );
}
