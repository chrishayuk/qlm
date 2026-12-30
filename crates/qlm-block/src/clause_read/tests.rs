use super::*;
use crate::compose::form_edit::link_form;
use crate::compose::Document;
use crate::lexical::{write_occurrence, FormLimits, LexicalIdentity};
use crate::saved::content::settings::taken;
use crate::state::StateBudgets;

// a small vocabulary: two holders, two things, a linking word, a cut and a full stop
const ANN: u32 = 0;
const BEN: u32 = 1;
const CUP: u32 = 2;
const HAT: u32 = 3;
const HAS: u32 = 4;
const AND: u32 = 5;
const STOP: u32 = 6;
const UNKNOWN_ID: u32 = 7;
const END: u32 = 8;
const WIDTH: usize = 9;

/// "ann has cup and ben has hat . END ben has": the cut makes two clauses.
const FACTS: [u32; 11] = [ANN, HAS, CUP, AND, BEN, HAS, HAT, STOP, END, BEN, HAS];

fn read(clause: &[(Evidence, f64)], word: f64) -> ClauseRead {
    let one = |&(evidence, weight): &(Evidence, f64)| Weighted {
        evidence,
        scale: 1.0,
        weight,
    };
    let is = |f: &dyn Fn(u32) -> bool| (0..WIDTH as u32 - 1).map(f).collect();
    ClauseRead {
        version: VERSION,
        semantics: SEMANTICS.into(),
        text: crate::spell::SENTENCES_1.into(),
        width: WIDTH,
        unknown: Some(UNKNOWN_ID),
        max_tokens: 16,
        cuts: Cuts {
            words: vec!["and".into()],
            rows: vec![AND],
            origin: Origin::Supplied,
        },
        clause: clause.iter().map(one).collect(),
        word: Weighted {
            evidence: Source::ClauseLogp,
            scale: 1.0,
            weight: word,
        },
        data: Data {
            links: is(&|w| w < STOP),
            common: is(&|w| w == HAS),
        }
        .into(),
        rows: crate::lexical::closed_rows((0..END).map(|t| t.to_string()).collect()),
    }
}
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
    [0.05, 0.1, 0.1, 0.2, 0.15, 0.05, 0.15, 0.1, 0.1_f64]
        .map(f64::ln)
        .to_vec()
}
fn bits(row: &[f64]) -> Vec<u64> {
    row.iter().map(|x| x.to_bits()).collect()
}
/// The row predicted from `d`: the clause read writes its choice on a copy of the graph, and the selected read, with
/// the clause read's own word weight, shares the words out.
fn predicted(r: &ClauseRead, d: &Document) -> Vec<f64> {
    predicted_on(r, &d.graph())
}
fn predicted_on(r: &ClauseRead, g: &Graph) -> Vec<f64> {
    let mut g = g.clone();
    r.write_selection(&mut g).unwrap();
    selected(r.word.weight).predict(&g, &base()).unwrap()
}
fn words(d: &Document, r: &ClauseRead) -> Vec<Vec<u32>> {
    let g = d.graph();
    let found = r.read(&g).unwrap();
    let word = |&t: &NodeId| g.token(t).unwrap() as u32;
    (found.clauses.iter())
        .map(|c| c.tokens.iter().map(word).collect())
        .collect()
}

#[test]
fn a_supplied_word_and_the_sentence_end_cut_clauses_and_the_current_sentence_is_none() {
    let r = read(&[(Evidence::SharedOnce, 1.0)], 1.0);
    let cut = [vec![ANN, HAS, CUP], vec![AND, BEN, HAS, HAT, STOP]];
    assert_eq!(words(&document(&FACTS), &r), cut);
    // a cut at the start of a sentence opens no empty clause, and with no cuts a clause is a sentence
    let d = document(&[AND, ANN, END, END, BEN]);
    assert_eq!(words(&d, &r), [vec![AND, ANN]]);
    let mut whole = r.clone();
    (whole.cuts.words, whole.cuts.rows) = (vec![], vec![]);
    assert_eq!(words(&document(&FACTS), &whole).len(), 1);
}

/// The predicted numbers, by hand. "ben" stands in the second clause alone and "has" in both, so with a weight of 2
/// on the sole words the second clause scores 2 against 0.
#[test]
fn the_members_share_their_own_total_by_their_clauses() {
    let r = read(&[(Evidence::SharedOnce, 2.0)], 0.5);
    let d = document(&FACTS);
    let found = r.read(&d.graph()).unwrap();
    assert_eq!(found.values, [vec![0.0], vec![1.0]]);
    let members: Vec<_> = found.members.iter().map(|m| (m.word, m.clause)).collect();
    let expected = [(ANN, 0), (BEN, 1), (CUP, 0), (HAT, 1), (AND, 1), (STOP, 1)];
    assert_eq!(members, expected);

    let row = predicted(&r, &d);
    // "has" is in both clauses; the unknown row and END are never members
    for kept in [HAS, UNKNOWN_ID, END] {
        assert_eq!(
            row[kept as usize].to_bits(),
            base()[kept as usize].to_bits()
        );
    }
    // relative to the first clause the second has e^(0.5 * 2) = e times the weight
    let e = 1.0_f64.exp();
    let (first, second) = (0.05 + 0.1, 0.1 + 0.2 + 0.05 + 0.15);
    let each = 0.65 / (first + e * second);
    for (w, p) in [(ANN, 0.05), (CUP, 0.1), (BEN, e * 0.1), (HAT, e * 0.2)] {
        assert!((row[w as usize].exp() - p * each).abs() < 1e-14, "{w}");
    }
    let total: f64 = members.iter().map(|m| row[m.0 as usize].exp()).sum();
    assert!((total - 0.65).abs() < 1e-14);
}

/// Taking the identity of the one "ben" of the facts away leaves the sentence nothing but "has", which both clauses
/// hold: the evidence is gone. Giving it back gives the prediction back bit for bit.
#[test]
fn an_identity_edit_removes_the_evidence_and_its_undo_restores_the_prediction() {
    let r = read(&[(Evidence::SharedOnce, 2.0)], 0.5);
    let d = document(&FACTS);
    let original = predicted(&r, &d);
    let ben = d.graph().token_sequence().unwrap()[4];
    link_form(&mut d.graph_mut(), ben, false).unwrap();
    let found = r.read(&d.graph()).unwrap();
    assert_eq!(found.values, [vec![0.0], vec![0.0]]);
    assert!(found.members.iter().all(|m| m.word != BEN));
    let edited = predicted(&r, &d);
    // even clauses give the row back: hat 0.2 instead of e * 0.2 * 0.65 / (0.15 + e * 0.5)
    assert!((edited[HAT as usize].exp() - 0.2).abs() < 1e-14);
    let e = 1.0_f64.exp();
    let before = e * 0.2 * 0.65 / (0.15 + e * 0.5);
    assert!((original[HAT as usize].exp() - before).abs() < 1e-14);
    assert_eq!(
        edited[BEN as usize].to_bits(),
        base()[BEN as usize].to_bits()
    );
    link_form(&mut d.graph_mut(), ben, true).unwrap();
    assert_eq!(bits(&original), bits(&predicted(&r, &d)));
}

#[test]
fn every_type_of_evidence_has_its_stated_value() {
    let every: Vec<_> = Evidence::ALL.iter().map(|&e| (e, 1.0)).collect();
    let r = read(&every, 1.0);
    let found = r.read(&document(&FACTS).graph()).unwrap();
    // ben: held by one clause. has: held by both, common, latest in the second
    let first = [0.0, 1.0, 2.0_f64.ln(), 1.0, 0.5, 0.0, 0.0, 0.0, 0.5];
    let second = [1.0, 0.0, 0.0, 0.0, 1.5, 1.0, 1.0, 1.5, 1.0];
    assert_eq!(found.values, [first.to_vec(), second.to_vec()]);
    // a word used twice in the sentence links once
    let twice: Vec<u32> = FACTS.iter().copied().chain([BEN]).collect();
    let again = r.read(&document(&twice).graph()).unwrap();
    assert_eq!(again.values, found.values);
}

/// The clause a later sentence is about is an address: its first Token, by score.
#[test]
fn the_clauses_are_addressed_by_score() {
    let r = read(&[(Evidence::SharedOnce, 2.0)], 0.5);
    let d = document(&FACTS);
    let order = d.graph().token_sequence().unwrap();
    let scored = r.scores(&d.graph(), order[10]).unwrap();
    assert_eq!(scored, [(order[3], 2.0), (order[0], 0.0)]);
    let (row, report) = r.evidence(&d.graph(), &base()).unwrap();
    assert_eq!(bits(&row), bits(&base())); // writing alone preserves every outcome
    assert_ne!(bits(&row), bits(&predicted(&r, &d)));
    assert_eq!(report["shared"][0]["witnesses"], json!([[order[4], 1]]));
    let p = report["clauses"][1]["proposed_log_prob"].as_f64().unwrap();
    assert!((p + (-2.0_f64).exp().ln_1p()).abs() < 1e-15);
}

/// Another pair of names and things with the same relations gives the same evidence.
#[test]
fn the_evidence_names_no_word() {
    let every: Vec<_> = Evidence::ALL.iter().map(|&e| (e, 1.0)).collect();
    let r = read(&every, 1.0);
    let other = FACTS.map(|w| match w {
        ANN => BEN,
        BEN => ANN,
        CUP => HAT,
        HAT => CUP,
        w => w,
    });
    let values = |ids: &[u32]| r.read(&document(ids).graph()).unwrap().values;
    assert_eq!(values(&FACTS), values(&other));
}

#[test]
fn without_an_earlier_clause_or_a_second_member_the_row_is_untouched() {
    let r = read(&[(Evidence::SharedOnce, 2.0)], 0.5);
    for ids in [
        &[][..],
        &[ANN, HAS],
        &[ANN, END, ANN],
        &[UNKNOWN_ID, END, ANN],
    ] {
        let row = predicted(&r, &document(ids));
        assert_eq!(bits(&row), bits(&base()), "{ids:?}");
    }
}

#[test]
fn a_document_over_the_limit_is_refused() {
    let mut r = read(&[(Evidence::SharedOnce, 2.0)], 0.5);
    let d = document(&FACTS);
    r.max_tokens = FACTS.len() - 1;
    assert!(matches!(r.read(&d.graph()), Err(ReadError::TokenLimit)));
}

#[test]
fn a_policy_has_one_spelling_and_no_silent_defaults() {
    let r = read(&[(Evidence::SharedOnce, 2.0)], 0.5);
    let good = serde_json::to_value(&r).unwrap();
    let sound = |v: &Value| taken::<ClauseRead>(v).is_ok_and(|r| r.check_policy().is_ok());
    assert!(sound(&good));
    assert_eq!(good["cuts"]["origin"], "supplied");
    let with = |change: &dyn Fn(&mut Value)| {
        let mut v = good.clone();
        change(&mut v);
        !sound(&v)
    };
    assert!(with(&|v| v["version"] = json!(2)));
    assert!(with(&|v| v["semantics"] = json!("clause-read/1")));
    assert!(with(&|v| drop(
        v.as_object_mut().unwrap().remove("semantics")
    )));
    assert!(with(&|v| v["max_tokens"] = json!(0)));
    assert!(with(&|v| v["text"] = json!("document/1")));
    assert!(with(&|v| v["cuts"]["rows"] = json!([AND, AND])));
    assert!(with(&|v| v["cuts"]["rows"] = json!([UNKNOWN_ID])));
    assert!(with(&|v| v["cuts"]["origin"] = json!("learned")));
    assert!(with(&|v| v["clause"] = json!([])));
    assert!(with(&|v| v["clause"][0]["scale"] = json!("0.0")));
    assert!(with(&|v| v["word"]["weight"] = json!("NaN")));
    assert!(with(&|v| v["word"]["weight"] = json!("0.50")));
    assert!(with(&|v| drop(v.as_object_mut().unwrap().remove("cuts"))));

    let vocab: Vec<String> = ["ann", "ben", "cup", "hat", "has", "and", ".", "<unk>"]
        .map(String::from)
        .to_vec();
    assert!(r.check_vocab(&vocab).is_ok());
    let mut renamed = vocab.clone();
    renamed[AND as usize] = "but".into();
    assert!(r.check_vocab(&renamed).is_err());
    let mut short = r.clone();
    short.data = Data::default().into();
    assert!(short.check(WIDTH).is_err());
    let mut wide = r.clone();
    wide.width = WIDTH + 1;
    assert!(wide.check(WIDTH).is_err());
}

#[cfg(test)]
#[path = "edit_tests.rs"]
mod edit_tests;

#[test]
fn inspection_keeps_equal_form_occurrences_separate_and_respects_the_document_limit() {
    let d = document(&FACTS);
    let mut r = read(&[(Evidence::SharedOnce, 1.)], 1.);
    let seq = d.graph().token_sequence().unwrap();
    let (first, last) = (seq[4], seq[9]);
    let links = r.identities(&d.graph()).unwrap();
    assert_eq!(links.len(), FACTS.len() - 1);
    assert!(links
        .iter()
        .all(|&(n, _, attached)| n != seq[8] && attached));
    let form = links.iter().find(|e| e.0 == first).unwrap().1;
    assert!(links.contains(&(last, form, true)));
    link_form(&mut d.graph_mut(), first, false).unwrap();
    let changed = r.identities(&d.graph()).unwrap();
    assert!(changed.contains(&(first, form, false)));
    assert!(changed.contains(&(last, form, true)));
    let s = selected(1.);
    assert_eq!(s.rows.member(&d.graph(), first, WIDTH), Ok(None));
    assert_eq!(
        s.rows.member(&d.graph(), last, WIDTH),
        Ok(Some((form, BEN)))
    );
    assert!(matches!(
        s.rows.member(&d.graph(), form, WIDTH),
        Err(ReadError::Identity(_))
    ));
    link_form(&mut d.graph_mut(), first, true).unwrap();
    assert_eq!(links, r.identities(&d.graph()).unwrap());
    r.max_tokens = FACTS.len() - 1;
    assert_eq!(r.identities(&d.graph()), Err(ReadError::TokenLimit));
}

#[test]
fn resolving_a_document_at_once_answers_and_refuses_as_each_lookup_does() {
    let d = document(&FACTS);
    let rows = selected(1.).rows;
    let agree = || {
        let g = d.graph();
        let mut all = rows.members(&g, WIDTH);
        // twice: the second pass meets every form again
        for token in g.token_sequence().unwrap().repeat(2) {
            assert_eq!(all.member(token), rows.member(&g, token, WIDTH));
        }
    };
    agree();
    let token = d.graph().token_sequence().unwrap()[4];
    link_form(&mut d.graph_mut(), token, false).unwrap();
    agree();
    let g = d.graph();
    let last = *g.token_sequence().unwrap().last().unwrap();
    let (form, _) = rows.member(&g, last, WIDTH).unwrap().unwrap();
    assert!(matches!(
        rows.members(&g, WIDTH).member(form),
        Err(ReadError::Identity(_))
    ));
    let other = rows.members(&g, WIDTH + 1).member(last);
    assert_eq!(other, rows.member(&g, last, WIDTH + 1));
    assert!(other.is_err());
}

// C3 and C9. BEN is a non-cut word unique to the second clause. Redirecting to the first holder crosses the clause cut.
#[test]
fn redirect_keeps_same_clause_members_and_excludes_cross_clause_members() {
    for to in [5, 0] {
        let writer = read(&[(Evidence::SharedOnce, 2.)], 0.5);
        let reader = selected(1.);
        let ids = [ANN, HAS, CUP, CUP, AND, BEN, HAS, CUP, STOP, END, BEN, HAS];
        let d = document(&ids);
        let mut g = d.graph_mut();
        writer.write_selection(&mut g).unwrap();
        let t = g.token_sequence().unwrap();
        let form = |i: usize| crate::lexical::form_of(&g, t[i]).unwrap();
        let (cup, other) = (form(7), form(to));
        let score = |g: &Graph| {
            let partition = writer
                .read(g)
                .unwrap()
                .clauses
                .into_iter()
                .map(|c| c.tokens)
                .collect::<Vec<_>>();
            assert_eq!(partition, [t[..4].to_vec(), t[4..9].to_vec()]);
            let found = reader
                .found(g)
                .unwrap()
                .into_iter()
                .map(|(w, _)| w)
                .collect::<Vec<_>>();
            (
                found,
                bits(&reader.predict(g, &base()).unwrap()),
                bits(&predicted_on(&writer, g)),
            )
        };
        let before = score(&g);
        let rel = g.types.id("test.irrelevant");
        g.add_edge(t[7], rel, cup, 1.).unwrap();
        g.add_edge(cup, rel, other, 1.).unwrap();
        g.set_attr(t[7], rel, qlm_alu::Value::Int(1.into()))
            .unwrap();
        assert_eq!(score(&g), before);
        let rel = g.types.get(crate::lexical::FORM).unwrap();
        let move_to = |g: &mut Graph, dst| {
            assert_eq!(g.remove_edges(t[7], rel).unwrap(), 1);
            g.add_edge(t[7], rel, dst, 1.).unwrap();
        };
        assert!(!before.0.contains(&CUP));
        assert!(before.0.contains(&ids[to]));
        move_to(&mut g, other);
        let after = score(&g);
        assert!(after.0.contains(&CUP));
        assert_eq!(after.0.contains(&ids[to]), to == 5);
        for w in 0..WIDTH as u32 {
            if !before.0.contains(&w) && !after.0.contains(&w) {
                assert_eq!(before.1[w as usize], after.1[w as usize]);
            }
        }
        move_to(&mut g, cup);
        assert_eq!(score(&g), before);
    }
}

#[test]
fn membership_follows_each_token_before_equal_forms_are_pooled() {
    let writer = read(&[(Evidence::SharedOnce, 2.)], 0.5);
    let reader = selected(1.);
    for (a, b) in [(ANN, BEN), (BEN, ANN)] {
        let ids = [a, HAS, CUP, CUP, AND, b, HAS, CUP, STOP, END, BEN, HAS];
        let d = document(&ids);
        let inspect = || {
            writer.write_selection(&mut d.graph_mut()).unwrap();
            let g = d.graph();
            let row = g
                .occurrences(crate::lexical::FORM, WIDTH, ids.len())
                .unwrap()
                .runs(0)
                .unwrap();
            let membership = g.types.get(MEMBER).unwrap();
            let holders = [2, 3, 7].map(|i| {
                let (token, span) = row.at(i).unwrap();
                assert_eq!(span.length, 0);
                let nodes = g.incoming(token, membership);
                assert_eq!(nodes.len(), 1);
                let clause = nodes[0];
                assert_eq!(g.provenance(clause).unwrap().op, CUTS_SUPPLIED);
                assert!(g
                    .edges(clause, membership)
                    .iter()
                    .any(|edge| g.token(edge.dst) == Some(if i == 7 { b } else { a }.into())));
                (row.sources()[i], clause)
            });
            let eligible = reader
                .found(&g)
                .unwrap()
                .iter()
                .any(|(word, _)| *word == CUP);
            (holders, eligible)
        };
        let before = inspect();
        let ([(first, x), (second, y), (third, z)], eligible) = before;
        assert!(!eligible);
        assert_ne!(first.token, second.token);
        assert_ne!(second.token, third.token);
        assert_eq!(first.form, second.form);
        assert_eq!(first.form, third.form);
        assert_eq!(x, y);
        assert_ne!(x, z);
        for (i, source) in [first, second, third].into_iter().enumerate() {
            link_form(&mut d.graph_mut(), source.token, false).unwrap();
            let (after, eligible) = inspect();
            assert_eq!(after[i].0.token, source.token);
            assert_eq!(after[i].0.form, None);
            assert_eq!(after[i].1, before.0[i].1);
            assert_eq!(eligible, i == 2);
            link_form(&mut d.graph_mut(), source.token, true).unwrap();
            assert_eq!(inspect(), before);
        }
    }
}

#[path = "tests/consumed.rs"]
mod consumed;
#[path = "tests/declared_flags.rs"]
mod declared_flags;
#[path = "tests/declared_order.rs"]
mod declared_order;
#[path = "tests/declared_shared.rs"]
mod declared_shared;
#[path = "tests/selected.rs"]
mod selected_tests;
use selected_tests::selected;
#[path = "tests/support.rs"]
mod support;

#[test]
fn dependency_clause_selected() {
    use crate::dependency_panel::{probe, Rows};
    use crate::selected_read::{Contribution, SelectedRead};
    let r = read(&[(Evidence::SharedOnce, 2.)], 0.5);
    let mut s = selected(0.5);
    s.contribution = Some(Contribution::additive(0.75));
    let run = |(r, s): &(ClauseRead, SelectedRead)| -> Result<Rows, String> {
        r.check(WIDTH).map_err(|e| format!("{e:?}"))?;
        s.check(WIDTH).map_err(|e| format!("{e:?}"))?;
        let d = document(&FACTS);
        r.write_selection(&mut d.graph_mut())
            .map_err(|e| format!("{e:?}"))?;
        let g = d.graph();
        let found = s.found(&g).map_err(|e| format!("{e:?}"))?;
        let mut intermediate: Vec<_> = found
            .iter()
            .flat_map(|&(id, w)| [u64::from(id), w.to_bits()])
            .collect();
        let mut local = s.clone();
        local.contribution = None;
        intermediate.extend(bits(&local.predict(&g, &base()).unwrap()));
        let out = s.predict(&g, &base()).map_err(|e| format!("{e:?}"))?;
        Ok((intermediate, bits(&out)))
    };
    let b = (r, s);
    probe(
        "B1.12,B2.7,B3.5",
        "clause.weight",
        &b,
        [0., 2.01, -1.],
        |x, v| x.0.clause[0].weight = v,
        run,
    );
    probe(
        "B1.12,B2.7,B3.5",
        "clause.scale",
        &b,
        [0., 1.01, 2.],
        |x, v| x.0.clause[0].scale = v,
        run,
    );
    probe(
        "B1.13,B2.8,B3.5",
        "member.weight",
        &b,
        [0., 0.51, 1.5],
        |x, v| x.1.word.weight = v,
        run,
    );
    probe(
        "B1.13,B2.8,B3.5",
        "member.scale",
        &b,
        [0., 1.01, 2.],
        |x, v| x.1.word.scale = v,
        run,
    );
    let e = probe(
        "B1.14,B2.8",
        "contribution",
        &b,
        [None, Some(0.76), Some(0.)],
        |x, v| x.1.contribution = v.map(Contribution::additive),
        run,
    );
    assert_eq!(e[0], "downstream");
}
