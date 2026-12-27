use super::*;
use crate::compose::form_edit::link_form;
use crate::compose::Document;
use crate::lexical::{write_occurrence, FormLimits, LexicalIdentity};
use qlm_wgraph::StateBudgets;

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

    let row = r.predict(&d.graph(), &base()).unwrap();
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
    let original = r.predict(&d.graph(), &base()).unwrap();
    let ben = d.graph().token_sequence().unwrap()[4];
    link_form(&mut d.graph_mut(), ben, false).unwrap();
    let found = r.read(&d.graph()).unwrap();
    assert_eq!(found.values, [vec![0.0], vec![0.0]]);
    assert!(found.members.iter().all(|m| m.word != BEN));
    let edited = r.predict(&d.graph(), &base()).unwrap();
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
    assert_eq!(
        bits(&original),
        bits(&r.predict(&d.graph(), &base()).unwrap())
    );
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
    assert_eq!(r.address(&mut d.graph_mut(), order[10]).unwrap(), scored);
    let (row, report) = r.evidence(&d.graph(), &base()).unwrap();
    assert_eq!(bits(&row), bits(&base())); // writing alone preserves every outcome
    assert_ne!(bits(&row), bits(&r.predict(&d.graph(), &base()).unwrap()));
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
        let row = r.predict(&document(ids).graph(), &base()).unwrap();
        assert_eq!(bits(&row), bits(&base()), "{ids:?}");
    }
}

#[test]
fn a_document_over_the_limit_and_a_row_of_another_width_are_refused() {
    let mut r = read(&[(Evidence::SharedOnce, 2.0)], 0.5);
    let d = document(&FACTS);
    assert!(r.predict(&d.graph(), &base()[1..]).is_err());
    r.max_tokens = FACTS.len() - 1;
    let refused = r.predict(&d.graph(), &base());
    assert_eq!(refused, Err(ReadError::TokenLimit));
}

#[test]
fn a_policy_has_one_spelling_and_no_silent_defaults() {
    let r = read(&[(Evidence::SharedOnce, 2.0)], 0.5);
    let good = serde_json::to_value(&r).unwrap();
    assert!(ClauseRead::header(&good).is_some());
    assert_eq!(good["cuts"]["origin"], "supplied");
    let with = |change: &dyn Fn(&mut Value)| {
        let mut v = good.clone();
        change(&mut v);
        ClauseRead::header(&v).is_none()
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
}

// The composition (21 Dec 2026): the clause read writes its clauses and its choice, the selected read reads them.

fn selected(beta: f64) -> crate::selected_read::SelectedRead {
    crate::selected_read::SelectedRead {
        contribution: None,
        version: crate::selected_read::VERSION,
        width: WIDTH,
        unknown: Some(UNKNOWN_ID),
        max_tokens: 16,
        selects: vec![SELECTS.into()],
        members: vec![MEMBER.into()],
        word: Weighted {
            evidence: crate::selected_read::Source::SelectionLogWeight,
            scale: 1.0,
            weight: beta,
        },
        rows: crate::lexical::closed_rows((0..END).map(|t| t.to_string()).collect()),
        slots: None,
    }
}

/// COMPOSE-005's conditions as supplied data: seven predicates in bit order and four strengths.
fn compose_005() -> crate::selected_read::Conditions {
    use crate::selected_read::{Predicate as P, Real};
    serde_json::from_value(
        json!({"origin": "supplied", "strengths": ["0.0", "0.5", "1.0", "2.0"],
        "predicates": [{"eligible_mass": {"at_least": "0.1"}}, {"near_best": {"factor": "5.0"}},
            "strongest_has_peak_weight", {"peak_above": {"weight": "0.5"}}, "weights_vary",
            {"at_most_words": {"count": 8}}, {"strongest_recent": {"tokens": 3}}]}),
    )
    .inspect(|c: &crate::selected_read::Conditions| {
        assert_eq!(
            c.predicates[0],
            P::EligibleMass {
                at_least: Real(0.1)
            }
        );
    })
    .unwrap()
}

/// The words of each Clause node, by its member edges in order.
fn clause_words(g: &Graph) -> Vec<Vec<u32>> {
    let member = g.types.get(MEMBER).unwrap();
    (g.nodes_of(qlm_wgraph::NodeKind::Clause).iter())
        .map(|&c| {
            (g.edges(c, member).iter())
                .map(|e| g.token(e.dst).unwrap() as u32)
                .collect()
        })
        .collect()
}

fn p_of(r: &ClauseRead, g: &Graph) -> Vec<f64> {
    (r.choose(&r.read(g).unwrap()).unwrap().iter())
        .map(|l| l.exp())
        .collect()
}

#[test]
fn the_read_writes_each_clause_once_and_its_choice_on_the_last_token() {
    let r = read(&[(Evidence::SharedOnce, 2.0)], 0.5);
    let d = document(&FACTS);
    assert!(r.write_selection(&mut d.graph_mut()).unwrap());
    assert!(
        !r.write_selection(&mut d.graph_mut()).unwrap(),
        "once per word start"
    );
    let g = d.graph();
    assert_eq!(
        clause_words(&g),
        [vec![ANN, HAS, CUP], vec![AND, BEN, HAS, HAT, STOP]]
    );
    let clauses = g.nodes_of(qlm_wgraph::NodeKind::Clause);
    for &c in &clauses {
        assert_eq!(
            g.provenance(c).unwrap().op,
            CUTS_SUPPLIED,
            "the cuts' origin"
        );
    }
    let last = *g.token_nodes().last().unwrap();
    let edges: Vec<(NodeId, u64)> = (g.edges(last, g.types.get(SELECTS).unwrap()).iter())
        .map(|e| (e.dst, e.weight.to_bits()))
        .collect();
    let p = p_of(&r, &g);
    let expected: Vec<(NodeId, u64)> = clauses
        .iter()
        .zip(&p)
        .map(|(&c, p)| (c, p.to_bits()))
        .collect();
    assert_eq!(
        edges, expected,
        "one edge per clause, weighted by p(clause)"
    );
    let made = g.attr(last, g.types.get(READ_MADE).unwrap());
    assert_eq!(made, Some(&qlm_alu::Value::int(2)));
    // the distribution is not changed
    let out = Operator::apply(&r, &g, last, last, &base()).unwrap();
    assert_eq!(bits(&out.row), bits(&base()));
}

#[test]
fn a_later_word_start_keeps_the_clauses_and_adds_those_of_the_next_sentence() {
    let r = read(&[(Evidence::SharedOnce, 2.0)], 0.5);
    let mut ids = FACTS.to_vec();
    let d = document(&ids);
    r.write_selection(&mut d.graph_mut()).unwrap();
    let before = d.graph().nodes_of(qlm_wgraph::NodeKind::Clause);
    ids.extend([HAT, END, ANN]);
    let d2 = document(&ids);
    // the same document, read at every word start from the one where the first was read
    let mut e = document(&FACTS);
    r.write_selection(&mut e.graph_mut()).unwrap();
    for &t in &ids[FACTS.len()..] {
        e.push(t).unwrap();
        let mut g = e.graph_mut();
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
        drop(g);
        r.write_selection(&mut e.graph_mut()).unwrap();
    }
    let g = e.graph();
    assert_eq!(
        g.nodes_of(qlm_wgraph::NodeKind::Clause)[..2],
        before[..],
        "kept, not written again"
    );
    assert_eq!(
        clause_words(&g),
        [
            vec![ANN, HAS, CUP],
            vec![AND, BEN, HAS, HAT, STOP],
            vec![BEN, HAS, HAT]
        ]
    );
    // the choice for the last word start is that of a document read there once
    r.write_selection(&mut d2.graph_mut()).unwrap();
    let last = |g: &Graph| *g.token_nodes().last().unwrap();
    let weights = |g: &Graph| -> Vec<u64> {
        (g.edges(last(g), g.types.get(SELECTS).unwrap()).iter())
            .map(|e| e.weight.to_bits())
            .collect()
    };
    assert_eq!(weights(&g), weights(&d2.graph()));
}

#[test]
fn the_selected_read_shares_each_word_one_clause_holds_by_that_clauses_weight() {
    let r = read(&[(Evidence::SharedOnce, 2.0)], 0.5);
    let d = document(&FACTS);
    r.write_selection(&mut d.graph_mut()).unwrap();
    let s = selected(0.5);
    let g = d.graph();
    let p = p_of(&r, &g);
    let found = s.found(&g).unwrap();
    let words: Vec<u32> = found.iter().map(|f| f.0).collect();
    // "has" stands in both clauses: no evidence of one, so it is left to the row
    assert_eq!(words, [ANN, BEN, CUP, HAT, AND, STOP]);
    for &(w, weight) in &found {
        let expected = match w {
            ANN | CUP => p[0],
            _ => p[1],
        };
        assert!(
            (weight - expected).abs() < 1e-15,
            "{w}: {weight} {expected}"
        );
    }
    let row = s.predict(&g, &base()).unwrap();
    for kept in [UNKNOWN_ID, END] {
        assert_eq!(
            row[kept as usize].to_bits(),
            base()[kept as usize].to_bits()
        );
    }
    let total = |row: &[f64]| -> f64 { words.iter().map(|&w| row[w as usize].exp()).sum() };
    assert!(
        (total(&row) - total(&base())).abs() < 1e-14,
        "the words' own total"
    );
    // clause-read/1's step 2 over the same clauses, from the read's own state, gives the same row
    let v1 = r.combine(&base(), &r.read(&g).unwrap()).unwrap();
    assert!((row.iter().zip(&v1)).all(|(a, b)| a == b || (a - b).abs() < 1e-12));
    // relative to "ann", "ben" gets (p1 / p0)^0.5 times its share of the row
    let ratio =
        (row[BEN as usize] - row[ANN as usize]) - (base()[BEN as usize] - base()[ANN as usize]);
    assert!((ratio - 0.5 * (p[1] / p[0]).ln()).abs() < 1e-12);
}

#[test]
fn without_edges_the_selected_read_keeps_the_row() {
    let d = document(&FACTS);
    let row = selected(0.5).predict(&d.graph(), &base()).unwrap();
    assert_eq!(bits(&row), bits(&base()));
    assert!(
        selected(0.5).predict(&d.graph(), &base()[1..]).is_err(),
        "width"
    );
}

/// The reader follows the graph: the same text with the edge pointed at the first clause alone finds that clause's
/// words, at weight one.
#[test]
fn the_selected_read_follows_the_edges_it_is_given() {
    let r = read(&[(Evidence::SharedOnce, 2.0)], 0.5);
    let d = document(&FACTS);
    r.write_selection(&mut d.graph_mut()).unwrap();
    {
        let mut g = d.graph_mut();
        let last = *g.token_nodes().last().unwrap();
        let sel = g.types.get(SELECTS).unwrap();
        let first = g.nodes_of(qlm_wgraph::NodeKind::Clause)[0];
        g.remove_edges(last, sel).unwrap();
        g.add_edge(last, sel, first, 1.0).unwrap();
    }
    let found = selected(0.5).found(&d.graph()).unwrap();
    // the first clause's words, "has" included: it is the only selected clause that holds it
    assert_eq!(found, vec![(ANN, 1.0), (CUP, 1.0), (HAS, 1.0)]);
    // the other clause's words keep the row's value: nothing is ruled out
    let row = selected(0.5).predict(&d.graph(), &base()).unwrap();
    assert_eq!(row[BEN as usize].to_bits(), base()[BEN as usize].to_bits());
    // one clause at one weight: its words share their total as the row does, so the row is unchanged
    assert!((row.iter().zip(base())).all(|(a, b)| (a - b).abs() < 1e-12));
}

#[test]
fn regulatory_veto_and_strength_share_the_frozen_read() {
    use crate::selected_read::{Contribution, Evidence as Policy};
    let c5 = compose_005();
    let r = read(&[(Evidence::SharedOnce, 2.)], 0.5);
    let d = document(&FACTS);
    r.write_selection(&mut d.graph_mut()).unwrap();
    let g = d.graph();
    let mut s = selected(0.5);
    let found = s.found(&g).unwrap();
    let mixed = s.predict(&g, &base()).unwrap();
    let k = s.condition(&c5.predicates, &g, &mixed, &found).unwrap();
    assert!(k < c5.cells());
    assert!(s.condition(&c5.predicates, &g, &[], &found).is_err());
    assert!(s
        .condition(&c5.predicates, &g, &mixed, &[(99, 1.)])
        .is_err());
    assert_eq!(s.condition(&c5.predicates, &g, &mixed, &[]).unwrap(), 0);
    // the slot fit needs the model's table, and reads the strongest word's row against the row's expectation
    use crate::selected_read::{Predicate, Real, SlotTable};
    let slot = [Predicate::SlotFit { below: Real(0.5) }];
    assert!(s.condition(&slot, &g, &mixed, &found).is_err());
    let embedding: Vec<f64> = (0..WIDTH).flat_map(|i| [1., i as f64]).collect();
    s.slots = Some(std::sync::Arc::new(
        SlotTable::new(&embedding, WIDTH, 2, WIDTH).unwrap(),
    ));
    let strongest = found[crate::selected_read::strongest(&mixed, &found).unwrap()].0;
    let fit = s.slot_fit(&mixed, strongest, &mut None).unwrap();
    assert_eq!(
        s.condition(&slot, &g, &mixed, &found).unwrap(),
        usize::from(fit < 0.5)
    );
    let above = [Predicate::SlotFit {
        below: Real(fit + 1e-9),
    }];
    assert_eq!(s.condition(&above, &g, &mixed, &found).unwrap(), 1);
    s.slots = None;
    let mut cells = vec![0; c5.cells()];
    for (i, weight) in c5.strengths.iter().map(|s| s.0).enumerate() {
        cells[k] = i as u8;
        let c = Contribution {
            evidence: Policy::Conditional {
                conditions: c5.clone(),
                cells: cells.clone(),
            },
            weight: 1.,
            scale: 1.,
        };
        assert!(c.settle(&mixed, &found).is_err());
        s.contribution = Some(c);
        let config = serde_json::to_value(&s).unwrap();
        assert_eq!(
            crate::selected_read::SelectedRead::header(&config)
                .unwrap()
                .contribution,
            s.contribution
        );
        let expected = Contribution {
            evidence: Policy::Additive,
            weight,
            scale: 1.,
        }
        .settle(&mixed, &found)
        .unwrap();
        assert_eq!(s.predict(&g, &base()).unwrap(), expected);
        let support = s.support(&g, 16).unwrap();
        assert_eq!(support.eligible(), found);
        let decision = support.decision(&base()).unwrap();
        assert_eq!(decision.strength, Some(weight));
        assert_eq!(bits(&decision.redistributed), bits(&mixed));
        assert_eq!(bits(&decision.output), bits(&expected));
    }
    // a code that names no strength, a table of the wrong size and conditions that are not valid are refused
    let refused = |conditions: crate::selected_read::Conditions, cells: Vec<u8>| {
        let mut t = s.clone();
        t.contribution = Some(Contribution {
            evidence: Policy::Conditional { conditions, cells },
            weight: 1.,
            scale: 1.,
        });
        t.check(WIDTH).is_err()
    };
    cells[0] = 4;
    assert!(refused(c5.clone(), cells));
    assert!(refused(c5.clone(), vec![0; c5.cells() - 1]));
    let mut no_zero = c5.clone();
    no_zero.strengths[0] = crate::selected_read::Real(0.5);
    assert!(refused(no_zero, vec![0; c5.cells()]));
    let mut none = c5.clone();
    none.predicates.clear();
    assert!(refused(none, vec![0]));
    let mut bad = c5.clone();
    bad.predicates[0] = crate::selected_read::Predicate::NearBest {
        factor: crate::selected_read::Real(0.),
    };
    assert!(refused(bad, vec![0; c5.cells()]));
}

#[test]
fn result_edges_can_supply_the_same_consumer_without_a_clause() {
    use crate::selected_read::{Contribution, SelectedRead};
    use qlm_wgraph::{Mode, NodeKind, Provenance};
    let d = document(&[2, 3, 5]);
    let mut read = selected(0.5);
    read.selects = vec!["source".into()];
    read.members = vec!["witness".into()];
    let mut old = serde_json::to_value(&read).unwrap();
    assert!(old.get("contribution").is_none());
    assert!(SelectedRead::header(&old).is_some());
    old["contribution"] = serde_json::Value::Null;
    assert!(SelectedRead::header(&old).is_none());
    read.contribution = Some(Contribution::additive(2.));
    let mut g = d.graph_mut();
    let tokens = g.token_nodes().to_vec();
    let result = g
        .add_node(
            NodeKind::Result,
            Provenance {
                mode: Mode::Statistical,
                by: None,
                op: "fixture".into(),
            },
        )
        .unwrap();
    let source = g.types.id("source");
    let witness = g.types.id("witness");
    g.add_edge(tokens[2], source, result, 1.).unwrap();
    for (i, id) in [2, 3].into_iter().enumerate() {
        g.add_edge(result, witness, tokens[i], 1.).unwrap();
        assert_eq!(read.found(&g).unwrap(), vec![(id, 1.)]);
        assert!(read.predict(&g, &base()).unwrap()[id as usize] > base()[id as usize]);
        g.remove_edges(result, witness).unwrap();
        assert_eq!(bits(&read.predict(&g, &base()).unwrap()), bits(&base()));
    }
}

/// The seven flags as they were written in Rust before the conditions became model data (#304 at 9b4cff30), kept here
/// only as the reference the supplied data must reproduce.
fn hard_coded(
    s: &crate::selected_read::SelectedRead,
    g: &Graph,
    base: &[f64],
    found: &[(u32, f64)],
) -> usize {
    let scores: Vec<_> = found.iter().map(|e| base[e.0 as usize]).collect();
    let Some(&index) = crate::address::top_k(&scores, 1, |_, _| true).first() else {
        return 0;
    };
    let (id, w) = found[index];
    let best = base.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mass = found.iter().map(|e| base[e.0 as usize].exp()).sum::<f64>();
    let peak = found.iter().map(|e| e.1).fold(0., f64::max);
    let ids = g.token_sequence().unwrap();
    let recent = (ids.iter().rev().take(3)).any(|&n| {
        let form = crate::lexical::form_of(g, n).ok();
        form.and_then(|f| s.rows.row(g, f)) == Some(id)
    });
    let flags = [
        mass >= 0.1,
        base[id as usize] >= best - 5f64.ln(),
        w == peak,
        peak > 0.5,
        found.iter().any(|e| e.1 != peak),
        found.len() <= 8,
        recent,
    ];
    (flags.iter().enumerate()).fold(0, |x, (i, &yes)| x | (usize::from(yes) << i))
}

/// COMPOSE-005's supplied conditions give the cell the hard-coded flags gave, over states that set each flag both ways.
#[test]
fn the_supplied_conditions_reproduce_the_hard_coded_flags() {
    let c5 = compose_005();
    let s = selected(0.5);
    let mut seen = std::collections::BTreeSet::new();
    for ids in [&[2u32, 3, 4, 5][..], &[2, 3, 5, 2], &[4, 4, 4, 2, 3], &[5]] {
        let d = document(ids);
        let g = d.graph();
        for scale in [0.05, 0.3, 1.0, 4.0] {
            let base: Vec<f64> = base().iter().map(|b| b * scale).collect();
            let candidates: [&[(u32, f64)]; 6] = [
                &[],
                &[(2, 1.)],
                &[(2, 0.4), (3, 0.4)],
                &[(1, 0.2), (2, 0.9), (4, 0.6)],
                &[(0, 0.7), (1, 0.7), (2, 0.1), (3, 0.3), (4, 2.0), (5, 0.5)],
                &[(3, 0.6), (5, 0.6)],
            ];
            for found in candidates {
                let k = s.condition(&c5.predicates, &g, &base, found).unwrap();
                assert_eq!(
                    k,
                    hard_coded(&s, &g, &base, found),
                    "{ids:?} {scale} {found:?}"
                );
                seen.insert(k);
            }
        }
    }
    // the states are not all one cell: several flags change between them
    assert!(seen.len() > 4, "{seen:?}");
}

/// The row index is a cache attached at load (`Sections::attach_rows`), not part of a policy, so `check` does not see
/// it; a read made without it refuses, typed, at the first form it would turn into an outcome.
#[test]
fn a_read_without_its_row_index_refuses_at_its_first_word() {
    let d = document(&FACTS);
    let r = read(&[(Evidence::SharedOnce, 2.)], 0.5);
    let mut bare = r.clone();
    bare.rows = Default::default();
    assert!(bare.check(WIDTH).is_ok());
    assert!(bare.write_selection(&mut d.graph_mut()).is_err());
    r.write_selection(&mut d.graph_mut()).unwrap();
    let g = d.graph();
    let mut s = selected(0.5);
    assert!(!s.found(&g).unwrap().is_empty());
    s.rows = Default::default();
    assert!(s.check(WIDTH).is_ok());
    assert!(s.found(&g).is_err());
}

/// The encoding of #304 before its conditions were model data (a bare 8 x 16 table) is not a policy: the loader refuses
/// it as an invalid selected policy, typed (`NativeRefusal::Unadmitted`), never by reading it some other way.
#[test]
fn the_old_conditional_encoding_is_not_a_policy() {
    let mut s = selected(0.5);
    s.contribution = Some(crate::selected_read::Contribution::additive(1.));
    let mut old = serde_json::to_value(&s).unwrap();
    assert!(crate::selected_read::SelectedRead::header(&old).is_some());
    let table = vec![vec![0u8; 16]; 8];
    old["contribution"]["evidence"] = json!({ "conditional": table });
    old["contribution"]["weight"] = json!("1.0");
    assert!(crate::selected_read::SelectedRead::header(&old).is_none());
}

#[test]
fn regulator_recency_uses_directed_order() {
    let d = document(&[2, 3, 4, 5]);
    let mut g = d.graph_mut();
    let s = selected(0.5);
    let c5 = compose_005();
    let recent = |g: &Graph| s.condition(&c5.predicates, g, &base(), &[(2, 1.)]).unwrap() & 64;
    assert_eq!(recent(&g), 0);
    let rel = g.types.get(qlm_wgraph::sequence::PRECEDES).unwrap();
    let ids = g.token_sequence().unwrap();
    g.remove_edges(ids[0], rel).unwrap();
    assert!(s
        .condition(&c5.predicates, &g, &base(), &[(2, 1.)])
        .is_err());
    g.add_edge(ids[3], rel, ids[0], 1.).unwrap();
    assert_eq!(recent(&g), 64);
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
                bits(&writer.predict(g, &base()).unwrap()),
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
#[path = "tests/declared_order.rs"]
mod declared_order;
#[path = "tests/declared_shared.rs"]
mod declared_shared;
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
