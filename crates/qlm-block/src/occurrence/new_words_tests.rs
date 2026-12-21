use super::*;
use crate::compose::Document;
use crate::lexical::{write_occurrence, FormLimits, LexicalIdentity};
use crate::word_associations::{Parts, Related};
use qlm_wgraph::StateBudgets;

const UNKNOWN_ID: u32 = 4;
const END: u32 = 5;
const WIDTH: usize = 6;

/// Words 0 and 1 are evidence, word 3 is too frequent to be; two classes.
fn table() -> WordAssociations {
    let entry = |row, lift| Related {
        row,
        stories: 3,
        lift,
    };
    WordAssociations::new(Parts {
        limit: 8,
        unknown: Some(UNKNOWN_ID),
        class: vec![0, 0, 1, 1, 0],
        class_lift: vec![0.1, 0.2, 0.3, 0.4],
        evidence: vec![true, true, true, false, false],
        starts: vec![0, 1, 2, 2, 2, 2],
        entries: vec![entry(2, 1.0), entry(3, -0.5)],
    })
    .unwrap()
}

fn read(clues: &[(Clue, f64)]) -> NewWords {
    let one = |&(evidence, weight): &(Clue, f64)| Weighted {
        evidence,
        scale: 1.0,
        weight,
    };
    NewWords {
        version: VERSION,
        text: crate::spell::SENTENCES_1.into(),
        width: WIDTH,
        unknown: Some(UNKNOWN_ID),
        max_tokens: 16,
        newest: 1,
        combine: Combine::Mean,
        clues: clues.iter().map(one).collect(),
        data: Data::new(vec![1.0, 2.0, 3.0, 4.0, 0.0, 0.5], table().into()).into(),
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
            let limits = FormLimits::for_document(ids.len());
            write_occurrence(&mut g, token, &LexicalIdentity::entry(t), limits).unwrap();
        }
    }
    d
}

fn base() -> Vec<f64> {
    [0.1, 0.2, 0.05, 0.25, 0.3, 0.1_f64].map(f64::ln).to_vec()
}

#[test]
fn only_new_words_move_and_they_keep_their_mass() {
    let r = read(&Clue::ALL.map(|c| (c, 0.7)));
    for ids in [&[0][..], &[0, END, 1], &[0, END, 3, UNKNOWN_ID]] {
        let row = r.predict(&document(ids).graph(), &base()).unwrap();
        let (mut before, mut after) = (0.0, 0.0);
        for i in 0..WIDTH {
            let kept = ids.contains(&(i as u32)) || [UNKNOWN_ID, END].contains(&(i as u32));
            if kept {
                assert_eq!(row[i].to_bits(), base()[i].to_bits(), "{ids:?} {i}");
            } else {
                before += base()[i].exp();
                after += row[i].exp();
            }
        }
        assert!((before - after).abs() < 1e-14, "{ids:?}");
        let whole: f64 = row.iter().map(|x| x.exp()).sum();
        assert!((whole - 1.0).abs() < 1e-14, "{ids:?}");
        assert_ne!(row, base(), "{ids:?}");
    }
}

#[test]
fn a_document_without_evidence_leaves_the_row_untouched() {
    let r = read(&Clue::ALL.map(|c| (c, 0.7)));
    for ids in [&[][..], &[END], &[3, END, 3], &[UNKNOWN_ID]] {
        let row = r.predict(&document(ids).graph(), &base()).unwrap();
        assert_eq!(row, base(), "{ids:?}");
    }
}

#[test]
fn no_weight_gives_the_base_back_and_a_used_up_vocabulary_is_untouched() {
    let none = read(&[(Clue::Earlier, 0.0)]);
    let row = none.predict(&document(&[0, END]).graph(), &base()).unwrap();
    assert!(row.iter().zip(base()).all(|(a, b)| (a - b).abs() < 1e-14));
    let r = read(&[(Clue::Rarity, 2.0)]);
    let all = document(&[0, 1, 2, 3]);
    assert_eq!(r.predict(&all.graph(), &base()).unwrap(), base());
}

#[test]
fn each_word_is_evidence_once_in_the_sentence_it_is_in() {
    let r = read(&Clue::ALL.map(|c| (c, 1.0)));
    // 3 is too frequent to be evidence; 0 comes twice; the unknown word has no identity
    let d = document(&[0, 3, 0, END, 1, UNKNOWN_ID, END, 0]);
    let found = r.words(&d.graph()).unwrap();
    assert_eq!(r.outcomes(&found, &base()), [2]);
    assert_eq!(found.this_sentence, [0]);
    assert_eq!(found.earlier, [0, 1]);
    assert_eq!(found.witnesses[&0].len(), 3);
    assert_eq!(found.witnesses[&1].len(), 1);
    assert_eq!(found.unresolved.len(), 1);
    // the shared contract finds the same words, as forms, each with the same share
    let clue = Clue::Earlier;
    let at = EvidenceWords { read: &r, clue }.scores(&d.graph()).unwrap();
    let want: Vec<_> = [0, 1].map(|w| (found.forms[&w], 0.5)).to_vec();
    assert_eq!(at, want);
    let shares = r.shares(&d.graph()).unwrap();
    assert_eq!(shares, r.shares_of(&[0], &[0, 1]));
    assert_eq!(shares[&Clue::Newest], [(1, 1.0)]);
}

#[test]
fn the_clues_are_the_tables_values() {
    let r = read(&Clue::ALL.map(|c| (c, 1.0)));
    let v = (r.values(&[2, 3], &r.shares_of(&[0], &[0, 1]), &base())).unwrap();
    let close = |a: &[f64], b: [f64; 2]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-15);
    assert!(close(&v[0], [0.05_f64.ln(), 0.25_f64.ln()]));
    assert!(close(&v[1], [3.0, 4.0]));
    assert!(close(&v[2], [0.0, 1.0]));
    // 0 to 2 has an entry; every other pair here has its classes' lift, but 1 to 3 has an entry
    assert!(close(&v[3], [1.0, 0.2]));
    assert!(close(&v[4], [(1.0 + 0.2) / 2.0, (0.2 - 0.5) / 2.0]));
    assert!(close(&v[5], [0.2, -0.5]));
    let none = (r.values(&[2, 3], &r.shares_of(&[], &[]), &base())).unwrap();
    assert!(close(&none[3], [0.0; 2]) && close(&none[4], [0.0; 2]));
}

#[test]
fn a_policy_without_its_data_or_with_a_broken_one_is_refused() {
    let good = read(&[(Clue::Earlier, 1.0)]);
    assert!(good.check(WIDTH).is_ok());
    let text = serde_json::to_value(&good).unwrap();
    let back = NewWords::header(&text).unwrap();
    assert!(back.check(WIDTH).is_err(), "its data come from the arrays");
    type Change = fn(&mut NewWords);
    let changes: [Change; 7] = [
        |r| r.version = 3,
        |r| r.max_tokens = 0,
        |r| r.newest = 0,
        |r| r.clues.clear(),
        |r| r.clues.push(r.clues[0].clone()),
        |r| r.clues[0].scale = 0.0,
        |r| r.unknown = None,
    ];
    for (i, change) in changes.into_iter().enumerate() {
        let mut r = good.clone();
        change(&mut r);
        assert!(r.check(WIDTH).is_err(), "{i}");
    }
    assert!(good.check(WIDTH + 1).is_err());
    let d = document(&[0; 17]);
    assert!(matches!(good.words(&d.graph()), Err(ReadError::TokenLimit)));
}
