use super::*;

fn session() -> ValueReadSession {
    ValueReadSession::new(ValueReadConfig {
        vocab: SpellVocab::new(4, 0, vec!['1', '2', '?'], 2).unwrap(),
        base_words: Arc::new([("-".to_owned(), 1), ("1".to_owned(), 2)].into()),
        end: 3,
        sign: "-".into(),
        min_lam: 0.25,
        post_mu: 0.4,
    })
    .unwrap()
}

// Independent reconstruction of the old two-session path. Keep every
// duplicate in the conditional distribution and compare EOW support
// independently of whether a posterior is still active.
#[test]
fn resumed_support_and_character_mass_match_the_word_start() {
    let mut start = session();
    let base = start.config().vocab.clone();
    let row = vec![-(base.len() as f64).ln(); base.len()];
    for lam in [0.2, 0.25, 0.8] {
        let offered = ValueRead {
            lam,
            values: vec![
                ("1".into(), 0.2),
                ("12".into(), 0.2),
                ("-21".into(), 0.1),
                ("12".into(), 0.1),
                ("22".into(), 0.4),
            ],
        };
        for continued in [false, true] {
            let fallback = ValueRead {
                lam: 1.,
                values: vec![("invalid".into(), 1.)],
            };
            let given = if continued { &fallback } else { &offered };
            start.set_state(ValueReadState {
                cont: continued.then(|| offered.clone()),
                ..Default::default()
            });
            let (_, values, _) = start.spelled_values(given).unwrap();
            start.set_support(None, given).unwrap();
            for text in ["", "1", "12", "22", "21", "212"] {
                for posterior in [None, Some(0.), Some(0.6)] {
                    let mut old = session();
                    old.set_state(ValueReadState {
                        spell: Some(text.into()),
                        num: posterior.map(|p| (p, values.clone())),
                        ..Default::default()
                    });
                    old.take_support(&start);
                    let mut new = start.clone();
                    new.support_values.insert("212".into());
                    new.support_ids.insert(3);
                    new.resume_spelling(given, posterior, || text.into())
                        .unwrap();
                    assert_eq!(new.state(), old.state());
                    assert_eq!(new.support_values, old.support_values);
                    assert_eq!(new.support_ids, old.support_ids);
                    let bits = |s: &mut ValueReadSession, read: &ValueRead| {
                        s.next_log_probs(&row, None, read)
                            .unwrap()
                            .into_iter()
                            .map(f64::to_bits)
                            .collect::<Vec<_>>()
                    };
                    assert_eq!(bits(&mut new, given), bits(&mut old, given));
                    for s in [&mut old, &mut new] {
                        s.push(base.eow_id(), &row, given).unwrap();
                        assert_eq!(s.answered(), lam >= 0.25 && matches!(text, "12" | "22"));
                    }
                    assert_eq!(new.state(), old.state());
                    // EOW consumed the sign continuation. A new word
                    // now validates the caller's offer in its own right.
                    if continued {
                        let err = new.next_log_probs(&row, None, given).unwrap_err();
                        assert_eq!(err, old.next_log_probs(&row, None, given).unwrap_err());
                        assert!(err.contains("outside spelling alphabet"));
                    }
                    let empty = ValueRead::default();
                    assert_eq!(bits(&mut new, &empty), bits(&mut old, &empty));
                }
            }
        }
    }
}

#[test]
fn invalid_offer_refuses_before_prefix_or_support_changes() {
    let mut s = session();
    s.support_ids.insert(1);
    s.support_values.insert("12".into());
    for text in ["2é", "-2é"] {
        let bad = ValueRead {
            lam: 0.5,
            values: vec![(text.into(), 1.)],
        };
        for cont in [None, Some(bad.clone())] {
            s.cont = cont;
            let before = s.clone();
            let err = s
                .resume_spelling(&bad, None, || panic!("read prefix before admission"))
                .unwrap_err();
            assert_eq!(err, before.spelled_values(&bad).unwrap_err());
            assert_eq!(s.state(), before.state());
            assert_eq!(s.support_ids, before.support_ids);
            assert_eq!(s.support_values, before.support_values);
        }
    }
}
