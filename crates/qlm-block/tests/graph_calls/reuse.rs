use super::*;

#[test]
fn only_same_parent_resolution_is_shared_during_arrival() {
    let c = reissue(variant("branch-control"));
    // Original final-push charges at 4b15b049. Keep the complete chain as
    // a distinct-parent control. Repetition can change the live target.
    for (facts, original, saved) in [
        ("", 651, 0),
        ("B G ", 683, 0),
        ("B G B C ", 713, 9),
        ("B G G H H C ", 750, 0),
        ("B G B G B G B G ", 795, 45),
    ] {
        let (mut s, t) = opening(&c, 24);
        append(&mut s, &t, &format!("D F {facts}F"));
        assert_eq!(waits(&s).demands.len(), 1);
        let before = s.step_costs();
        append(&mut s, &t, "A");
        assert!(waits(&s).demands.is_empty());
        let after = s.step_costs();
        assert_eq!(
            after.nodes_read_bound - before.nodes_read_bound,
            original - saved,
            "{facts}"
        );
        assert_eq!(after.work - before.work, 2);
        assert!(after.held_bound_peak <= 204);
        let evidence = receipts(&s);
        let row = scores(&mut s, 1);
        let (mut cold, t) = opening(&c, 24);
        append(&mut cold, &t, &format!("D F {facts}F A"));
        assert_eq!(receipts(&cold), evidence);
        assert_eq!(scores(&mut cold, 1), row);
    }
}

#[test]
fn a_replaced_value_cannot_bind_until_it_is_reintroduced() {
    let c = reissue(variant("branch-control"));
    let (mut s, t) = opening(&c, 24);
    append(&mut s, &t, "D F B G B C");
    let before = (s.record(), s.step_costs(), receipts(&s));
    let old = t.encode("G").unwrap()[0];
    assert!(s
        .push_unscored_from(old, Observed)
        .unwrap_err()
        .contains("no eligible key"));
    assert_eq!(before, (s.record(), s.step_costs(), receipts(&s)));
    append(&mut s, &t, "B G G H F A");
    assert!(waits(&s).demands.is_empty());
    scores(&mut s, 1);
}

#[test]
fn reuse_preserves_the_original_tight_arrival_budget() {
    let c = reissue(variant("branch-control"));
    let (mut s, t) = opening(&c, 24);
    append(&mut s, &t, "D F B G B G");
    let word = t.encode("B").unwrap()[0];
    let before = (s.record(), s.step_costs(), receipts(&s));
    let mut al = s.allowance();
    // 24 token slots and 13 outputs. The two adjacent attainable
    // scratch limits bracketing this push on 4b15b049 are 163 and 165.
    al.held_per_row_value = 0;
    al.held_per_token = 3;
    al.held_per_width = 7;
    s = s.with_allowance(al);
    assert!(s.push_unscored_from(word, Observed).is_err());
    assert_eq!(before, (s.record(), s.step_costs(), receipts(&s)));
    al.held_per_token = 2;
    al.held_per_width = 9;
    s = s.with_allowance(al);
    s.push_unscored_from(word, Observed).unwrap();
    assert!(s.replay_difference().unwrap().is_none());
}

#[test]
fn a_cancelled_load_never_polls_the_caller_again() {
    // Test a one-shot cancellation signal, including during a nested
    // memory read. No probe of the caller is permitted during unwinding.
    let c = reissue(variant("branch-control"));
    let ready = || {
        let (mut s, t) = opening(&c, 24);
        append(&mut s, &t, "D F B G B G B G B G F");
        (s, t.encode("A").unwrap()[0])
    };
    let (mut expected, word) = ready();
    let calls = std::cell::Cell::new(0);
    expected
        .push_unscored_cancellable(word, Some(Observed), &|| {
            calls.set(calls.get() + 1);
            false
        })
        .unwrap();
    assert!(calls.get() > 1);
    let snapshot = |s: &Session| {
        (
            s.record(),
            s.step_costs(),
            receipts(s),
            s.last_writes().clone(),
        )
    };
    let completed = snapshot(&expected);
    let distribution = scores(&mut expected, 1);
    for stop in 1..=calls.get() {
        let (mut s, _) = ready();
        let before = snapshot(&s);
        let at = std::cell::Cell::new(0);
        assert!(s
            .push_unscored_cancellable(word, Some(Observed), &|| {
                at.set(at.get() + 1);
                at.get() == stop
            })
            .is_err());
        assert_eq!(at.get(), stop);
        assert_eq!(snapshot(&s), before);
        assert!(!s.broken());
        s.push_unscored_from(word, Observed).unwrap();
        assert_eq!(snapshot(&s), completed);
        assert_eq!(scores(&mut s, 1), distribution);
        assert!(s.replay_difference().unwrap().is_none());
    }
}
