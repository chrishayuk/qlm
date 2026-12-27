//! Several members in one read: one mixture of their decisions over the row below.
use super::tests::{base, decide, document, libraries, member, operation, policy, rows};
use super::tests::{FOLLOWER, LAST, STEPS, WIDTH};
use super::*;
use qlm_program::graph::Operation;

/// Always the declared symbol 1 (the word "3"), after reading the last Token.
fn named() -> Operation {
    let rules = FOLLOWER.replace("READ r1 r4 GOTO done", "WRITE r1 #1 GOTO done");
    operation(&rules, STEPS)
}
/// Reads the last Token and declines.
fn decliner() -> Operation {
    let rules = "\
IF start THEN APPLY SUB r2 r0 #1 GOTO last
IF last THEN READ r3 r2 GOTO begin
IF begin THEN WRITE r1 #0 GOTO done
IF done THEN HALT GOTO odd
";
    operation(rules, STEPS)
}

/// A read of `ops`, one member each, with `lambda` and `shares`.
fn mixture(ops: &[&Operation], lambda: f64, shares: Vec<f64>) -> Result<Program, ReadError> {
    let (ids, library) = libraries(ops);
    let members = ids.into_iter().map(member).collect();
    let mut read = Program::new(policy(members, lambda, shares))?;
    read.bind(rows(), Some(&library))?;
    Ok(read)
}
fn probabilities(row: &[f64]) -> Vec<f64> {
    row.iter().map(|x| x.exp()).collect()
}
fn close(a: &[f64], b: &[f64]) {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() < 1e-15, "{i}: {x} {y}");
    }
}
fn expected(lambda: f64, decided: &[(u32, f64)]) -> Vec<f64> {
    let total: f64 = decided.iter().map(|(_, s)| s).sum();
    let mut p: Vec<f64> = probabilities(&base())
        .iter()
        .map(|b| (1.0 - lambda * total) * b)
        .collect();
    for &(w, s) in decided {
        p[w as usize] += lambda * s;
    }
    p
}
fn evidence(r: &Program, ids: &[u32]) -> (Vec<f64>, Value) {
    r.evidence(&document(ids).graph(), &base(), &mut |_, _| Ok(()))
        .unwrap()
}

#[test]
fn two_members_take_their_shares_of_the_weight() {
    let (follower, named) = (operation(FOLLOWER, STEPS), named());
    let r = mixture(&[&follower, &named], 0.8, vec![0.25, 0.75]).unwrap();
    // the follower decides 1, the named program 3
    let (row, terms) = evidence(&r, &[2, 1, 0, 2]);
    close(
        &probabilities(&row),
        &expected(0.8, &[(1, 0.25), (3, 0.75)]),
    );
    let words: Vec<&Value> = (0..2).map(|i| &terms["members"][i]["word"]).collect();
    assert_eq!(words, [&json!(1), &json!(3)]);
    assert_eq!(
        terms["shares"],
        json!([{"word": 1, "share": 0.25}, {"word": 3, "share": 0.75}])
    );
    // with no earlier use both decide the end, which is mixed like a word
    let (row, terms) = evidence(&r, &[0, 1, 2]);
    close(&probabilities(&row), &expected(0.8, &[(LAST, 1.0)]));
    assert_eq!(terms["shares"], json!([{"word": LAST, "share": 1.0}]));
}

/// Two witnesses of one word: their shares are summed for the proposal, and each stays in the evidence.
#[test]
fn members_deciding_one_word_sum_their_shares() {
    let (follower, named) = (operation(FOLLOWER, STEPS), named());
    let r = mixture(&[&follower, &named], 0.6, vec![0.5, 0.5]).unwrap();
    // the word after the first 2 is 3
    let ids = [2, 3, 0, 2];
    let (row, terms) = evidence(&r, &ids);
    close(&probabilities(&row), &expected(0.6, &[(3, 1.0)]));
    assert_eq!(terms["shares"], json!([{"word": 3, "share": 1.0}]));
    for i in 0..2 {
        assert_eq!(terms["members"][i]["word"], 3);
        assert_eq!(terms["members"][i]["share"], 0.5);
    }
    let reads = |i: usize| terms["members"][i]["reads"].clone();
    assert_ne!(reads(0), reads(1));
    assert_eq!(
        mixture::summed(r.weights(), &[Some(3), Some(3)]),
        vec![(3, 1.0)]
    );
}

#[test]
fn an_abstaining_member_leaves_its_share_with_the_row_below() {
    let (follower, decliner) = (operation(FOLLOWER, STEPS), decliner());
    let r = mixture(&[&follower, &decliner], 0.9, vec![0.4, 0.6]).unwrap();
    let (row, terms) = evidence(&r, &[2, 1, 0, 2]);
    close(&probabilities(&row), &expected(0.9, &[(1, 0.4)]));
    assert_eq!(terms["members"][1]["outcome"], ABSTAIN);
    assert_eq!(terms["members"][1]["abstention"], "declined");
    assert_eq!(terms["members"][1]["word"], Value::Null);
    assert_eq!(terms["decided"], 0.4);
    // every member abstains at a sentence end: the row is the row below, and the evidence says so
    let (row, terms) = evidence(&r, &[1, LAST]);
    assert_eq!(row, base());
    assert_eq!(terms["decided"], 0.0);
    assert_eq!(terms["shares"], json!([]));
    for i in 0..2 {
        assert!(terms["members"][i]["abstention"]["unresolved"].is_u64());
    }
}

/// A member's decision is a function of its own declaration and the Tokens: what else the read holds changes nothing.
#[test]
fn no_member_sees_another_or_the_row_below() {
    let (follower, named) = (operation(FOLLOWER, STEPS), named());
    let alone = mixture(&[&follower], 0.5, vec![1.0]).unwrap();
    let both = mixture(&[&named, &follower], 0.5, vec![0.5, 0.5]).unwrap();
    for ids in [&[2, 1, 0, 2][..], &[0, 1, 2], &[4, 4], &[1, LAST]] {
        let g = document(ids).graph().clone();
        let one = decide(&alone, &g).unwrap();
        let mut all = both.decisions(&g, &mut |_, _| Ok(())).unwrap();
        let two = all.remove(1);
        assert_eq!(
            (one.outcome, one.symbol, one.order, one.reads, one.steps),
            (two.outcome, two.symbol, two.order, two.reads, two.steps)
        );
        assert_eq!(one.trace.len(), two.trace.len());
    }
}

#[test]
fn identical_members_are_one_computation_and_refused() {
    let op = operation(FOLLOWER, STEPS);
    let (ids, _) = libraries(&[&op]);
    let twice = policy(vec![member(ids[0]), member(ids[0])], 0.5, vec![0.5, 0.5]);
    assert!(Program::new(twice).is_err());
    // the same capability over other symbols, or with other limits, is another computation
    let mut other = member(ids[0]);
    other.symbols = vec!["2".into()];
    assert!(Program::new(policy(vec![member(ids[0]), other], 0.5, vec![0.5, 0.5])).is_ok());
    let mut other = member(ids[0]);
    other.limits.trace_bits = 64;
    assert!(Program::new(policy(vec![member(ids[0]), other], 0.5, vec![0.5, 0.5])).is_ok());
}

#[test]
fn a_member_whose_id_does_not_resolve_is_refused_at_bind() {
    let (follower, named) = (operation(FOLLOWER, STEPS), named());
    let (ids, _) = libraries(&[&follower, &named]);
    let (_, only_follower) = libraries(&[&follower]);
    let both = policy(ids.into_iter().map(member).collect(), 0.5, vec![0.5, 0.5]);
    let mut read = Program::new(both).unwrap();
    assert!(read.bind(rows(), Some(&only_follower)).is_err());
    assert!(read.bound.is_none());
    assert!(read.predict(&document(&[1]).graph(), &base()).is_err());
}

/// The fit's closed form gives the probability the mixed row gives.
#[test]
fn the_fits_probability_is_the_rows() {
    let (follower, named, decliner) = (operation(FOLLOWER, STEPS), named(), decliner());
    let r = mixture(&[&follower, &named, &decliner], 0.7, vec![0.2, 0.3, 0.5]).unwrap();
    for ids in [&[2, 1, 0, 2][..], &[2, 3, 0, 2], &[0, 1, 2], &[1, LAST]] {
        let g = document(ids).graph().clone();
        let reading = r.read(&g, &base(), &mut |_, _| Ok(())).unwrap();
        let decided: Vec<Option<u32>> = reading
            .decisions
            .iter()
            .map(|d| d.outcome.decided())
            .collect();
        for target in 0..WIDTH as u32 {
            let hits: Vec<Option<bool>> = decided.iter().map(|d| d.map(|w| w == target)).collect();
            let b = base()[target as usize].exp();
            let p = mixture::probability(r.weights(), &hits, b);
            let q = reading.mixed.row[target as usize].exp();
            assert!((p - q).abs() < 1e-15, "{ids:?} {target}: {p} {q}");
        }
    }
}

#[test]
fn every_members_trace_is_charged() {
    let (follower, named) = (operation(FOLLOWER, STEPS), named());
    let one = mixture(&[&follower], 0.5, vec![1.0]).unwrap();
    let two = mixture(&[&follower, &named], 0.5, vec![0.5, 0.5]).unwrap();
    let frame = (named.data + named.constants.len()) as u64;
    let index = (WIDTH.div_ceil(2) + 1) as u64;
    assert_eq!(
        two.held() - one.held(),
        frame + index + MAX_LIMITS.trace_bits.div_ceil(64)
    );
    let g = document(&[2, 1]).graph().clone();
    let (allowance, _) = two.requirements();
    let held = two.physical(&g).held;
    assert!(held <= 2 * allowance.held_per_token + WIDTH as u64 * allowance.held_per_width);
    assert!(two.work() > one.work());
}
