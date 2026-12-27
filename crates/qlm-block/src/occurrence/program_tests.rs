use super::*;
use crate::compose::Document;
use crate::lexical::Rows;
use crate::lexical::{form_of, write_occurrence, FormLimits, LexicalIdentity, FORM};
use qlm_program::capability::Library;
use qlm_program::lower::{lower, Exit, Frame};
use qlm_program::parse_rules;
use qlm_step::ParseLimits;
use qlm_store::Reg;
use qlm_wgraph::StateBudgets;

pub(super) const WIDTH: usize = 6;
pub(super) const LAST: u32 = WIDTH as u32 - 1;
pub(super) const STEPS: u64 = 100;
/// The word after the first earlier use of the last word, or the end of the document when there is none.
pub(super) const FOLLOWER: &str = "\
IF start THEN APPLY SUB r2 r0 #1 GOTO last
IF last THEN READ r3 r2 GOTO begin
IF begin THEN WRITE r4 #0 GOTO at
IF at [r4 < r2] THEN READ r5 r4 GOTO same
IF at [r4 = r2] THEN HALT GOTO none
IF same [r5 < r3] THEN APPLY ADD r4 r4 #1 GOTO at
IF same [r5 = r3] THEN APPLY ADD r4 r4 #1 GOTO found
IF same [r5 > r3] THEN APPLY ADD r4 r4 #1 GOTO at
IF found THEN READ r1 r4 GOTO done
IF done THEN HALT GOTO answer
";

pub(super) fn operation(rules: &str, steps: u64) -> Operation {
    let limits = ParseLimits {
        max_literal_chars: 8,
    };
    let frame = Frame {
        registers: 6,
        inputs: &[Reg(0)],
        outputs: &[Reg(1)],
        steps,
    };
    let exits = [("none", 0), ("answer", 1), ("odd", 2)].map(|(label, code)| Exit { label, code });
    lower(&parse_rules(rules, limits).unwrap(), "start", frame, &exits).unwrap()
}
pub(super) fn member(capability: Id) -> Member {
    Member {
        capability,
        symbols: vec!["3".into()],
        limits: MAX_LIMITS,
    }
}
pub(super) fn policy(members: Vec<Member>, lambda: f64, shares: Vec<f64>) -> Policy {
    Policy {
        text: crate::spell::SENTENCES_1.into(),
        width: WIDTH,
        max_tokens: 16,
        members,
        weights: Weights { lambda, shares },
    }
}
fn library(op: &Operation) -> (Id, ModelLibrary) {
    let (ids, library) = libraries(&[op]);
    (ids[0], library)
}
pub(super) fn libraries(ops: &[&Operation]) -> (Vec<Id>, ModelLibrary) {
    let mut library = Library::new();
    let ids = ops.iter().map(|op| library.insert(op).unwrap()).collect();
    (ids, ModelLibrary::new(library).unwrap())
}
pub(super) fn rows() -> Arc<Rows> {
    crate::lexical::closed_rows((0..LAST).map(|t| t.to_string()).collect())
}
fn bound(op: &Operation, change: impl Fn(&mut Policy)) -> Result<Program, ReadError> {
    let (id, library) = library(op);
    let mut policy = policy(vec![member(id)], 0.75, vec![1.0]);
    change(&mut policy);
    let mut read = Program::new(policy)?;
    read.bind(rows(), Some(&library))?;
    Ok(read)
}
fn follower() -> Program {
    bound(&operation(FOLLOWER, STEPS), |_| ()).unwrap()
}
pub(super) fn document(ids: &[u32]) -> Document {
    let mut d = Document::new(StateBudgets {
        max_nodes: 64,
        max_edges: 64,
        max_dense_values: 0,
    });
    for &t in ids {
        d.push(t).unwrap();
        let mut g = d.graph_mut();
        let token = g.current().unwrap();
        let word = match t {
            LAST => LexicalIdentity::end(),
            t => LexicalIdentity::word(&t.to_string()),
        };
        write_occurrence(&mut g, token, &word, FormLimits::for_document(16, 16)).unwrap();
    }
    d
}
pub(super) fn base() -> Vec<f64> {
    [0.1, 0.2, 0.05, 0.25, 0.3, 0.1_f64].map(f64::ln).to_vec()
}
pub(super) fn decide(r: &Program, g: &Graph) -> Result<Decision, ReadError> {
    let mut all = r.decisions(g, &mut |_, _| Ok(()))?;
    Ok(all.remove(0))
}
fn outcome(r: &Program, g: &Graph) -> Result<Outcome, ReadError> {
    decide(r, g).map(|d| d.outcome)
}
fn word(r: &Program, g: &Graph) -> Result<u32, ReadError> {
    outcome(r, g).map(|o| o.decided().expect("a decision"))
}
fn refusal(r: &Program, g: &Graph) -> Refusal {
    match word(r, g) {
        Err(ReadError::Program(refusal)) => refusal,
        other => panic!("{other:?}"),
    }
}

#[test]
fn the_decided_word_takes_its_weight_over_the_row_below() {
    let r = follower();
    for (ids, want) in [
        (&[2, 1, 0, 2][..], 1),
        (&[0, 3, 0], 3),
        (&[0, 1, 2], LAST),
        (&[4, 4], 4),
    ] {
        let d = document(ids);
        let row = r.predict(&d.graph(), &base()).unwrap();
        for (i, (after, before)) in row.iter().zip(base()).enumerate() {
            let taken = if i as u32 == want { 0.75 } else { 0.0 };
            assert!(
                (after.exp() - (taken + 0.25 * before.exp())).abs() < 1e-15,
                "{ids:?} {i}"
            );
        }
        let (shown, terms) = (r.evidence(&d.graph(), &base(), &mut |_, _| Ok(()))).unwrap();
        assert_eq!(shown, row);
        let one = &terms["members"][0];
        assert_eq!(one["word"], want);
        assert_eq!(one["outcome"], if want == LAST { END } else { EMIT });
        assert_eq!(one["reads"][0], ids.len() - 1);
        assert_eq!(one["occurrences"].as_array().unwrap().len(), ids.len());
        assert_eq!(terms["shares"], json!([{"word": want, "share": 1.0}]));
        assert_eq!(
            (terms["lambda"].as_f64(), terms["decided"].as_f64()),
            (Some(0.75), Some(1.0))
        );
    }
}

/// The same Tokens, words and forms: only the links that say which Token follows which are changed.
#[test]
fn only_the_order_links_decide_the_follower() {
    let r = follower();
    let d = document(&[0, 1, 2, 3, 0]);
    let mut g = d.graph_mut();
    assert_eq!(word(&r, &g), Ok(1));
    let t = g.token_sequence().unwrap();
    let rel = g.types.get(qlm_wgraph::sequence::PRECEDES).unwrap();
    // 0 1 2 3 0 becomes 0 2 1 3 0
    let relink = |g: &mut Graph, order: [usize; 5]| {
        for &n in &t {
            g.remove_edges(n, rel).unwrap();
        }
        for pair in order.windows(2) {
            g.add_edge(t[pair[0]], rel, t[pair[1]], 1.).unwrap();
        }
    };
    relink(&mut g, [0, 2, 1, 3, 4]);
    assert_eq!(word(&r, &g), Ok(2));
    relink(&mut g, [0, 1, 2, 3, 4]);
    assert_eq!(word(&r, &g), Ok(1));
}

/// Two occurrences are one symbol because they share a form, not because their Tokens hold one number.
#[test]
fn a_symbol_is_the_form_and_not_the_number() {
    let r = follower();
    let d = document(&[0, 1, 2, 3, 0]);
    let mut g = d.graph_mut();
    let t = g.token_sequence().unwrap();
    let rel = g.types.get(FORM).unwrap();
    let two = form_of(&g, t[2]).unwrap();
    g.remove_edges(t[4], rel).unwrap();
    g.add_edge(t[4], rel, two, 1.).unwrap();
    assert_eq!(word(&r, &g), Ok(3));
    // without an identity the occurrence is an abstention when it is demanded, and the row is the row below
    g.remove_edges(t[4], rel).unwrap();
    let declined = Outcome::Abstain(Abstention::Unresolved(t[4]));
    assert_eq!(outcome(&r, &g), Ok(declined));
    assert_eq!(r.predict(&g, &base()).unwrap(), base());
    let zero = form_of(&g, t[0]).unwrap();
    g.add_edge(t[4], rel, zero, 1.).unwrap();
    assert_eq!(word(&r, &g), Ok(1));
    // and is no obstacle when it is not: the first use is found before the third Token is read
    g.remove_edges(t[2], rel).unwrap();
    assert_eq!(word(&r, &g), Ok(1));
}

#[test]
fn a_fault_is_refused_and_never_the_base_row() {
    let d = document(&[2, 1, 0, 2]);
    let g = d.graph();
    let steps = decide(&follower(), &g).unwrap().steps;
    // the rules' HALT is a step of the allowance and not of the work
    let within = |steps| bound(&operation(FOLLOWER, steps), |_| ()).unwrap();
    assert_eq!(word(&within(steps), &g), Ok(1));
    assert!(matches!(
        refusal(&within(steps - 1), &g),
        Refusal::Failed(_)
    ));
    for short in [
        |l: &mut Limits| l.result_bits = 1,
        |l: &mut Limits| l.work_bits = 1,
        |l: &mut Limits| l.store_bits = 1,
        |l: &mut Limits| l.trace_bits = 1,
    ] {
        let r = bound(&operation(FOLLOWER, STEPS), |p| {
            short(&mut p.members[0].limits)
        })
        .unwrap();
        assert!(matches!(refusal(&r, &g), Refusal::Failed(_)));
    }
    // no Token: the program reads outside the document
    assert!(matches!(
        refusal(&follower(), &document(&[]).graph()),
        Refusal::Failed(_)
    ));
    // a sentence end has no symbol: demanding one abstains
    let ended = document(&[1, LAST]);
    let end = ended.graph().token_sequence().unwrap()[1];
    let unresolved = Outcome::Abstain(Abstention::Unresolved(end));
    assert_eq!(outcome(&follower(), &ended.graph()), Ok(unresolved));
    // an outcome and a symbol that are not a declared pair
    let last = "IF done THEN HALT GOTO answer";
    for (from, to) in [
        (last, "IF done THEN HALT GOTO odd"),
        (last, "IF done THEN HALT GOTO none"),
        ("READ r1 r4 GOTO done", "WRITE r1 #0 GOTO done"),
        ("READ r1 r4 GOTO done", "WRITE r1 #9 GOTO done"),
        ("READ r1 r4 GOTO done", "WRITE r1 #-1 GOTO done"),
    ] {
        let r = bound(&operation(&FOLLOWER.replace(from, to), STEPS), |_| ()).unwrap();
        assert!(
            matches!(refusal(&r, &g), Refusal::Undeclared { .. }),
            "{to}"
        );
    }
    // the declared third outcome: the program ran and declined
    let declines = FOLLOWER
        .replace(last, "IF done THEN HALT GOTO odd")
        .replace("READ r1 r4 GOTO done", "WRITE r1 #0 GOTO done");
    let r = bound(&operation(&declines, STEPS), |_| ()).unwrap();
    assert_eq!(outcome(&r, &g), Ok(Outcome::Abstain(Abstention::Declined)));
    assert_eq!(r.predict(&g, &base()).unwrap(), base());
    let long = document(&[1; 17]);
    assert_eq!(word(&follower(), &long.graph()), Err(ReadError::TokenLimit));
}

#[test]
fn undeclared_policies_and_programs_are_refused() {
    let op = operation(FOLLOWER, STEPS);
    let changes: [fn(&mut Policy); 15] = [
        |p| p.text = "other/1".into(),
        |p| p.width = 2,
        |p| p.max_tokens = 0,
        |p| p.max_tokens = MAX_TOKENS + 1,
        |p| p.weights.lambda = 1.0,
        |p| p.weights.lambda = 0.0,
        |p| p.weights.lambda = f64::NAN,
        |p| p.weights.shares = vec![0.5],
        |p| p.weights.shares = vec![1.0, 0.0],
        |p| p.weights.shares = vec![f64::INFINITY],
        |p| p.members[0].symbols.push("3".into()),
        |p| p.members[0].limits.trace_bits = 0,
        |p| p.members[0].limits.result_bits = MAX_LIMITS.result_bits + 1,
        |p| p.members.clear(),
        |p| {
            p.members = vec![p.members[0].clone(); MAX_MEMBERS + 1];
            p.weights.shares = vec![1.0 / (MAX_MEMBERS + 1) as f64; MAX_MEMBERS + 1];
        },
    ];
    for (i, change) in changes.into_iter().enumerate() {
        assert!(bound(&op, change).is_err(), "{i}");
    }
    assert!(bound(&op, |p| p.members[0].symbols = vec!["9".into()]).is_err());
    // a decision no longer needs more than half the mass
    for lambda in [0.5, 0.1, 1e-9] {
        assert!(
            bound(&op, |p| p.weights.lambda = lambda).is_ok(),
            "{lambda}"
        );
    }
    // a program that reads nothing, and one allowed too many steps
    let blind = "IF start THEN WRITE r1 #0 GOTO done\nIF done THEN HALT GOTO none";
    assert!(bound(&operation(blind, STEPS), |_| ()).is_err());
    assert!(bound(&operation(FOLLOWER, MAX_STEPS), |_| ()).is_err());
    assert!(bound(&operation(FOLLOWER, MAX_STEPS - 1), |_| ()).is_ok());
    let (id, _) = library(&op);
    let (_, other) = library(&operation(FOLLOWER, STEPS + 1));
    let read = Program::new(policy(vec![member(id)], 0.75, vec![1.0])).unwrap();
    assert!(read.operations(Some(&other)).is_err() && read.operations(None).is_err());
    // unbound, it does not run
    assert!(read.predict(&document(&[1]).graph(), &base()).is_err());
}

/// A policy has one spelling, which leaves out what is bound at load.
#[test]
fn a_policy_reads_back_from_its_one_spelling() {
    let read = follower();
    let value = serde_json::to_value(&read).unwrap();
    let mut back = Program::header(&value).unwrap();
    assert_eq!(serde_json::to_value(&back).unwrap(), value);
    let (_, library) = library(&operation(FOLLOWER, STEPS));
    back.bind(read.bound.as_ref().unwrap().rows.clone(), Some(&library))
        .unwrap();
    assert_eq!(back.content(), read.content());
    assert_eq!(
        value["weights"],
        json!({"lambda": "0.75", "shares": ["1.0"]})
    );
    let capability = value["members"][0]["capability"]
        .as_str()
        .unwrap()
        .to_uppercase();
    for (k, v) in [
        ("weights", json!({"lambda": "0.750", "shares": ["1.0"]})),
        ("weights", json!({"lambda": "0.75", "shares": ["1"]})),
        ("weights", json!({"lambda": 0.75, "shares": ["1.0"]})),
        ("weight", json!("0.75")),
        (
            "members",
            json!([{"capability": capability, "symbols": ["3"], "limits": value["members"][0]["limits"]}]),
        ),
        ("version", json!(4)),
        ("bound", json!(null)),
    ] {
        let mut other = value.clone();
        other[k] = v;
        assert!(Program::header(&other).is_none(), "{k}");
    }
}

/// The same declaration over a vocabulary in another order decides with other rows, so it is another policy.
#[test]
fn one_content_id_never_covers_two_decisions() {
    // the word after the first use is always the declared symbol
    let named = FOLLOWER.replace("READ r1 r4 GOTO done", "WRITE r1 #1 GOTO done");
    let op = operation(&named, STEPS);
    let read = bound(&op, |_| ()).unwrap();
    let mut other = Program::new(policy(vec![member(library(&op).0)], 0.75, vec![1.0])).unwrap();
    let words = ["0", "1", "2", "4", "3"].map(String::from).to_vec();
    let rows = crate::lexical::closed_rows(words);
    other.bind(rows, Some(&library(&op).1)).unwrap();
    let d = document(&[2, 1, 0, 2]);
    assert_eq!(word(&read, &d.graph()), Ok(3));
    assert_eq!(word(&other, &d.graph()), Ok(4));
    assert_ne!(read.content(), other.content());
    assert_eq!(read.content(), bound(&op, |_| ()).unwrap().content());
    // the weights are part of what decides the row
    assert_ne!(
        read.content(),
        bound(&op, |p| p.weights.lambda = 0.5).unwrap().content()
    );
}

/// A decision takes its share of the mass and no more: with a small weight the row below can still lead.
#[test]
fn a_decision_takes_its_share_and_need_not_be_first() {
    let r = bound(&operation(FOLLOWER, STEPS), |p| p.weights.lambda = 0.25).unwrap();
    let mut certain = vec![f64::NEG_INFINITY; WIDTH];
    certain[0] = 0.0;
    let d = document(&[2, 1, 0, 2]);
    let row = r.predict(&d.graph(), &certain).unwrap();
    assert_eq!(row[1].exp(), 0.25);
    assert_eq!(row[0].exp(), 0.75);
    // a row below that is no distribution is mixed as given, not refused
    let mut heavy = certain.clone();
    heavy[0] = 1.0;
    assert!(r.predict(&d.graph(), &heavy).is_ok());
}

#[test]
fn the_callers_cancellation_stops_the_run_at_every_step() {
    let r = follower();
    let d = document(&[2, 1, 0, 2]);
    let g = d.graph();
    let mut asked = 0;
    let whole = r
        .predict_metered(&g, &base(), &mut |_, _| {
            asked += 1;
            Ok(())
        })
        .unwrap();
    assert!(asked > decide(&r, &g).unwrap().steps);
    for why in [EligibilityError::Cancelled, EligibilityError::Budget] {
        for cut in 0..asked {
            let mut seen = 0;
            let mut meter = |_, _| {
                seen += 1;
                (seen <= cut).then_some(()).ok_or(why)
            };
            let stopped = Err(ReadError::Program(Refusal::Stopped(why)));
            assert_eq!(r.predict_metered(&g, &base(), &mut meter), stopped, "{cut}");
            // once stopped, the caller is not asked again
            assert_eq!(seen, cut + 1);
        }
    }
    assert_eq!(r.predict(&g, &base()).unwrap(), whole);
    let refused = r.evidence(&g, &base(), &mut |_, _| Err(EligibilityError::Cancelled));
    assert!(refused.is_err());
    let refused = r.apply_metered(&g, 0, 0, &base(), &mut |_, _| {
        Err(EligibilityError::Cancelled)
    });
    assert!(refused.is_err());
}

#[test]
fn the_whole_trace_a_policy_allows_is_charged_as_held_memory() {
    let op = operation(FOLLOWER, STEPS);
    let d = document(&[2, 1]);
    let held = |trace_bits| {
        let r = bound(&op, |p| p.members[0].limits.trace_bits = trace_bits).unwrap();
        let (allowance, _) = r.requirements();
        let held = r.physical(&d.graph()).held;
        assert!(held <= 2 * allowance.held_per_token + WIDTH as u64 * allowance.held_per_width);
        held
    };
    assert_eq!(held(64_001) - held(64), 1_000);
}

#[test]
fn declared_rows_are_indexed_once_in_policy_order_and_charged() {
    let op = operation(FOLLOWER, STEPS);
    let doc = document(&[0, 1, 2, 0]);
    let g = doc.graph();
    let mut empty = None;
    for count in 0..=5 {
        let read = bound(&op, |p| {
            p.members[0].symbols = ["2", "0", "4", "3", "1"][..count]
                .iter()
                .map(|s| s.to_string())
                .collect()
        })
        .unwrap();
        let b = &read.bound.as_ref().unwrap().members[0];
        for (row, symbol) in b.by_row.iter().enumerate() {
            let expected = b
                .rows
                .iter()
                .position(|r| *r as usize == row)
                .map_or(0, |i| i + 1);
            assert_eq!(*symbol as usize, expected);
        }
        assert_eq!(word(&read, &g), Ok(1));
        let held = read.physical(&g).held;
        assert_eq!(held - *empty.get_or_insert(held), count.div_ceil(2) as u64);
        assert!(read.predict(&g, &base()[1..]).is_err());
    }
}

#[test]
fn both_symbol_allocations_round_up_independently() {
    let op = operation(FOLLOWER, STEPS);
    let (id, library) = library(&op);
    let mut config = policy(vec![member(id)], 0.75, vec![1.0]);
    config.width = 5;
    let mut read = Program::new(config).unwrap();
    let rows = crate::lexical::closed_rows((0..4).map(|x| x.to_string()).collect());
    read.bind(rows, Some(&library)).unwrap();
    let frame = (op.data + op.constants.len()) as u64;
    assert_eq!(
        read.held(),
        frame + MAX_LIMITS.trace_bits.div_ceil(64) + 3 + 1
    );
}
