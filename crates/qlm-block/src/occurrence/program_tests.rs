use super::*;
use crate::compose::Document;
use crate::lexical::{form_of, write_occurrence, FormLimits, LexicalIdentity, FORM};
use crate::saved::content::settings::taken;
use crate::state::StateBudgets;
use qlm_program::capability::Library;
use qlm_program::lower::{lower, Exit, Frame};
use qlm_program::parse_rules;
use qlm_program::step::ParseLimits;
use qlm_program::store::Reg;

const WIDTH: usize = 6;
const LAST: u32 = WIDTH as u32 - 1;
const STEPS: u64 = 100;
/// The word after the first earlier use of the last word, or the end of the document when there is none.
const FOLLOWER: &str = "\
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

fn operation(rules: &str, steps: u64) -> Operation {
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
fn policy(capability: Id) -> Policy {
    Policy {
        text: crate::spell::SENTENCES_1.into(),
        width: WIDTH,
        max_tokens: 16,
        capability,
        symbols: vec!["3".into()],
        weight: 0.75,
        limits: MAX_LIMITS,
    }
}
fn library(op: &Operation) -> (Id, ModelLibrary) {
    let mut library = Library::new();
    let id = library.insert(op).unwrap();
    (id, ModelLibrary::new(library).unwrap())
}
fn bound(op: &Operation, change: impl Fn(&mut Policy)) -> Result<Program, ReadError> {
    let (id, library) = library(op);
    let mut policy = policy(id);
    change(&mut policy);
    let mut read = Program::new(policy)?;
    let rows = crate::lexical::closed_rows((0..LAST).map(|t| t.to_string()).collect());
    read.bind(rows, Some(&library))?;
    Ok(read)
}
fn follower() -> Program {
    bound(&operation(FOLLOWER, STEPS), |_| ()).unwrap()
}
fn document(ids: &[u32]) -> Document {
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
fn base() -> Vec<f64> {
    [0.1, 0.2, 0.05, 0.25, 0.3, 0.1_f64].map(f64::ln).to_vec()
}
fn decide(r: &Program, g: &Graph) -> Result<Decision, ReadError> {
    r.decide(g, &mut |_, _| Ok(()))
}
fn word(r: &Program, g: &Graph) -> Result<u32, ReadError> {
    decide(r, g).map(|d| d.word)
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
        assert_eq!(terms["word"], want);
        assert_eq!(terms["outcome"], if want == LAST { END } else { EMIT });
        assert_eq!(terms["reads"][0], ids.len() - 1);
        assert_eq!(terms["occurrences"].as_array().unwrap().len(), ids.len());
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
    let rel = g.types.get(crate::state::sequence::PRECEDES).unwrap();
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
    // without an identity the occurrence is refused when it is demanded
    g.remove_edges(t[4], rel).unwrap();
    assert_eq!(refusal(&r, &g), Refusal::Unresolved(t[4]));
    let zero = form_of(&g, t[0]).unwrap();
    g.add_edge(t[4], rel, zero, 1.).unwrap();
    assert_eq!(word(&r, &g), Ok(1));
    // and is no obstacle when it is not: the first use is found before the third Token is read
    g.remove_edges(t[2], rel).unwrap();
    assert_eq!(word(&r, &g), Ok(1));
}

#[test]
fn a_run_that_cannot_answer_is_refused_and_never_the_base_row() {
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
        let r = bound(&operation(FOLLOWER, STEPS), |p| short(&mut p.limits)).unwrap();
        assert!(matches!(refusal(&r, &g), Refusal::Failed(_)));
    }
    // no Token: the program reads outside the document
    assert!(matches!(
        refusal(&follower(), &document(&[]).graph()),
        Refusal::Failed(_)
    ));
    // a sentence end has no symbol
    let ended = document(&[1, LAST]);
    let end = ended.graph().token_sequence().unwrap()[1];
    assert_eq!(
        refusal(&follower(), &ended.graph()),
        Refusal::Unresolved(end)
    );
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
    let long = document(&[1; 17]);
    assert_eq!(word(&follower(), &long.graph()), Err(ReadError::TokenLimit));
}

#[test]
fn undeclared_policies_and_programs_are_refused() {
    let op = operation(FOLLOWER, STEPS);
    let changes: [fn(&mut Policy); 10] = [
        |p| p.text = "other/1".into(),
        |p| p.width = 2,
        |p| p.max_tokens = 0,
        |p| p.max_tokens = MAX_TOKENS + 1,
        |p| p.weight = 1.0,
        |p| p.weight = 0.5,
        |p| p.weight = f64::NAN,
        |p| p.symbols.push("3".into()),
        |p| p.limits.trace_bits = 0,
        |p| p.limits.result_bits = MAX_LIMITS.result_bits + 1,
    ];
    for (i, change) in changes.into_iter().enumerate() {
        assert!(bound(&op, change).is_err(), "{i}");
    }
    assert!(bound(&op, |p| p.symbols = vec!["9".into()]).is_err());
    // a program that reads nothing, and one allowed too many steps
    let blind = "IF start THEN WRITE r1 #0 GOTO done\nIF done THEN HALT GOTO none";
    assert!(bound(&operation(blind, STEPS), |_| ()).is_err());
    assert!(bound(&operation(FOLLOWER, MAX_STEPS), |_| ()).is_err());
    assert!(bound(&operation(FOLLOWER, MAX_STEPS - 1), |_| ()).is_ok());
    let (id, _) = library(&op);
    let (_, other) = library(&operation(FOLLOWER, STEPS + 1));
    let read = Program::new(policy(id)).unwrap();
    assert!(read.operation(Some(&other)).is_err() && read.operation(None).is_err());
    // unbound, it does not run
    assert!(read.predict(&document(&[1]).graph(), &base()).is_err());
}

/// A policy has one spelling, which leaves out what is bound at load.
#[test]
fn a_policy_reads_back_from_its_one_spelling() {
    let read = follower();
    let value = serde_json::to_value(&read).unwrap();
    let sound = |v: &Value| {
        taken::<Program>(v)
            .ok()
            .filter(|p| p.check_policy().is_ok())
    };
    let mut back = sound(&value).unwrap();
    assert_eq!(serde_json::to_value(&back).unwrap(), value);
    let (_, library) = library(&operation(FOLLOWER, STEPS));
    back.bind(read.bound.as_ref().unwrap().rows.clone(), Some(&library))
        .unwrap();
    assert_eq!(back.content(), read.content());
    for (k, v) in [
        ("weight", json!("0.750")),
        ("capability", json!(read.capability.to_uppercase())),
        ("version", json!(25)),
        ("bound", json!(true)),
    ] {
        let mut other = value.clone();
        other[k] = v;
        assert!(sound(&other).is_none(), "{k}");
    }
}

/// The same declaration over a vocabulary in another order decides with other rows, so it is another policy.
#[test]
fn one_content_id_never_covers_two_decisions() {
    // the word after the first use is always the declared symbol
    let named = FOLLOWER.replace("READ r1 r4 GOTO done", "WRITE r1 #1 GOTO done");
    let op = operation(&named, STEPS);
    let read = bound(&op, |_| ()).unwrap();
    let mut other = Program::new(policy(library(&op).0)).unwrap();
    let words = ["0", "1", "2", "4", "3"].map(String::from).to_vec();
    let rows = crate::lexical::closed_rows(words);
    other.bind(rows, Some(&library(&op).1)).unwrap();
    let d = document(&[2, 1, 0, 2]);
    assert_eq!(word(&read, &d.graph()), Ok(3));
    assert_eq!(word(&other, &d.graph()), Ok(4));
    assert_ne!(read.content(), other.content());
    assert_eq!(read.content(), bound(&op, |_| ()).unwrap().content());
}

/// A decision, the end included, is the first word of the row whatever the row below says, or it is refused.
#[test]
fn a_decision_is_first_or_refused() {
    let r = bound(&operation(FOLLOWER, STEPS), |p| p.weight = 0.51).unwrap();
    let mut certain = vec![f64::NEG_INFINITY; WIDTH];
    certain[0] = 0.0;
    for (ids, want) in [(&[2, 1, 0, 2][..], 1), (&[0, 1, 2], LAST)] {
        let d = document(ids);
        let row = r.predict(&d.graph(), &certain).unwrap();
        let best = (0..WIDTH).max_by(|&a, &b| row[a].total_cmp(&row[b]));
        assert_eq!(best, Some(want as usize));
        // a row below that is no distribution can still outweigh it
        let mut heavy = certain.clone();
        heavy[0] = 1.0;
        assert_eq!(
            r.predict(&d.graph(), &heavy),
            Err(ReadError::Program(Refusal::Outweighed(want)))
        );
    }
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
        let r = bound(&op, |p| p.limits.trace_bits = trace_bits).unwrap();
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
            p.symbols = ["2", "0", "4", "3", "1"][..count]
                .iter()
                .map(|s| s.to_string())
                .collect()
        })
        .unwrap();
        let b = read.bound.as_ref().unwrap();
        for (row, symbol) in b.by_row.iter().enumerate() {
            let expected = b
                .symbols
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
    let mut config = policy(id);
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
