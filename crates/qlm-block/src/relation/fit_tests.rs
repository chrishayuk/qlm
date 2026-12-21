use super::super::links::{GoalOrigin, Side};
use super::super::read::{answers, links_of, readings};
use super::super::table::Link;
use super::*;
use qlm_alu::{AluOp, Limits};

const BOUNDS: FitBounds = FitBounds {
    iterations: 30,
    smoothing: 0.5,
    ridge: 1.0,
    max_quantities: 4,
};
const CONFIG: LinkConfig = LinkConfig {
    steps: 4,
    goal_origin: GoalOrigin::SentenceEnd,
    linking: Linking::OneWord,
};

fn alu() -> Alu {
    Alu::new(Limits::bounded(64, 256))
}

fn ops(names: &[AluOp]) -> Vec<Invocable> {
    let set = crate::quantity::supplied::set().unwrap();
    names.iter().map(|&o| set.get(o).unwrap().clone()).collect()
}

/// One sentence, its numerals the quantities.
fn example(text: &str, answer: i64) -> Example {
    let words: Vec<String> = text.split(' ').map(String::from).collect();
    let quantities = (words.iter().enumerate())
        .filter_map(|(position, w)| {
            let value = Value::int(w.parse::<i64>().ok()?);
            Some(Quantity {
                sentence: 0,
                position,
                value,
            })
        })
        .collect();
    Example {
        sentences: vec![words],
        quantities,
        goal: 0,
        answer: Some(Value::int(answer)),
    }
}

/// Two invented cue words whose meaning only the answers give, with opposite operand orders.
fn invented() -> Vec<Example> {
    let mut out = Vec::new();
    for (a, b) in [
        (9, 4),
        (3, 8),
        (7, 2),
        (5, 11),
        (12, 5),
        (6, 1),
        (2, 2),
        (4, 2),
    ] {
        out.push(example(&format!("what is {a} blick {b} ?"), a + b));
        out.push(example(&format!("what is {a} wug {b} ?"), a - b));
        out.push(example(&format!("dax {a} out of {b} ?"), b - a));
    }
    out
}

fn fitted() -> (Vec<Invocable>, RelationTable, FitReport) {
    let caps = ops(&[AluOp::Add, AluOp::Sub, AluOp::Mul]);
    let (t, r) = fit_relations(&invented(), &caps, &alu(), CONFIG, BOUNDS).unwrap();
    (caps, t, r)
}

#[test]
fn the_likelihood_does_not_fall_and_the_fit_is_deterministic() {
    let (_, t, r) = fitted();
    assert_eq!(r.unexplained, 0);
    // the counts are smoothed and the weights penalised, so a small fall is allowed for, not a real one
    for w in r.log_likelihood.windows(2) {
        assert!(w[1] >= w[0] - 1e-2 * w[0].abs(), "{:?}", r.log_likelihood);
    }
    assert!(r.log_likelihood.last() > r.log_likelihood.first());
    assert_eq!(fitted().1, t);
}

#[test]
fn a_cue_word_is_learned_from_answers_alone() {
    let (caps, t, _) = fitted();
    let [add, sub, mul] = [0, 1, 2].map(|i: usize| Choice::Program(caps[i].id));
    assert!(t.goal_ratio(add, "blick") > t.goal_ratio(sub, "blick"));
    assert!(t.goal_ratio(sub, "wug") > t.goal_ratio(add, "wug"));
    assert!(t.choice_probability(mul) < t.choice_probability(add));
}

#[test]
fn operand_order_is_learned_from_the_words_beside_each_quantity() {
    let (caps, t, _) = fitted();
    let sub = Choice::Program(caps[1].id);
    // "A wug B": A is taken from; "dax A out of B": B is
    assert!(t.slot_ratio(sub, 0, Side::After, "wug") > t.slot_ratio(sub, 1, Side::After, "wug"));
    assert!(t.slot_ratio(sub, 0, Side::Before, "of") > t.slot_ratio(sub, 1, Side::Before, "of"));
}

#[test]
fn a_word_never_counted_is_no_evidence() {
    let (caps, t, _) = fitted();
    for c in caps.iter().map(|c| Choice::Program(c.id)) {
        assert_eq!(t.goal_ratio(c, "zorp"), 1.0);
        assert_eq!(t.slot_ratio(c, 0, Side::After, "zorp"), 1.0);
    }
}

#[test]
fn an_anchor_without_links_has_no_evidence_to_give() {
    let (caps, t, _) = fitted();
    let add = Choice::Program(caps[0].id);
    assert_eq!(t.goal_evidence(add, &[]), None);
    assert_eq!(t.slot_evidence(add, 0, &[]), None);
}

#[test]
fn bounds_and_bad_examples_are_refused() {
    let caps = ops(&[AluOp::Add]);
    let fit = |e: &[Example], c: &[Invocable], b| fit_relations(e, c, &alu(), CONFIG, b);
    let one = [example("what is 1 blick 2 ?", 3)];
    assert!(fit(&one, &caps, BOUNDS).is_ok());
    assert!(fit(&[], &caps, BOUNDS).is_err());
    assert!(fit(&one, &[], BOUNDS).is_err());
    assert!(fit(&one, &[caps.clone(), caps.clone()].concat(), BOUNDS).is_err());
    assert!(fit(
        &one,
        &caps,
        FitBounds {
            ridge: 0.0,
            ..BOUNDS
        }
    )
    .is_err());
    assert!(fit(
        &one,
        &caps,
        FitBounds {
            max_quantities: 1,
            ..BOUNDS
        }
    )
    .is_err());
    assert!(fit(&[example("what is 1 blick 2 ?", 99)], &caps, BOUNDS).is_err());
    let mut bad = one[0].clone();
    bad.goal = 1;
    assert!(fit(&[bad], &caps, BOUNDS).is_err());
    let mut bad = one[0].clone();
    bad.quantities[0].position = 50;
    assert!(fit(&[bad], &caps, BOUNDS).is_err());
}

#[test]
fn a_new_pair_of_operands_is_computed_and_a_text_that_asks_nothing_gives_nothing() {
    let caps = ops(&[AluOp::Add, AluOp::Sub, AluOp::Mul]);
    let mut rows = invented();
    for n in [3, 8, 14, 40, 7, 21, 5, 60] {
        let mut e = example(&format!("room {n} is shut ."), 0);
        e.answer = None;
        rows.push(e);
    }
    let (t, _) = fit_relations(&rows, &caps, &alu(), CONFIG, BOUNDS).unwrap();
    let read = |text: &str| {
        let e = example(text, 0);
        let quantities: Vec<Vec<Link>> = (e.quantities.iter())
            .map(|q| links_of(&t, &e, 0, Anchor::Quantity(q.position)))
            .collect();
        let values: Vec<Value> = e.quantities.iter().map(|q| q.value.clone()).collect();
        let goal = links_of(&t, &e, 0, Anchor::Goal);
        answers(&readings(&t, &goal, &quantities, &values, &caps, &alu()))[0].clone()
    };
    assert_eq!(read("what is 31 blick 17 ?").0, Some(Value::int(48)));
    assert_eq!(read("what is 31 wug 17 ?").0, Some(Value::int(14)));
    assert_eq!(read("dax 31 out of 17 ?").0, Some(Value::int(-14)));
    assert_eq!(read("room 19 is shut .").0, None);
}

#[test]
fn several_words_support_one_program_when_each_word_links_on_its_own() {
    let caps = ops(&[AluOp::Add, AluOp::Sub, AluOp::Mul]);
    let config = LinkConfig {
        steps: 0,
        linking: Linking::EachWord,
        ..CONFIG
    };
    let (t, r) = fit_relations(&invented(), &caps, &alu(), config, BOUNDS).unwrap();
    assert!(r.log_likelihood.last() > r.log_likelihood.first());
    let [add, sub] = [0, 1].map(|i: usize| Choice::Program(caps[i].id));
    assert!(t.goal_ratio(add, "blick") > t.goal_ratio(sub, "blick"));
    // "?" is in every text: it tells no program from another, though it is counted
    let link = |word: &str| {
        [Link {
            word: Some(word.into()),
            side: Side::Before,
            weight: 0.9,
        }]
    };
    let told =
        |w: &str| t.goal_evidence(add, &link(w)).unwrap() / t.goal_evidence(sub, &link(w)).unwrap();
    assert!((told("?") - 1.0).abs() < 0.2, "{}", told("?"));
    assert!(told("blick") > 10.0, "{}", told("blick"));
}

#[test]
fn a_wording_repeated_with_other_numbers_counts_once() {
    let caps = ops(&[AluOp::Add, AluOp::Sub]);
    let fit = |e: &[Example]| fit_relations(e, &caps, &alu(), CONFIG, BOUNDS).unwrap();
    let (few, r) = fit(&[
        example("what is 9 blick 4 ?", 13),
        example("dax 7 of 2 ?", 5),
    ]);
    let (many, s) = fit(&[
        example("what is 9 blick 4 ?", 13),
        example("what is 30 blick 5 ?", 35),
        example("what is 6 blick 5 ?", 11),
        example("dax 7 of 2 ?", 5),
    ]);
    assert_eq!(few.background, many.background);
    let add = Choice::Program(caps[0].id);
    assert!((few.goal_ratio(add, "blick") - many.goal_ratio(add, "blick")).abs() < 1e-9);
    assert!((r.log_likelihood[0] - s.log_likelihood[0]).abs() < 1e-9);
}

#[test]
fn a_word_never_counted_borrows_and_a_counted_one_hardly_moves() {
    let (caps, t, _) = fitted();
    let add = Choice::Program(caps[0].id);
    let near = |w: &str, v: &str| (w.to_string(), vec![(v.to_string(), 0.9)]);
    let similar = BTreeMap::from([near("zorp", "blick"), near("blick", "wug")]);
    let b = t.clone().with_borrowing(0.01, &similar).unwrap();
    assert_eq!(b.goal_ratio(add, "zorp"), t.goal_ratio(add, "blick"));
    let (own, moved) = (t.goal_ratio(add, "blick"), b.goal_ratio(add, "blick"));
    assert!(moved < own && moved > 0.98 * own, "{own} {moved}");
    // a word nothing is like keeps its own evidence
    assert_eq!(b.goal_ratio(add, "wug"), t.goal_ratio(add, "wug"));
    assert_eq!(b.goal_ratio(add, "dorn"), 1.0);
    assert!(t.clone().with_borrowing(0.0, &similar).is_err());
    let bad = BTreeMap::from([("zorp".to_string(), vec![("wug".to_string(), 1.5)])]);
    assert!(t.with_borrowing(1.0, &bad).is_err());
}
