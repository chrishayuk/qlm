//! Direct tests of two pieces the searches rest on: a node whose control is undecided
//! (`partial`), and the index of terms by their values (`observe`).

use qlm_program::graph::{Action, Control, Next};
use qlm_program::step::Instr;
use qlm_program::store::Reg;
use qlm_synth::observe::{Seen, Values};
use qlm_synth::partial::{Decision, PartialNode};

fn controls() -> Vec<Control> {
    vec![
        Control::Always(None),
        Control::Compare {
            a: Reg(0),
            b: Reg(1),
            cells: [None; 3],
        },
    ]
}

fn node() -> PartialNode {
    PartialNode::new(Action::Instr(Instr::Halt), &controls())
}

#[test]
fn an_undecided_control_follows_only_what_every_survivor_agrees_on() {
    let mut n = node();
    // nothing observed: the successor is open
    assert_eq!(n.decide(&[1, 2]), Decision::Open);
    assert!(n.used().is_empty());
    // r0 < r1 goes to node 1: both controls can say so, and both survive
    assert!(n.commit(&[1, 2], Next::Node(1)));
    assert_eq!(n.controls.len(), 2);
    assert_eq!(n.used(), [Next::Node(1)]);
    // the same state again follows; a state in another cell is open, since the comparison has
    // not placed it while `Always` says node 1
    assert_eq!(n.decide(&[0, 5]), Decision::Follow(Next::Node(1)));
    assert_eq!(n.decide(&[3, 3]), Decision::Open);
    // while both survive, the program's control is the first: `Always`
    assert_eq!(n.resolve().control, Control::Always(Some(Next::Node(1))));
    // r0 = r1 halts: `Always` contradicts it and is dropped; the comparison records the cell
    assert!(n.commit(&[3, 3], Next::Halt));
    assert_eq!(n.controls.len(), 1);
    assert_eq!(n.decide(&[3, 3]), Decision::Follow(Next::Halt));
    assert_eq!(n.decide(&[9, 3]), Decision::Open);
    assert_eq!(n.used(), [Next::Node(1), Next::Halt]);
    let want = Control::Compare {
        a: Reg(0),
        b: Reg(1),
        cells: [Some(Next::Node(1)), Some(Next::Halt), None],
    };
    assert_eq!(n.resolve().control, want);
    // a successor no surviving control allows: refused, and nothing survives
    assert!(!n.commit(&[1, 2], Next::Halt));
    assert!(n.controls.is_empty());
}

#[test]
fn committing_what_the_controls_already_say_changes_nothing() {
    let mut n = node();
    assert!(n.commit(&[5, 5], Next::Node(2)));
    let before = n.controls.clone();
    assert!(n.commit(&[5, 5], Next::Node(2)));
    assert_eq!(n.controls, before);
    // a clone decides independently: the search's branches do not share a node
    let mut other = n.clone();
    assert!(other.commit(&[1, 5], Next::Halt));
    assert_eq!(n.controls, before);
    assert_eq!(other.controls.len(), 1);
}

#[test]
fn terms_are_found_by_their_values_not_by_their_hashes() {
    let mut values = Values::new(3);
    let mut seen = Seen::default();
    assert_eq!(seen.find(&values, &[1, 2, 3]), None);
    let rows: [[i64; 3]; 4] = [[1, 2, 3], [3, 2, 1], [0, 0, 0], [-1, i64::MAX, i64::MIN]];
    for (t, v) in rows.iter().enumerate() {
        values.push(v);
        seen.enter(t as u32, v);
    }
    for (t, v) in rows.iter().enumerate() {
        assert_eq!(values.get(t as u32), v);
        assert_eq!(seen.find(&values, v), Some(t as u32));
    }
    assert_eq!(seen.find(&values, &[1, 2, 4]), None);
    assert_eq!(values.bytes(), 4 * 3 * 8);
    // many terms, every one found again as itself: collisions of the hash are resolved by value
    let mut values = Values::new(2);
    let mut seen = Seen::default();
    for t in 0..20_000u32 {
        let v = [(t % 200) as i64 - 100, (t / 200) as i64];
        assert_eq!(seen.find(&values, &v), None);
        values.push(&v);
        seen.enter(t, &v);
    }
    for t in (0..20_000u32).step_by(37) {
        let v = [(t % 200) as i64 - 100, (t / 200) as i64];
        assert_eq!(seen.find(&values, &v), Some(t));
    }
    // an empty width: every term has the same (empty) values
    let mut values = Values::new(0);
    let mut seen = Seen::default();
    values.push(&[]);
    seen.enter(0, &[]);
    assert_eq!(seen.find(&values, &[]), Some(0));
}
