//! The ledger of what a composed session keeps for its position ([`ComposedSession::derived`]): a kept result
//! is reused and not made again, a push or a graph edit drops it, what is made again is a cold session's bit for
//! bit, and the ledger changes no answer, cost or refusal.
use super::*;
use qlm_block::compose::edit_request::GraphEditRequest;
use qlm_block::compose::{Derived, Use};

type Session = ComposedSession<Arc<Model>>;

/// A completed sentence then an open one.
const WORDS: [&str; 9] = ["question", ":", "3", "and", "4", "?", "END", "answer", ":"];
/// The word [`edited`] gives the first Token.
const OTHER: &str = "and";

fn token(word: &str) -> u32 {
    match word {
        "END" => model().end() as u32,
        w => id(w),
    }
}

/// A session that read each position `reads` times before pushing its word, and the bits of every read.
fn pushed(words: &[&str], reads: usize) -> (Session, Vec<Vec<u64>>) {
    let mut s = pair(0.0).0;
    let mut rows = Vec::new();
    for w in words {
        for _ in 0..reads {
            rows.push(bits(&s.next_log_probs().unwrap()));
        }
        s.push_unscored(token(w)).unwrap();
    }
    (s, rows)
}

fn bits(row: &[f64]) -> Vec<u64> {
    row.iter().map(|x| x.to_bits()).collect()
}

/// The stack's account and the open vocabulary's.
fn both(s: &Session) -> [Use; 2] {
    [Derived::Stack, Derived::Extended].map(|k| s.derived().of(k))
}

#[test]
fn a_second_read_of_a_position_reuses_what_the_first_built() {
    let (mut s, _) = pushed(&WORDS[..3], 1);
    assert_eq!(both(&s).map(|u| u.held), [None, None]);
    let first = bits(&s.next_log_probs().unwrap());
    let built = both(&s);
    for u in built {
        assert_eq!((u.built, u.dropped), (4, 3));
        let key = u.held.unwrap();
        assert_eq!((key.pushed, key.edits), (3, 0));
    }
    assert_ne!(built[0].held.unwrap().steps, built[1].held.unwrap().steps);
    assert_eq!(bits(&s.next_log_probs().unwrap()), first);
    let again = both(&s);
    // the open vocabulary's distribution answers, so the stack below it is not asked
    assert_eq!(again[0], built[0]);
    assert_eq!(again[1].reused, built[1].reused + 1);
    assert_eq!(
        (again[1].built, again[1].dropped, again[1].held),
        (built[1].built, built[1].dropped, built[1].held)
    );
}

#[test]
fn a_push_drops_both_and_the_next_read_builds_them_under_the_new_key() {
    let (mut s, _) = pushed(&WORDS[..3], 1);
    s.next_log_probs().unwrap();
    let before = both(&s);
    s.push_unscored(token(WORDS[3])).unwrap();
    for (now, was) in both(&s).iter().zip(before) {
        assert_eq!(now.held, None);
        assert_eq!((now.built, now.dropped), (was.built, was.dropped + 1));
    }
    s.next_log_probs().unwrap();
    for (now, was) in both(&s).iter().zip(before) {
        let (key, old) = (now.held.unwrap(), was.held.unwrap());
        assert_eq!((key.steps, key.pushed), (old.steps, old.pushed + 1));
        assert_eq!(now.built, was.built + 1);
    }
}

/// Inside a spelled word only the open vocabulary's distribution depends on the ids pushed: each id drops it and
/// the next read builds it again, over the stack kept since the word began, which is reused and not rebuilt.
#[test]
fn an_id_of_a_spelled_word_drops_the_extended_distribution_and_keeps_the_stack() {
    let (mut s, _) = pushed(&WORDS[..3], 1);
    s.next_log_probs().unwrap();
    let start = both(&s);
    let spell = model().v1() as u32;
    let mut reused = start[0].reused;
    // SPELL, then two symbols
    for (i, t) in [spell, spell + 2 + 4, spell + 2 + 7]
        .into_iter()
        .enumerate()
    {
        s.push_unscored(t).unwrap();
        assert!(s.spelling());
        let [stack, extended] = both(&s);
        assert_eq!(stack.held, start[0].held, "the stack is kept");
        assert_eq!(
            extended.held, None,
            "id {i} drops the extended distribution"
        );
        assert_eq!(extended.dropped, start[1].dropped + 1 + i as u64);
        s.next_log_probs().unwrap();
        let [stack, extended] = both(&s);
        assert_eq!(
            (stack.built, stack.dropped),
            (start[0].built, start[0].dropped)
        );
        // the kept stack answers (more than once a read: the read and the spelling step both ask for it)
        assert!(stack.reused > reused);
        reused = stack.reused;
        assert_eq!(extended.built, start[1].built + 1 + i as u64);
        assert_eq!(extended.held.unwrap().pushed, WORDS[..3].len() + 1 + i);
    }
}

/// Reading every position twice builds what reading it once builds, and gives the same bits: the second read is
/// the kept result. Each session is its own reconstruction.
#[test]
fn reading_twice_builds_no_more_than_reading_once() {
    let (once, single) = pushed(&WORDS, 1);
    let (twice, double) = pushed(&WORDS, 2);
    for (i, row) in single.iter().enumerate() {
        assert_eq!(&double[2 * i], row);
        assert_eq!(&double[2 * i + 1], row);
    }
    let (a, b) = (both(&once), both(&twice));
    for k in 0..2 {
        assert_eq!((a[k].built, a[k].dropped), (b[k].built, b[k].dropped));
        assert_eq!(a[k].built, WORDS.len() as u64);
    }
    assert_eq!((a[1].reused, b[1].reused), (0, WORDS.len() as u64));
    assert_eq!(once.replay_difference().unwrap(), None);
    assert_eq!(twice.replay_difference().unwrap(), None);
}

/// A Token edit rebuilds the session, so nothing kept before it answers after it: the next read is built under a
/// key that names the edit, and is the read of a session that was given the edited word from the start.
#[test]
fn a_token_edit_changes_the_key_and_the_next_read_is_a_cold_sessions() {
    let (mut s, _) = pushed(&WORDS, 1);
    let first = s.document().graph().token_nodes()[0];
    let edit = GraphEditRequest::TokenSet {
        node: first,
        token: id(OTHER),
    };
    s.apply_graph_edit(edit).unwrap();
    assert_eq!(both(&s).map(|u| u.held), [None, None]);
    let warm = bits(&s.next_log_probs().unwrap());
    for u in both(&s) {
        let key = u.held.unwrap();
        assert_eq!((key.pushed, key.edits), (WORDS.len(), 1));
        assert_eq!(u.rebuilt, 0);
    }
    let mut words = WORDS;
    words[0] = OTHER;
    let (mut cold, _) = pushed(&words, 1);
    assert_eq!(bits(&cold.next_log_probs().unwrap()), warm);
    for (w, c) in both(&s).iter().zip(both(&cold)) {
        assert_eq!((w.built, w.dropped), (c.built, c.dropped));
        assert_eq!(w.held.unwrap().steps, c.held.unwrap().steps);
    }
}

/// The ledger is a count. A session whose ledger is read after every call gives the answers, the costs and the
/// refusal of one whose ledger is never read.
#[test]
fn reading_the_ledger_changes_no_answer_cost_or_refusal() {
    fn run(watch: bool) -> (Vec<Vec<u64>>, StepCosts, String, String) {
        let mut s = pair(0.0).0;
        let mut rows = Vec::new();
        let look = |s: &Session| {
            if watch {
                std::hint::black_box(s.derived());
            }
        };
        for w in WORDS {
            rows.push(bits(&s.next_log_probs().unwrap()));
            look(&s);
            s.push_unscored(token(w)).unwrap();
            look(&s);
        }
        rows.push(bits(&s.next_log_probs().unwrap()));
        look(&s);
        // the read just made holds its mention: the edit is refused
        let mention = s.mentions()[0].node;
        let refused = s
            .apply_graph_edit(GraphEditRequest::MentionValue {
                mention,
                value: qlm_alu::Value::int(5),
            })
            .unwrap_err();
        look(&s);
        rows.push(bits(&s.next_log_probs().unwrap()));
        (
            rows,
            s.step_costs(),
            format!("{refused:?}"),
            s.record().to_string(),
        )
    }
    assert_eq!(run(true), run(false));
}
