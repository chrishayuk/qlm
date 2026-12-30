//! A replay repeats what a read leaves on the graph and does not compute its distribution. Random histories on a
//! composition with an exact memory, slots, an open vocabulary, a numeric read and a copy read.
use super::*;
use qlm_block::compose::edit_request::GraphEditRequest;
#[path = "../common/histories.rs"]
mod histories;
use histories::{Check, Plan, PAST_ITS_LIMIT};
use qlm_block::compose::{StepAllowance, SAID_AUTHOR};
use std::ops::Range;

type Session = ComposedSession<Arc<Model>>;

/// Few enough that some histories fill the session.
const ROOM: usize = 32;

/// Its scores depend on how many reads it has begun, so a replay that makes them in another order differs.
struct Counting(usize);
impl ReadPolicy for Counting {
    fn initial(&self) -> Box<dyn ReadPolicy> {
        Box::new(Counting(0))
    }
    fn begin(&mut self, _: &str) -> Result<(), String> {
        self.0 += 1;
        Ok(())
    }
}
impl DerivationPolicy for Counting {
    fn identity(&self) -> qlm_block::PolicyIdentity {
        qlm_block::PolicyIdentity::Caller
    }
    fn score(
        &mut self,
        _: &QuantityState,
        _: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, qlm_block::PolicyError> {
        Ok(new.map(|i| -((i * self.0 % 5) as f64)).collect())
    }
}

#[test]
fn an_edited_session_equals_a_new_one_given_the_edited_words() {
    let m = model();
    let c = composition(&m, params(&m, 0.0));
    let end = m.end() as u32;
    let new = || {
        let policy = Some(Box::new(Counting(0)) as _);
        (c.session_with(m.clone(), Policy::Threshold, ROOM, policy)).unwrap()
    };
    let plan = Plan {
        histories: 16,
        requests: 60,
        pushed: vec![10, 11, 12, 13, 14, 20, 5, 7, 22, UNK, end, end, end, end],
        written: vec![5, 7, 20, 22],
        end,
        unknown: Some(UNK),
        row: "block.x",
    };
    let seen = Check { plan, new: &new }.run();
    // the histories hold what the comparison is about
    assert!(seen.word_edits > 16 && seen.spelled > 0, "{seen:?}");
    assert!(seen.refused > 0 && seen.evidence > 0, "{seen:?}");
}

/// A read's allowance that suffices for the words of [`AFFORDABLE`] and not once its word [`EDITED`] is [`TO`].
const AFFORDABLE: [u32; 2] = [13, 5];
const EDITED: usize = 1;
const TO: u32 = 7;
const TIGHT: StepAllowance = StepAllowance {
    nodes_per_token: 99,
    nodes_per_token_in_word: 99,
    held_per_token: 4,
    held_per_row_value: 0,
    held_per_width: 0,
};

/// A sentence whose second word stops being a mention of its own when its first word becomes the same.
const TWO_MENTIONS: [u32; 2] = [22, 13];

/// A session that was given a sentence of `words`.
fn told(c: &Composition, m: &Arc<Model>, words: [u32; 2]) -> Session {
    let policy = Some(Box::new(Counting(0)) as _);
    let mut s = (c.session_with(m.clone(), Policy::Threshold, ROOM, policy)).unwrap();
    for t in words.into_iter().chain([m.end() as u32]) {
        s.push_unscored_from(t, Mode::Observed).unwrap();
    }
    s
}

fn set_word(s: &mut Session, token: usize, word: u32) -> Result<(), String> {
    let node = s.document().graph().token_nodes()[token];
    let e = GraphEditRequest::TokenSet { node, token: word }.at(s.epoch());
    (s.apply_graph_edit(e).map(|_| ())).map_err(|e| format!("{e:?}"))
}

fn bits(x: Vec<f64>) -> Vec<u64> {
    x.into_iter().map(f64::to_bits).collect()
}

/// Asserts that what `f` does leaves the graph and the log as they were.
fn changes_nothing(s: &mut Session, f: impl Fn(&mut Session)) {
    let (graph, log) = (s.document().graph().clone(), s.transitions().count());
    f(s);
    let now = s.document().graph().first_difference(&graph, &|_| false);
    assert_eq!((now, s.transitions().count()), (None, log));
}

/// A replay computes no distribution, so an edit is accepted whose words the session cannot afford to read. The read
/// is refused by name each time it is asked for, and costs the session nothing else.
#[test]
fn an_edit_is_accepted_whose_words_the_session_cannot_afford_to_read() {
    let m = model();
    let c = composition(&m, params(&m, 0.0));
    let s = told(&c, &m, AFFORDABLE);
    let usual = s.allowance();
    let mut s = s.with_allowance(TIGHT);
    let first = bits(s.base_log_probs().unwrap());

    set_word(&mut s, EDITED, TO).unwrap();
    for _ in 0..2 {
        changes_nothing(&mut s, |s| {
            let e = s.base_log_probs().unwrap_err();
            assert!(e.contains(PAST_ITS_LIMIT), "{e}");
        });
    }
    set_word(&mut s, EDITED, AFFORDABLE[EDITED]).unwrap();
    assert_eq!(bits(s.base_log_probs().unwrap()), first);

    // with room again the session goes on from the edited words, as a new one does that was given them
    set_word(&mut s, EDITED, TO).unwrap();
    let (mut s, mut new) = (s.with_allowance(usual), told(&c, &m, [AFFORDABLE[0], TO]));
    for s in [&mut s, &mut new] {
        s.push_unscored_from(TO, Mode::Observed).unwrap();
    }
    assert_eq!(
        bits(s.next_log_probs().unwrap()),
        bits(new.next_log_probs().unwrap())
    );
    assert_eq!(s.replay_difference().unwrap(), None);
}

/// Who said a number is recorded where its mention begins. An edit that moves that beginning for a word it does not
/// name is refused by the name of what would change, and the session goes on as if it had not been asked.
#[test]
fn an_edit_that_changes_who_said_another_word_is_refused() {
    let m = model();
    let c = composition(&m, params(&m, 0.0));
    let (mut s, mut never) = (told(&c, &m, TWO_MENTIONS), told(&c, &m, TWO_MENTIONS));
    changes_nothing(&mut s, |s| {
        let e = set_word(s, 0, TWO_MENTIONS[1]).unwrap_err();
        assert!(e.contains("Token 1") && e.contains(SAID_AUTHOR), "{e}");
    });
    for s in [&mut s, &mut never] {
        s.push_unscored_from(TO, Mode::Observed).unwrap();
    }
    assert_eq!(
        bits(s.next_log_probs().unwrap()),
        bits(never.next_log_probs().unwrap())
    );
}
