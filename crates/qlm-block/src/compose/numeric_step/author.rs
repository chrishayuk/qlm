//! Who wrote the words of a said span. Equality is not identity: only words the session itself produced make a
//! mention the Result they say. A word is produced when every one of its ids was pushed with a producing origin; a
//! span is produced when every word of it is.

use crate::state::Mode;
use qlm_alu::Value;

/// Integer attribute of a Token: who wrote its word, as a [`Mode`] (its [`code`]). The producing
/// mode when every id of the word was produced, [`Mode::Observed`] when any was stated or pushed without an origin.
/// Absent when no id of the word had an origin.
pub const WORD_AUTHOR: &str = "word/author";
/// Integer attribute of a said span's first Token: who wrote the span, as for [`WORD_AUTHOR`]: the producing mode of
/// its last word when every word of it was produced, [`Mode::Observed`] otherwise. Absent when a word of the span has
/// no author.
pub const SAID_AUTHOR: &str = "said/author";

/// Whether words of this origin are the session's own output.
pub fn produced(m: Mode) -> bool {
    match m {
        Mode::Observed | Mode::Intervention => false,
        Mode::Statistical
        | Mode::Supplied
        | Mode::Acquired
        | Mode::Verified
        | Mode::UnverifiedNative => true,
    }
}

/// A mode's code as an attribute value: explicit and stable, whatever the order of [`Mode::ALL`] becomes. The codes
/// are those T3 first stored (the order of `Mode::ALL` then), pinned by a test.
pub fn code(m: Mode) -> i64 {
    match m {
        Mode::Statistical => 0,
        Mode::Supplied => 1,
        Mode::Acquired => 2,
        Mode::Verified => 3,
        Mode::UnverifiedNative => 4,
        Mode::Observed => 5,
        Mode::Intervention => 6,
    }
}

/// A mode as an attribute value ([`code`]).
pub fn encode(m: Mode) -> Value {
    Value::int(code(m))
}

/// An attribute value as a mode (None: not a mode's code).
pub fn decode(v: &Value) -> Option<Mode> {
    let Value::Int(i) = v else {
        return None;
    };
    let c = num_traits::ToPrimitive::to_i64(i)?;
    Mode::ALL.into_iter().find(|&m| code(m) == c)
}

/// Who wrote a word from what its ids' origins showed. This deliberately differs from the word's Token provenance:
/// the Token takes the last non-observed origin of its ids (what produced the word, as the story session records it),
/// while the author is Observed as soon as any id was stated, because a mention becomes a Result only when the session
/// produced all of it (equality is not identity). A mixed word is thus Statistical on its Token and Observed here.
///
/// `stated`: any id was stated or had no origin; `any_origin`: any id had an origin; `last`: the last producing origin
/// of its ids.
pub fn word(stated: bool, any_origin: bool, last: Option<Mode>) -> Option<Mode> {
    match (any_origin, stated, last) {
        (false, _, _) => None,
        (true, false, Some(m)) => Some(m),
        (true, _, _) => Some(Mode::Observed),
    }
}

/// Who wrote a span from its words' authors: the last word's mode when every word was produced, Observed when every
/// word has an author but one was not produced, None when a word has none.
pub fn span(words: &[Option<Mode>]) -> Option<Mode> {
    let all: Option<Vec<Mode>> = words.iter().copied().collect();
    let all = all?;
    match all.iter().all(|&m| produced(m)) {
        true => all.last().copied(),
        false => Some(Mode::Observed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_mode_round_trips_and_only_observed_and_intervention_are_not_produced() {
        for m in Mode::ALL {
            assert_eq!(decode(&encode(m)), Some(m));
            assert_eq!(
                produced(m),
                !matches!(m, Mode::Observed | Mode::Intervention)
            );
        }
        // the codes are explicit: pinned here, whatever the order of Mode::ALL
        let pinned = [
            (Mode::Statistical, 0),
            (Mode::Supplied, 1),
            (Mode::Acquired, 2),
            (Mode::Verified, 3),
            (Mode::UnverifiedNative, 4),
            (Mode::Observed, 5),
            // added 16 Dec (#186): the codes before it are unchanged
            (Mode::Intervention, 6),
        ];
        assert_eq!(pinned.len(), Mode::ALL.len());
        for (m, c) in pinned {
            assert_eq!(code(m), c);
        }
        assert_eq!(decode(&Value::int(Mode::ALL.len() as i64)), None);
        assert_eq!(decode(&Value::int(-1)), None);
        assert_eq!(decode(&Value::Bool(true)), None);
    }

    #[test]
    fn a_word_or_span_is_produced_only_if_all_of_it_is() {
        let s = Some(Mode::Statistical);
        assert_eq!(word(false, true, s), s);
        assert_eq!(
            word(true, true, s),
            Some(Mode::Observed),
            "typed digits, generated end"
        );
        assert_eq!(word(false, false, None), None);
        assert_eq!(word(false, true, None), Some(Mode::Observed));
        assert_eq!(span(&[s, s]), s);
        assert_eq!(
            span(&[Some(Mode::Observed), s]),
            Some(Mode::Observed),
            "typed sign, generated number"
        );
        assert_eq!(span(&[s, None]), None);
        assert_eq!(span(&[]), None);
    }
}
