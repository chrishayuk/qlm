//! Who wrote the words of a said span. Equality is not identity: only words the session itself produced make a
//! mention the Result they say. A word is produced when every one of its ids was pushed with a producing origin; a
//! span is produced when every word of it is.

use qlm_alu::Value;
use qlm_wgraph::Mode;

/// Integer attribute of a Token: who wrote its word, as a [`Mode`] (its index in [`Mode::ALL`]). The producing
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
        Mode::Observed => false,
        Mode::Statistical
        | Mode::Supplied
        | Mode::Acquired
        | Mode::Verified
        | Mode::UnverifiedNative => true,
    }
}

/// A mode's code as an attribute value: explicit and stable, independent of the order of [`Mode::ALL`].
pub fn code(m: Mode) -> i64 {
    match m {
        Mode::Observed => 0,
        Mode::Statistical => 1,
        Mode::Supplied => 2,
        Mode::Acquired => 3,
        Mode::Verified => 4,
        Mode::UnverifiedNative => 5,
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
/// `stated` when any id was stated or had no origin, `last` the `stated` when any id was stated or had no origin, `last` the
/// last producing origin of its ids.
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
    fn every_mode_round_trips_and_only_observed_is_not_produced() {
        for m in Mode::ALL {
            assert_eq!(decode(&encode(m)), Some(m));
            assert_eq!(produced(m), m != Mode::Observed);
        }
        // the codes are explicit: pinned here, whatever the order of Mode::ALL
        let pinned = [
            (Mode::Observed, 0),
            (Mode::Statistical, 1),
            (Mode::Supplied, 2),
            (Mode::Acquired, 3),
            (Mode::Verified, 4),
            (Mode::UnverifiedNative, 5),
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
