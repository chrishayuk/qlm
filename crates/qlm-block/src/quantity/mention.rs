//! Quantity mentions (T3): each closed segment of the text is parsed once into its mentions; a frame's records are
//! assembled from the segments it covers, not parsed again.
//!
//! A segment ends after a sentence-end token, or just before the first word after a frame label pair
//! (`label sep`): the frame rule's boundary, so a labelled frame always starts on a segment boundary. That boundary
//! is the QA frame's own assumption (T4 removes it). A segment holds one sentence or less.
//!
//! [`frame_records`] equals [`crate::transitional::quantity_state`] of the frame's tokens: the same records in the same order
//! (value, sentence, position, word). The question filter (`not_in_question`) is a property of the frame (which
//! sentence is its question), so a mention carries the lexicon fact (`skip_in_question`) and the frame applies it.

use super::supplied::try_apply;
use super::{strip, QuantityLexicon, Record};
use qlm_alu::number::{locate, NumberWords};
use qlm_alu::{Alu, AluOp, Value};

/// One quantity mentioned in a segment.
#[derive(Clone, Debug, PartialEq)]
pub struct Mention {
    /// The value (scaled by a following scale word).
    pub value: Value,
    /// The token's position in its segment.
    pub position: usize,
    /// Written as a number word, not a numeral.
    pub word: bool,
    /// Not a record when its sentence is the frame's question (`not_in_question`).
    pub skip_in_question: bool,
}

impl Mention {
    pub(crate) fn in_frame(&self, in_question: bool) -> bool {
        !in_question || !self.skip_in_question
    }
}

/// The mentions of one segment's tokens, in order. The segment is one sentence or a piece of one: no sentence is split
/// here, and no question filter is applied (that is the frame's). A scaled value the ALU refuses is not a mention;
/// any other failure of the scaling is an error, not a dropped number.
pub fn parse_segment<S: AsRef<str>>(
    tokens: &[S],
    lex: &QuantityLexicon,
    alu: &Alu,
) -> Result<Vec<Mention>, String> {
    parse_with(
        tokens,
        lex,
        alu,
        &NumberWords::new(lex.number_words.clone()),
    )
}

/// Share the frozen number-word map across all rows of a vocabulary.
pub(crate) fn parse_with<S: AsRef<str>>(
    tokens: &[S],
    lex: &QuantityLexicon,
    alu: &Alu,
    words: &NumberWords,
) -> Result<Vec<Mention>, String> {
    let s: Vec<&str> = tokens.iter().map(|t| t.as_ref()).collect();
    let stripped: Vec<&str> = s.iter().map(|t| strip(t, &lex.prefixes)).collect();
    let mut out = Vec::new();
    for (j, value) in locate(&stripped, words, lex.max_chars) {
        let word = lex.number_words.contains_key(s[j]);
        let value = match s.get(j + 1).and_then(|n| lex.scale_after.get(*n)) {
            Some(f) => match try_apply(AluOp::Mul, &value, f, alu)? {
                Ok(v) => v,
                // the ALU refused the scaled value: not a quantity
                Err(_) => continue,
            },
            None => value,
        };
        out.push(Mention {
            value,
            position: j,
            word,
            skip_in_question: word && lex.not_in_question.contains(s[j]),
        });
    }
    Ok(out)
}

/// A frame's sentences as segments: each its tokens and its mentions.
pub struct FrameSegment<'a> {
    pub tokens: &'a [String],
    pub mentions: &'a [Mention],
}

/// One record of a frame and the mention it is: segment `segment`'s mention `mention`.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameRecord {
    pub segment: usize,
    pub mention: usize,
    pub record: Record,
}

/// The question segment of a frame: the last ending in a question token, else the last.
pub fn question(segments: &[FrameSegment], lex: &QuantityLexicon) -> Option<usize> {
    let ends_question =
        |s: &FrameSegment| (s.tokens.last()).is_some_and(|t| lex.question_end.contains(t));
    (segments.iter().rposition(ends_question)).or_else(|| segments.len().checked_sub(1))
}

/// The records of a frame made of `segments` (in order), as [`crate::transitional::quantity_state`] gives them: the question is
/// [`question`]; its `skip_in_question` mentions are left out.
pub fn frame_records(segments: &[FrameSegment], lex: &QuantityLexicon) -> Vec<FrameRecord> {
    let q = question(segments, lex);
    let mut out = Vec::new();
    for (si, s) in segments.iter().enumerate() {
        for (mi, m) in s.mentions.iter().enumerate() {
            if !m.in_frame(Some(si) == q) {
                continue;
            }
            out.push(FrameRecord {
                segment: si,
                mention: mi,
                record: Record {
                    value: m.value.clone(),
                    sentence: si,
                    position: m.position,
                    word: m.word,
                },
            });
        }
    }
    out
}

/// The sentence ranges of a token sequence, as [`crate::transitional::quantity_state`] splits them.
pub fn sentences<S: AsRef<str>>(
    tokens: &[S],
    lex: &QuantityLexicon,
) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, t) in tokens.iter().enumerate() {
        if lex.sentence_end.contains(t.as_ref()) {
            out.push(start..i + 1);
            start = i + 1;
        }
    }
    if start < tokens.len() {
        out.push(start..tokens.len());
    }
    out
}
