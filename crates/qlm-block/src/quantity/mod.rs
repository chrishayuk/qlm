//! **Quantity.** Contextual quantity state, computation over it, and the expression of computed
//! values through the language interface.
//!
//! - **State** ([`QuantityState`]): reading a token sequence records every quantity mention: its
//!   exact value ([`qlm_alu::Value`], read by [`qlm_alu::number`]), its sentence, its position
//!   in the sentence, and whether it was written as a word. The sentences and the question
//!   sentence come with it. [`frame`] finds the current question frame in a word sequence.
//! - **Derivations** ([`derive`]): the records (depth 0), binary operations over ordered pairs
//!   of records (depth 1), and successive operations (depth k: a beam of the best items of the
//!   previous depth, each combined with one unused record, in both orders), all executed
//!   exactly by the ALU under caller limits. The engine enumerates and executes; a caller's
//!   [`DerivationPolicy`] scores. P(derivation) is the softmax of the scores and P(value) sums
//!   the derivations that give it.
//! - **Expression** ([`Expression`]): which values are said, and their words.
//! - **Value read** ([`ValueReadSession`]): the exact sequence mixture of a backend and the
//!   expressed values, P = (1 − λ) P_backend + λ P_value, over an open vocabulary (a value
//!   word in the base vocabulary, else spelled), with the read's posterior carried across
//!   spelled characters and across a sign word; and a categorical answer read
//!   ([`AnswerRead`]) beside it.
//!
//! Everything linguistic is the caller's data ([`QuantityLexicon`]): number words, the tokens
//! that scale a preceding number, currency-like prefixes, sentence delimiters, the question
//! delimiter, the words that are not quantities inside the question sentence, the frame
//! labels. The selection policy, feature extraction and tokenisation stay in the research
//! layer.
//!
//! Reference: `q-lm-arch/v6/numop.py` (`parse`, `Doc.candidates`, `Doc.extend`, `Doc.dist`)
//! and `q-lm-arch/v6/numread.py` (`frame`, `fmt`, `_NS`).

mod derive;
mod express;
pub mod graph;
pub mod mention;
mod read;
pub mod scorer;
pub mod supplied;
mod tokens;
mod transform;

pub use derive::{derive, Derivation, DerivationPolicy, Derivations, DeriveConfig, Operand};
pub use express::Expression;
pub use read::{AnswerRead, ValueRead, ValueReadConfig, ValueReadSession, ValueReadState};
pub use tokens::NumeralTokens;
pub use transform::{Domain, Transform};

use qlm_alu::number::{locate, NumberWords};
use qlm_alu::{Alu, AluOp, Value};
use std::collections::{HashMap, HashSet};
use std::ops::Range;

/// The caller's lexicons for reading quantities. All data; nothing here is built in.
#[derive(Clone, Debug, Default)]
pub struct QuantityLexicon {
    /// Number words and their values (matched whole).
    pub number_words: HashMap<String, Value>,
    /// Longest numeral read, in characters (checked before any arithmetic).
    pub max_chars: usize,
    /// Prefixes removed from a token before it is read as a numeral (e.g. a currency sign).
    pub prefixes: Vec<String>,
    /// Tokens that scale the number just before them, and their factor (e.g. a percent sign).
    pub scale_after: HashMap<String, Value>,
    /// Tokens that end a sentence.
    pub sentence_end: HashSet<String>,
    /// Tokens that end a question (a question sentence is one whose last token is one).
    pub question_end: HashSet<String>,
    /// Number words that are not quantities when they occur in the question sentence.
    pub not_in_question: HashSet<String>,
    /// Frame labels: a frame starts after `label sep`.
    pub frame_labels: HashSet<String>,
    /// The separator after a frame label.
    pub label_sep: String,
    /// Without a label, the frame is the last `frame_window` words.
    pub frame_window: usize,
}

/// One quantity mention.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub value: Value,
    /// Index of its sentence.
    pub sentence: usize,
    /// Position in its sentence.
    pub position: usize,
    /// Written as a word (from the number words), not as a numeral.
    pub word: bool,
}

/// The quantity state of a token sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantityState {
    pub tokens: Vec<String>,
    /// Token ranges of the sentences (the last may be unterminated).
    pub sentences: Vec<Range<usize>>,
    /// The question sentence: the last one ending with a question token, else the last one
    /// (None only when there are no sentences).
    pub question: Option<usize>,
    pub records: Vec<Record>,
}

impl QuantityState {
    /// Read the records of `tokens`. Scaling is exact (through the ALU, under `alu`'s limits);
    /// a scaled value the ALU refuses is not a record.
    pub fn read<S: AsRef<str>>(
        tokens: &[S],
        lex: &QuantityLexicon,
        alu: &Alu,
    ) -> Result<QuantityState, String> {
        let tokens: Vec<String> = tokens.iter().map(|t| t.as_ref().to_string()).collect();
        let mut sentences = Vec::new();
        let mut start = 0;
        for (i, t) in tokens.iter().enumerate() {
            if lex.sentence_end.contains(t) {
                sentences.push(start..i + 1);
                start = i + 1;
            }
        }
        if start < tokens.len() {
            sentences.push(start..tokens.len());
        }
        let ends_question = |r: &Range<usize>| lex.question_end.contains(&tokens[r.end - 1]);
        let question =
            (sentences.iter().rposition(ends_question)).or_else(|| sentences.len().checked_sub(1));
        let words = NumberWords::new(lex.number_words.clone());
        let mut records = Vec::new();
        for (si, r) in sentences.iter().enumerate() {
            let s = &tokens[r.clone()];
            let stripped: Vec<&str> = s.iter().map(|t| strip(t, &lex.prefixes)).collect();
            for (j, value) in locate(&stripped, &words, lex.max_chars) {
                let word = lex.number_words.contains_key(&s[j]);
                if word && Some(si) == question && lex.not_in_question.contains(&s[j]) {
                    continue;
                }
                let value = match s.get(j + 1).and_then(|n| lex.scale_after.get(n)) {
                    Some(f) => match alu.apply(AluOp::Mul, &[value, f.clone()]) {
                        Ok(v) => v,
                        Err(_) => continue,
                    },
                    None => value,
                };
                records.push(Record {
                    value,
                    sentence: si,
                    position: j,
                    word,
                });
            }
        }
        Ok(QuantityState {
            tokens,
            sentences,
            question,
            records,
        })
    }

    /// The tokens of sentence `i`.
    pub fn sentence(&self, i: usize) -> &[String] {
        &self.tokens[self.sentences[i].clone()]
    }
}

/// A numeral's text after a leading prefix, if it has one and a digit follows it. Only a
/// token that would read as a numeral is changed: a number word keeps its prefix.
fn strip<'a>(t: &'a str, prefixes: &[String]) -> &'a str {
    for p in prefixes {
        if let Some(rest) = t.strip_prefix(p.as_str()) {
            if rest.starts_with(|c: char| c.is_ascii_digit()) {
                return rest;
            }
        }
    }
    t
}

/// The current question frame of a word sequence, as a range of `words`: from just after the
/// last `label sep` pair (else the last `frame_window` words) up to and including the last
/// question token in it (else to the end). Not [`crate::compose::QuestionSpan`] (the gate
/// keys' and the Boolean read's latest question), which anchors on the question mark first;
/// the difference is stated there.
pub fn frame<S: AsRef<str>>(words: &[S], lex: &QuantityLexicon) -> Range<usize> {
    let w = |i: usize| words[i].as_ref();
    let n = words.len();
    let start = (0..n.saturating_sub(1))
        .rev()
        .find(|&i| lex.frame_labels.contains(w(i)) && w(i + 1) == lex.label_sep)
        .map(|i| i + 2)
        .unwrap_or(n.saturating_sub(lex.frame_window));
    let end = (start..n)
        .rev()
        .find(|&j| lex.question_end.contains(w(j)))
        .map(|j| j + 1)
        .unwrap_or(n);
    start..end
}
