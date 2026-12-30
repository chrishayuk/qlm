//! Which words are numbers and which end a question, and the answers to a yes-or-no question.
use super::MAX_DIGITS;
use crate::saved::Result;
use crate::{AnswerTable, QuantityLexicon, QuestionStatus};
use qlm_alu::Value as Number;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Words of the texts, by what they mean to the read. Their spelling is what counts, also of words that the
/// vocabulary does not have.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lexicon {
    number_words: BTreeMap<String, String>,
    max_chars: usize,
    prefixes: Vec<String>,
    scale_after: BTreeMap<String, String>,
    sentence_end: BTreeSet<String>,
    question_end: BTreeSet<String>,
    not_in_question: BTreeSet<String>,
    frame_labels: BTreeSet<String>,
    label_sep: String,
    frame_window: usize,
}
impl Lexicon {
    pub fn of(l: &QuantityLexicon) -> Self {
        let values = |m: &HashMap<String, Number>| {
            m.iter().map(|(k, v)| (k.clone(), v.to_string())).collect()
        };
        Lexicon {
            number_words: values(&l.number_words),
            max_chars: l.max_chars,
            prefixes: l.prefixes.clone(),
            scale_after: values(&l.scale_after),
            sentence_end: l.sentence_end.iter().cloned().collect(),
            question_end: l.question_end.iter().cloned().collect(),
            not_in_question: l.not_in_question.iter().cloned().collect(),
            frame_labels: l.frame_labels.iter().cloned().collect(),
            label_sep: l.label_sep.clone(),
            frame_window: l.frame_window,
        }
    }
    pub fn lexicon(self) -> Result<QuantityLexicon> {
        let values = |m: BTreeMap<String, String>| -> Result<HashMap<String, Number>> {
            m.into_iter()
                .map(|(k, v)| {
                    Ok((
                        k,
                        Number::parse_bounded(&v, MAX_DIGITS).map_err(|e| e.to_string())?,
                    ))
                })
                .collect()
        };
        Ok(QuantityLexicon {
            number_words: values(self.number_words)?,
            max_chars: self.max_chars,
            prefixes: self.prefixes,
            scale_after: values(self.scale_after)?,
            sentence_end: self.sentence_end.into_iter().collect(),
            question_end: self.question_end.into_iter().collect(),
            not_in_question: self.not_in_question.into_iter().collect(),
            frame_labels: self.frame_labels.into_iter().collect(),
            label_sep: self.label_sep,
            frame_window: self.frame_window,
        })
    }
}

/// How often each answer was right, by how the question compared with the text.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Answers {
    smoothing: f64,
    counts: BTreeMap<String, BTreeMap<String, f64>>,
}
impl Answers {
    pub fn of(t: &AnswerTable) -> Self {
        let all = [
            QuestionStatus::Match,
            QuestionStatus::Mismatch,
            QuestionStatus::Unknown,
        ];
        let row = |s: QuestionStatus| {
            let counts = t.counts(s)?.iter().copied();
            Some((
                s.name().to_string(),
                t.answers().iter().cloned().zip(counts).collect(),
            ))
        };
        Answers {
            smoothing: t.smoothing(),
            counts: all.into_iter().filter_map(row).collect(),
        }
    }
    pub fn table(self) -> Result<AnswerTable> {
        let row = |(s, counts): (String, BTreeMap<String, f64>)| {
            let status =
                QuestionStatus::parse(&s).ok_or_else(|| format!("no comparison gives {s}"))?;
            Ok((status, counts.into_iter().collect()))
        };
        Ok(AnswerTable::new(
            self.counts.into_iter().map(row).collect::<Result<_>>()?,
            self.smoothing,
        )?)
    }
}
