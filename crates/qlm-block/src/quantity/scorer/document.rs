//! What the templates read of a document: content words, units, the subjects of its sentences and
//! the question's unit and entity, found in the [`QuantityState`] by the scorer's word lists.

use super::templates::{Cue, Templates, Words};
use super::{Over, ScorerData};
use crate::quantity::QuantityState;
use std::collections::{HashMap, HashSet};

pub(super) struct Document {
    /// Per record: its unit ("" if none).
    pub units: Vec<String>,
    /// Per sentence: its subject, the first content word that is not a number.
    pub subjects: Vec<String>,
    pub question_unit: String,
    pub question_entity: String,
    shared: HashSet<String>,
    question: usize,
}

impl Document {
    pub fn read(s: &QuantityState, d: &ScorerData) -> Document {
        let t = &d.templates;
        let noun = |w: &&String| d.content(w) && !d.number_words.contains(w.as_str());
        let first = |words: &[String]| words.iter().find(noun).cloned().unwrap_or_default();
        let units: Vec<String> = (s.records.iter())
            .map(|r| {
                let after = &s.sentence(r.sentence)[r.position + 1..];
                first(&after[..after.len().min(t.unit_window)])
            })
            .collect();
        let question = s.question.unwrap_or(0);
        let q = s.question.map_or(&[][..], |q| s.sentence(q));
        let question_unit = after_cue(&t.question_unit, q, d);
        let mut shared: HashSet<String> = shared_units(&units, t).collect();
        shared.insert(question_unit.clone());
        Document {
            subjects: (0..s.sentences.len())
                .map(|i| first(s.sentence(i)))
                .collect(),
            question_entity: after_cue(&t.question_entity, q, d),
            units,
            question_unit,
            shared,
            question,
        }
    }

    /// The content words `w` runs over for an operand in `sentence`, in order, repeats kept.
    pub fn words<'s>(
        &'s self,
        w: Words,
        sentence: usize,
        s: &'s QuantityState,
        d: &'s ScorerData,
    ) -> impl Iterator<Item = &'s str> + 's {
        let i = match w.of {
            Over::Sentence => sentence,
            Over::Question => self.question,
        };
        (s.sentence(i).iter())
            .filter(move |x| d.content(x) && !(w.skip_shared_units && self.shared.contains(*x)))
            .map(String::as_str)
    }
}

fn shared_units<'a>(units: &'a [String], t: &'a Templates) -> impl Iterator<Item = String> + 'a {
    let mut n: HashMap<&String, usize> = HashMap::new();
    for u in units {
        *n.entry(u).or_default() += 1;
    }
    (n.into_iter())
        .filter(|(_, n)| *n >= t.shared_units)
        .map(|(u, _)| u.clone())
}

/// The word `c` finds in `words` ("" if none).
fn after_cue(c: &Cue, words: &[String], d: &ScorerData) -> String {
    for at in words.windows(c.cue.len()).enumerate() {
        let (i, w) = at;
        if !w.iter().zip(&c.cue).all(|(w, any)| any.contains(w)) {
            continue;
        }
        let after = &words[i + c.cue.len()..];
        let found = after.iter().take(c.window).find(|w| d.content(w));
        if found.is_some() || !c.retry {
            return found.cloned().unwrap_or_default();
        }
    }
    String::new()
}
