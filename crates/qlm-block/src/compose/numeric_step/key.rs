//! A counted query reads an ordered key from one Token sequence. Value
//! and Boolean observations can share a projection, never a symbol pool.
use super::super::numeric::QuestionKey;
use super::*;
use std::borrow::Cow;

#[derive(Debug)]
pub(super) struct Query {
    gate: Arc<CountedGate>,
    // A read without columns supplies two preceding surfaces followed by a
    // variable-length question prefix. A short prefix stays short (PAD).
    previous: usize,
    prefix: Option<QuestionKey>,
    pub(super) columns: Option<AddressTable>,
}

impl Query {
    pub(super) fn lexical(gate: Arc<CountedGate>, prefix: QuestionKey) -> Self {
        Self {
            gate,
            previous: 2,
            prefix: Some(prefix),
            columns: None,
        }
    }
    pub(super) fn declared(table: AddressTable) -> Self {
        Self {
            gate: table.value.clone(),
            previous: 0,
            prefix: None,
            columns: Some(table),
        }
    }
    pub(super) fn has_second(&self) -> bool {
        self.columns.as_ref().is_some_and(|a| a.boolean.is_some())
    }
}

pub(super) struct Estimate {
    pub(super) lam: f64,
    pub(super) address: Option<(Option<f64>, Vec<f64>)>,
    pub(super) frame: Option<FrameState>,
}

impl NumericStep {
    pub(super) fn query(&self, g: &Graph, words: &Stream, q: &Query) -> Result<Estimate, String> {
        let mut key: Vec<Option<Cow<'_, str>>> = Vec::with_capacity(q.gate.params().width);
        for k in (1..=q.previous).rev() {
            key.push(
                words
                    .len()
                    .checked_sub(k)
                    .map(|i| Cow::Borrowed(words[i].as_str())),
            );
        }
        if let Some(prefix) = q.prefix {
            let n = prefix.question_words;
            match self.cfg.question.qtype(words, n) {
                Some(slice) if !slice.is_empty() || !prefix.empty_as_none => {
                    key.extend(slice.iter().map(|s| Some(Cow::Borrowed(s.as_str()))));
                }
                _ => {
                    let width = q.gate.params().width;
                    let components = n
                        .checked_add(q.previous)
                        .ok_or("numeric key width overflow")?;
                    if components > width {
                        return Err(format!(
                            "a key of {components} components for width {width}"
                        ));
                    }
                    key.extend(std::iter::repeat_n(None, n));
                }
            }
        }
        let mut frame = None;
        let mut observation = None;
        if let Some(columns) = &q.columns {
            let state = self.frame_state(g, words, &words.nodes)?;
            let row = columns.row(&self.features_of(g, words, &state)?)?;
            key.extend(
                columns
                    .key_of_row(&row)?
                    .into_iter()
                    .map(|w| w.map(Cow::Owned)),
            );
            observation = Some((&columns.boolean, row));
            frame = Some(state);
        }
        let read = |gate: &Arc<CountedGate>| gate.words(key.iter().map(Option::as_deref));
        let lam = read(&q.gate)?;
        let address = match observation {
            Some((second, row)) => Some((second.as_ref().map(read).transpose()?, row)),
            None => None,
        };
        Ok(Estimate {
            lam,
            address,
            frame,
        })
    }
}
