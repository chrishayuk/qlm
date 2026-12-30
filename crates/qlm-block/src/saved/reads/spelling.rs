//! Spelling: the alphabet, the word that stands for an unknown one, and what followed each run of letters.
use crate::saved::{
    content::keyed::{self, Rows},
    content::table::Words,
    draft::Draft,
    revision::{field, real, text, uint, Revision},
    schema::label,
    Result,
};
use crate::{sections::SpellSection, CharNgram, SpellParams, SpellVocab};
use knotrail::{ordered2::Value, Id};
use std::sync::Arc;

const UNKNOWN: &str = "unknown_word";
const LETTERS: &str = "letters";
/// A run shorter than the longest is filled up with [`NONE`] at its end.
const RUN: &str = "letters before, oldest first";
const NONE: i64 = -1;
const MAX_WORDS: &str = "max_words";
const NAMES: [&str; 9] = [
    "alphabet",
    "fallback",
    "order",
    "copy",
    "half_life",
    "beta",
    "max_length",
    "text_layer",
    MAX_WORDS,
];

pub fn write(draft: &mut Draft, words: Words<'_>, s: &SpellSection) -> Result<Id> {
    let n = |n: usize| Value::Uint(n as u64);
    let alphabet: String = s.vocab.symbols.iter().collect();
    let mut fields = vec![
        ("alphabet", Value::Text(&alphabet)),
        ("fallback", n(s.vocab.fallback)),
        ("order", n(s.ngram.order())),
        ("copy", Value::Float(s.params.lam)),
        ("half_life", Value::Float(s.params.half)),
        ("beta", Value::Float(s.params.beta)),
        ("max_length", n(s.params.max_len)),
        ("text_layer", Value::Text(&s.text)),
    ];
    fields.extend(s.max_words.map(|n| (MAX_WORDS, Value::Uint(n))));
    let node = draft.node(label::SPELLING, &fields)?;
    draft.link(node, UNKNOWN, words.node(s.vocab.unk)?)?;
    let longest = s.ngram.order() - 1;
    let row = |(run, counts): (&Vec<u16>, &Vec<f64>)| {
        let mut key: Vec<i64> = run.iter().map(|&x| x.into()).collect();
        key.resize(longest, NONE);
        (key, counts.clone())
    };
    let rows = Rows::new(
        longest,
        s.ngram.n_sym(),
        s.ngram.entries().map(row).collect(),
    )?;
    let table = keyed::write(draft, words, RUN, &rows)?;
    draft.link(node, LETTERS, table)?;
    Ok(node)
}

pub fn read(saved: &Revision<'_>, id: Id, words: Words<'_>) -> Result<SpellSection> {
    let node = saved.node(id, label::SPELLING, &NAMES, &[UNKNOWN, LETTERS])?;
    let n = |name| field(&node, name, uint);
    let base = words.words.len() + 1; // the words and END
    let unknown = words.row(saved.one(id, UNKNOWN)?)?;
    let vocab = SpellVocab::new(
        base,
        unknown,
        field(&node, "alphabet", text)?.chars().collect(),
        n("fallback")?,
    )?;
    let rows = keyed::read(saved, saved.one(id, LETTERS)?, words, RUN)?;
    let run = |(k, v): (&[i64], &[f64])| {
        let long = k.iter().position(|&x| x == NONE).unwrap_or(k.len());
        let run = k[..long]
            .iter()
            .map(|&x| x.try_into())
            .collect::<Result<Vec<u16>, _>>()?;
        match k[long..].iter().all(|&x| x == NONE) {
            true => Ok((run, v.to_vec())),
            false => Err("a run of letters with a gap".into()),
        }
    };
    let entries = rows.iter().map(run).collect::<Result<_>>()?;
    let max_words = node
        .record
        .get(MAX_WORDS)
        .map(|_| n(MAX_WORDS))
        .transpose()?;
    Ok(SpellSection {
        ngram: Arc::new(CharNgram::from_tables(n("order")?, vocab.n_sym(), entries)?),
        vocab,
        params: SpellParams {
            lam: field(&node, "copy", real)?,
            half: field(&node, "half_life", real)?,
            beta: field(&node, "beta", real)?,
            max_len: n("max_length")?,
        },
        text: field(&node, "text_layer", text)?.into(),
        max_words: max_words.map(|n| n as u64),
    })
}
