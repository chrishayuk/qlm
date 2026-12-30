//! The words: one node each, used in the order that gives a word its row.
use crate::saved::{
    draft::Draft,
    revision::{field, text, Revision},
    schema::{label, name, role},
    Result,
};
use knotrail::{ordered2::Value, pin, Id, Pin};
use std::collections::HashSet;

/// Names the words in their order, so a table can say which order its rows follow.
pub fn digest(words: &[String]) -> Pin {
    let mut all = Vec::new();
    for w in words {
        all.extend((w.len() as u64).to_le_bytes());
        all.extend(w.as_bytes());
    }
    pin(&all)
}

/// A text finds its word by its form, so a form has one row.
fn each_once(words: &[String]) -> Result<()> {
    let mut forms = HashSet::with_capacity(words.len());
    match words.iter().find(|w| !forms.insert(w.as_str())) {
        None => Ok(()),
        Some(w) => Err(format!("the vocabulary has {w:?} twice").into()),
    }
}

/// The vocabulary, and each word's node.
pub fn write(draft: &mut Draft, words: &[String]) -> Result<(Id, Vec<Id>)> {
    each_once(words)?;
    let mut nodes = Vec::with_capacity(words.len());
    let vocabulary = draft.node(label::VOCABULARY, &[])?;
    for w in words {
        let word = draft.node(label::WORD, &[(name::TEXT, Value::Text(w))])?;
        draft.link(vocabulary, role::WORD, word)?;
        nodes.push(word);
    }
    Ok((vocabulary, nodes))
}

/// The words and their nodes.
pub fn read(saved: &Revision<'_>, vocabulary: Id) -> Result<(Vec<String>, Vec<Id>)> {
    saved.node(vocabulary, label::VOCABULARY)?;
    let nodes = saved.uses(vocabulary, role::WORD)?;
    let word = |&id: &Id| {
        let node = saved.node(id, label::WORD)?;
        Ok(field(&node, name::TEXT, text)?.to_string())
    };
    let words = nodes.iter().map(word).collect::<Result<Vec<_>>>()?;
    each_once(&words)?;
    Ok((words, nodes))
}
