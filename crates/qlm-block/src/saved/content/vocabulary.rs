//! The words: one node each, used in the order that gives a word its row.
use crate::saved::{
    draft::Draft,
    revision::{text, Revision},
    schema::{label, name, role},
    Result,
};
use knotrail::{ordered2::Value, pin, Id, Pin};

/// Names the words in their order, so a table can say which order its rows follow.
pub fn digest(words: &[String]) -> Pin {
    let mut all = Vec::new();
    for w in words {
        all.extend((w.len() as u64).to_le_bytes());
        all.extend(w.as_bytes());
    }
    pin(&all)
}

/// The vocabulary, and each word's node.
pub fn write(draft: &mut Draft, words: &[String]) -> Result<(Id, Vec<Id>)> {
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
    saved.node(vocabulary, label::VOCABULARY, &[], &[role::WORD])?;
    let nodes = saved.uses(vocabulary, role::WORD)?;
    let word = |&id: &Id| {
        let node = saved.node(id, label::WORD, &[name::TEXT], &[])?;
        Ok(crate::saved::revision::field(&node, name::TEXT, text)?.to_string())
    };
    let words = nodes.iter().map(word).collect::<Result<_>>()?;
    Ok((words, nodes))
}
