//! `config.word_associations` (version 1): the table of [`crate::word_associations`].
//!
//! ```text
//! {"version": 1, "vocab": V + 1, "classes": K, "limit": the most entries}
//! word_associations_class       <u2 [V]      each word's class
//! word_associations_class_lift  <f8 [K, K]   the lift of each pair of classes
//! word_associations_evidence    |u1 [V]      which words give evidence
//! word_associations_start       <u4 [V + 1]  where each word's entries start
//! word_associations_row         <u4 [n]      each entry's other word, rising within a word
//! word_associations_stories     <u4 [n]      the stories that hold both
//! word_associations_lift        <f8 [n]
//! ```
//!
//! The unknown row is the vocabulary's own ([`crate::spell::unknown_row`]) and is not stored.
use super::fields::{bad, floats, mask, u2, u4, Out, Sec};
use crate::word_associations::{Parts, Related, WordAssociations};
use qlm_format::{Checkpoint, Error, IntData, Result};
use serde_json::{json, Value};

pub const NAME: &str = "word_associations";
pub(super) const FEATURE: &str = "word-associations/1";
const FIELDS: &[&str] = &["version", "vocab", "classes", "limit"];

fn array(part: &str) -> String {
    format!("{NAME}_{part}")
}

pub(super) fn to_section(t: &WordAssociations, vocab: &[String], out: &mut Out) -> Result<Value> {
    let (p, v, k) = (t.parts(), vocab.len(), t.classes());
    if p.class.len() != v || p.unknown != crate::spell::unknown_row(vocab) {
        return bad(format!("{NAME}: the table is of another vocabulary"));
    }
    let n = p.entries.len();
    out.int(&array("class"), vec![v], IntData::U2(p.class.clone()));
    out.float(&array("class_lift"), vec![k, k], p.class_lift.clone());
    out.mask(&array("evidence"), &p.evidence);
    out.int(&array("start"), vec![v + 1], IntData::U4(p.starts.clone()));
    let rows = p.entries.iter().map(|e| e.row).collect();
    out.int(&array("row"), vec![n], IntData::U4(rows));
    let stories = p.entries.iter().map(|e| e.stories).collect();
    out.int(&array("stories"), vec![n], IntData::U4(stories));
    let lifts = p.entries.iter().map(|e| e.lift).collect();
    out.float(&array("lift"), vec![n], lifts);
    Ok(json!({"version": 1, "vocab": v + 1, "classes": k, "limit": p.limit}))
}

pub(super) fn from_section(ck: &Checkpoint, value: &Value) -> Result<WordAssociations> {
    let s = Sec::versioned(&format!("config.{NAME}"), value, FIELDS)?;
    let v = ck.vocab.len();
    if s.uint("vocab")? != v as u64 + 1 {
        return bad(format!(
            "{}.vocab: the checkpoint has {} outcomes",
            s.name,
            v + 1
        ));
    }
    let count = |k: &str| {
        usize::try_from(s.uint(k)?).map_err(|_| Error::Format(format!("{}.{k}: too large", s.name)))
    };
    let k = count("classes")?;
    let (class, _) = u2(ck, &array("class"), &[Some(v)])?;
    let rows = u4(ck, &array("row"), &[None])?;
    let n = Some(rows.len());
    let stories = u4(ck, &array("stories"), &[n])?;
    let lifts = floats(ck, &array("lift"), &[n])?;
    let entries = (rows.iter().zip(stories).zip(&lifts.data))
        .map(|((&row, &stories), &lift)| Related { row, stories, lift })
        .collect();
    WordAssociations::new(Parts {
        limit: count("limit")?,
        unknown: crate::spell::unknown_row(&ck.vocab),
        class: class.to_vec(),
        class_lift: floats(ck, &array("class_lift"), &[Some(k), Some(k)])?
            .data
            .clone(),
        evidence: mask(ck, &array("evidence"), v)?,
        starts: u4(ck, &array("start"), &[Some(v + 1)])?.to_vec(),
        entries,
    })
    .map_err(|e| Error::Format(format!("{}: {e}", s.name)))
}
