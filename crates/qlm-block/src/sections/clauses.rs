//! `config.clause_read`: the policy of [`crate::clause_read::ClauseRead`]. Its word tables travel as the arrays
//! `clause_read_links` and `clause_read_common` (`|u1 [V]`).
use super::fields::{mask, Out};
use crate::clause_read::{ClauseRead, Data};
use crate::lexical::Rows;
use qlm_format::{Checkpoint, Error, NativeRefusal, Result};
use serde_json::Value;

const LINKS: &str = "clause_read_links";
const COMMON: &str = "clause_read_common";

pub(crate) fn invalid() -> Error {
    Error::Native(NativeRefusal::Unadmitted(
        "config.clause_read: invalid policy",
    ))
}

pub(super) fn from_section(ck: &Checkpoint, v: &Value) -> Result<ClauseRead> {
    let mut read = ClauseRead::header(v).ok_or_else(invalid)?;
    let words = ck.vocab.len();
    read.data = Data {
        links: mask(ck, LINKS, words)?,
        common: mask(ck, COMMON, words)?,
    }
    .into();
    read.rows = Rows::of(&ck.vocab).into();
    read.check_vocab(&ck.vocab).map_err(|_| invalid())?;
    Ok(read)
}

pub(super) fn to_section(read: &ClauseRead, vocab: &[String], out: &mut Out) -> Result<Value> {
    read.check_vocab(vocab).map_err(|_| invalid())?;
    out.mask(LINKS, &read.data.links);
    out.mask(COMMON, &read.data.common);
    serde_json::to_value(read).map_err(|e| Error::Format(e.to_string()))
}
