//! `config.clause_read`: the policy of [`crate::clause_read::ClauseRead`]. Its word tables travel as the arrays
//! `clause_read_links` and `clause_read_common` (`|u1 [V]`).
use super::fields::{mask, Out};
use crate::clause_read::{ClauseRead, Data, SEMANTICS};
use qlm_format::{Checkpoint, Error, NativeRefusal, Result};
use serde_json::Value;

const LINKS: &str = "clause_read_links";
const COMMON: &str = "clause_read_common";

pub(crate) fn invalid() -> Error {
    Error::Native(NativeRefusal::Unadmitted(
        "config.clause_read: invalid policy",
    ))
}

/// The key a clause read records its semantics under.
const SEMANTICS_KEY: &str = "semantics";

pub(super) fn from_section(ck: &Checkpoint, v: &Value) -> Result<ClauseRead> {
    let recorded = v.get(SEMANTICS_KEY).map(|s| s.as_str().map(String::from));
    if recorded.as_ref().is_none_or(|r| r.as_deref() != Some(SEMANTICS)) {
        return Err(Error::Native(NativeRefusal::FittedUnder {
            section: crate::clause_read::NAME,
            recorded: recorded.flatten(),
            runs: SEMANTICS,
        }));
    }
    let mut read = ClauseRead::header(v).ok_or_else(invalid)?;
    let words = ck.vocab.len();
    read.data = Data {
        links: mask(ck, LINKS, words)?,
        common: mask(ck, COMMON, words)?,
    }
    .into();
    read.check_vocab(&ck.vocab).map_err(|_| invalid())?;
    Ok(read)
}

pub(super) fn to_section(read: &ClauseRead, vocab: &[String], out: &mut Out) -> Result<Value> {
    read.check_vocab(vocab).map_err(|_| invalid())?;
    out.mask(LINKS, &read.data.links);
    out.mask(COMMON, &read.data.common);
    serde_json::to_value(read).map_err(|e| Error::Format(e.to_string()))
}
