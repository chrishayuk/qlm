//! `config.occurrence_read`: one policy form ([`crate::occurrence::Form`]). A fitted read's rarity table travels as
//! the array `occurrence_read_rarity` (`<f8 [V1]`).
use super::fields::{floats, Out};
use crate::lexical::Rows;
use crate::occurrence::{new_words::Data, Form};
use crate::WordAssociations;
use qlm_format::{Checkpoint, Error, Result};
use serde_json::Value;
use std::sync::Arc;

const RARITY: &str = "occurrence_read_rarity";

/// `associations` is the checkpoint's own section, which the new-word form reads.
pub(super) fn from_section(
    ck: &Checkpoint,
    v: &Value,
    v1: usize,
    associations: Option<&Arc<WordAssociations>>,
) -> Result<Form> {
    let mut form = Form::admitted(v, ck.format_version(), Some(v1))?;
    let rarity = || Ok::<_, Error>(floats(ck, RARITY, &[Some(v1)])?.data.to_vec());
    match &mut form {
        Form::Reuse(r) => {
            r.rarity = rarity()?;
            r.rows = Rows::of(v1).into();
        }
        Form::NewWords(r) => {
            let table = associations.ok_or_else(crate::occurrence::invalid_policy)?;
            r.data = Data::new(rarity()?, Arc::clone(table)).into();
        }
        Form::Rules(_) => (),
    }
    Ok(form)
}

pub(super) fn to_section(form: &Form, out: &mut Out) -> Result<Value> {
    let rarity = match form {
        Form::Reuse(r) => Some(&r.rarity[..]),
        Form::NewWords(r) => Some(r.data.rarity()),
        Form::Rules(_) => None,
    };
    if let Some(r) = rarity {
        out.float(RARITY, vec![r.len()], r.to_vec());
    }
    form.to_value().map_err(|e| Error::Format(e.to_string()))
}
