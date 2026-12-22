//! `config.occurrence_read`: one policy form ([`crate::occurrence::Form`]). The reuse form's rarity table travels as
//! the array `occurrence_read_rarity` (`<f8 [V1]`).
use super::fields::{floats, Out};
use crate::lexical::Rows;
use crate::occurrence::Form;
use qlm_format::{Checkpoint, Error, Result};
use serde_json::Value;

const RARITY: &str = "occurrence_read_rarity";

pub(super) fn from_section(ck: &Checkpoint, v: &Value, v1: usize) -> Result<Form> {
    let mut form = Form::admitted(v, ck.format_version(), Some(v1))?;
    if let Form::Reuse(r) = &mut form {
        r.rarity = floats(ck, RARITY, &[Some(v1)])?.data.to_vec();
        r.rows = Rows::of(&ck.vocab).into();
    }
    Ok(form)
}

pub(super) fn to_section(form: &Form, out: &mut Out) -> Result<Value> {
    if let Form::Reuse(r) = form {
        out.float(RARITY, vec![r.rarity.len()], r.rarity.clone());
    }
    form.to_value().map_err(|e| Error::Format(e.to_string()))
}
