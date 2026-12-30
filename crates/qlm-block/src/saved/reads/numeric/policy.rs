//! What scores a derivation: a policy's learned parameters, each by its name.
use super::VECTORS;
use crate::saved::{
    content::settings,
    content::table::{self, Shape, Words},
    draft::Draft,
    revision::{field, text, uint, Revision},
    schema::{axis, label, name},
    Result,
};
use crate::sections::ReadPolicySection;
use knotrail::{ordered2::Value, Id};
use qlm_format::Array;

const PARAMETER: &str = "parameter";
const DESCRIPTION: &str = "description";
const VALUES: &str = "values";
const WIDTH: &str = "width";
/// A parameter by word follows the vocabulary; another one has rows of its own.
const OWN: Shape = Shape {
    row_is: "own",
    place_is: axis::FEATURES,
};
pub fn write(
    draft: &mut Draft,
    words: Words<'_>,
    p: &ReadPolicySection,
    by_word: [&str; 2],
) -> Result<Id> {
    let node = draft.node(label::READ_POLICY, &[(name::KIND, Value::Text(&p.name))])?;
    let description = settings::write_exactly(draft, &p.description)?;
    draft.link(node, DESCRIPTION, description)?;
    for (n, a) in &p.params {
        let mut fields = vec![(name::TEXT, Value::Text(n))];
        let width = match a.shape[..] {
            [_] => 1,
            [_, width] => {
                fields.push((WIDTH, Value::Uint(width as u64)));
                width
            }
            _ => return Err(format!("{n} is no vector or table").into()),
        };
        let parameter = draft.node(label::PARAMETER, &fields)?;
        draft.link(node, PARAMETER, parameter)?;
        let shape = if by_word.contains(&n.as_str()) {
            VECTORS
        } else {
            OWN
        };
        let values = table::write(draft, shape, words, width, &a.data)?;
        draft.link(parameter, VALUES, values)?;
    }
    Ok(node)
}
pub fn read(saved: &Revision<'_>, id: Id, words: Words<'_>) -> Result<ReadPolicySection> {
    let node = saved.node(
        id,
        label::READ_POLICY,
        &[name::KIND],
        &[DESCRIPTION, PARAMETER],
    )?;
    let parameter = |p: Id| -> Result<(String, Array)> {
        let node = saved.node(p, label::PARAMETER, &[name::TEXT, WIDTH], &[VALUES])?;
        let width = node
            .record
            .get(WIDTH)
            .map(|_| field(&node, WIDTH, uint))
            .transpose()?;
        let values = saved.one(p, VALUES)?;
        let by_word = field(&saved.0.get(values)?, name::ROW_IS, text)? == VECTORS.row_is;
        let shape = if by_word { VECTORS } else { OWN };
        let data = table::read(saved, values, shape, words, width.unwrap_or(1))?;
        let rows = data.len() / width.unwrap_or(1);
        let shape = [rows].into_iter().chain(width).collect();
        Ok((
            field(&node, name::TEXT, text)?.into(),
            Array::new(shape, data),
        ))
    };
    Ok(ReadPolicySection {
        name: field(&node, name::KIND, text)?.into(),
        description: settings::read(saved, saved.one(id, DESCRIPTION)?)?,
        params: saved
            .uses(id, PARAMETER)?
            .into_iter()
            .map(parameter)
            .collect::<Result<_>>()?,
    })
}
