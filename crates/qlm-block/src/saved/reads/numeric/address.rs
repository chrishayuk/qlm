//! The learned table that says when each numeric read applies, by families of features of the place.
use super::gate;
use crate::compose::AddressTable;
use crate::saved::{
    content::settings,
    content::table::{self, Shape, Words},
    draft::Draft,
    revision::Revision,
    schema::{axis, label, role},
    Result,
};
use knotrail::Id;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

const CLASS_OF: &str = "class_of";
const VALUE: &str = "value_gate";
const YES_NO: &str = "yes_no_gate";
const PER_OUTCOME: Shape = Shape {
    row_is: axis::OUTCOMES,
    place_is: axis::FEATURES,
};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Families {
    families: Vec<String>,
    bins: Vec<Vec<u64>>,
}

pub fn write(draft: &mut Draft, words: Words<'_>, a: &AddressTable) -> Result<Id> {
    let node = draft.node(label::ADDRESS, &[])?;
    let set = settings::write(
        draft,
        &Families {
            families: a.families.clone(),
            bins: a.bins.clone(),
        },
    )?;
    draft.link(node, role::SETTINGS, set)?;
    let classes = table::write(draft, PER_OUTCOME, words, 1, &a.classes)?;
    draft.link(node, CLASS_OF, classes)?;
    for (role, g) in [(VALUE, Some(&a.value)), (YES_NO, a.boolean.as_ref())] {
        if let Some(g) = g {
            let g = gate::write(draft, words, g)?;
            draft.link(node, role, g)?;
        }
    }
    Ok(node)
}
pub fn read(saved: &Revision<'_>, id: Id, words: Words<'_>) -> Result<AddressTable> {
    saved.node(
        id,
        label::ADDRESS,
        &[],
        &[role::SETTINGS, CLASS_OF, VALUE, YES_NO],
    )?;
    let set: Families = settings::of(saved, id)?;
    let classes = table::read(saved, saved.one(id, CLASS_OF)?, PER_OUTCOME, words, 1)?;
    let gate = |role| gate::read(saved, saved.one(id, role)?, words).map(Arc::new);
    let yes_no = match saved.uses(id, YES_NO)?[..] {
        [] => None,
        _ => Some(gate(YES_NO)?),
    };
    Ok(AddressTable::new(
        set.families,
        set.bins,
        Arc::new(classes),
        gate(VALUE)?,
        yes_no,
        words.words.len() + 1,
    )?)
}
