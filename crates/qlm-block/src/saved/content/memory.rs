//! The key-value memory: its keys, their values, and the training positions that support each key.
use crate::memory::{Memory, Support};
use crate::saved::{
    content::table::{self, Shape, Words},
    draft::Draft,
    revision::{field, real, uint, Revision},
    schema::{axis, label},
    Result,
};
use knotrail::{ordered2::Value, Id};

const TAU: &str = "tau";
const SOFT: &str = "soft";
const SEMANTICS: &str = "semantics";
/// How many training positions were assigned to keys. Absent where the memory's version records none.
const POSITIONS: &str = "positions";
const NAMES: [&str; 4] = [TAU, SOFT, SEMANTICS, POSITIONS];
const KEYS: &str = "keys";
const VALUES: &str = "values";
const SUPPORT: &str = "support";
const ROLES: [&str; 3] = [KEYS, VALUES, SUPPORT];
const PER_KEY: Shape = Shape {
    row_is: axis::MEMORY_KEYS,
    place_is: axis::FEATURES,
};
/// The version whose contract asks for every key's support.
const SUPPORTED: u32 = 2;

pub fn write(draft: &mut Draft, words: Words<'_>, m: &Memory) -> Result<Id> {
    if (m.semantics == SUPPORTED) != m.support.is_some() {
        return Err(
            "a memory records its keys' support exactly when its version asks for it".into(),
        );
    }
    let mut says = vec![
        (TAU, Value::Float(m.tau)),
        (SOFT, Value::Uint(m.soft as u64)),
        (SEMANTICS, Value::Uint(m.semantics.into())),
    ];
    if let Some(s) = &m.support {
        says.push((POSITIONS, Value::Float(s.positions)));
    }
    let node = draft.node(label::MEMORY, &says)?;
    let support = m.support.as_ref().map(|s| (SUPPORT, 1, &s.counts));
    let tables = [(KEYS, m.din, &m.keys), (VALUES, m.d, &m.vals)];
    for (role, width, values) in tables.into_iter().chain(support) {
        let table = table::write(draft, PER_KEY, words, width, values)?;
        draft.link(node, role, table)?;
    }
    Ok(node)
}

/// The memory at `id`, over states of `din` numbers and embeddings of `d`.
pub fn read(
    saved: &Revision<'_>,
    id: Id,
    words: Words<'_>,
    din: usize,
    d: usize,
) -> Result<Memory> {
    let node = saved.node(id, label::MEMORY, &NAMES, &ROLES)?;
    let get = |role, width| table::read(saved, saved.one(id, role)?, PER_KEY, words, width);
    let (tau, soft) = (field(&node, TAU, real)?, field(&node, SOFT, uint)?);
    let memory = Memory::new(din, d, get(KEYS, din)?, get(VALUES, d)?, tau, soft);
    if memory.vals.len() != memory.len() * d {
        return Err("the memory has not one value for each key".into());
    }
    let has_support = !saved.uses(id, SUPPORT)?.is_empty();
    match (field(&node, SEMANTICS, uint)? as u32, has_support) {
        (1, false) if node.record.get(POSITIONS).is_none() => {
            memory.validate()?;
            Ok(memory)
        }
        (SUPPORTED, true) => {
            let support = Support {
                counts: get(SUPPORT, 1)?,
                positions: field(&node, POSITIONS, real)?,
            };
            Ok(memory.v2().supported(support)?)
        }
        (version, _) => Err(format!("no memory of version {version} says this").into()),
    }
}
