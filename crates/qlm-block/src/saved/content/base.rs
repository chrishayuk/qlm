//! The base model: what it learned about each word, how it addresses, and its readout.
use crate::saved::{
    content::table::{self, Shape, Words},
    content::{memory, settings},
    draft::Draft,
    meaning,
    revision::{field, flag, uint, Node, Revision},
    schema::{axis, name, role},
    Refusal, Result,
};
use crate::{Addressing, Arm, AttentionConfig, Embeddings, Model, Readout, Relevance};
use knotrail::{ordered2::Value, Id};

const ATTENTION: &str = "attention";
const WIDTH: &str = "width";
const KEY_WIDTH: &str = "key_width";
const TOP: &str = "top";
/// The widest state that a model can say it has. Sizes made from it stay numbers that the engine can hold.
const MOST_WIDTH: usize = u32::MAX as usize;
const BANDS: [&str; 3] = ["band_0", "band_1", "band_2"];
const DISTANCES: [&str; 4] = ["distance_0", "distance_1", "distance_2", "distance_3"];
const EMBEDDING: Shape = Shape {
    row_is: axis::INPUTS,
    place_is: axis::FEATURES,
};
const KEYS: Shape = Shape {
    row_is: axis::INPUTS,
    place_is: axis::FEATURES,
};
const RELEVANCE: Shape = Shape {
    row_is: axis::FEATURES,
    place_is: axis::FEATURES,
};
const QUERY_BANDS: Shape = Shape {
    row_is: axis::BANDS,
    place_is: axis::FEATURES,
};
/// A row holds an outcome's weights, so changing what one word needs changes one row.
const READOUT: Shape = Shape {
    row_is: axis::OUTCOMES,
    place_is: axis::FEATURES,
};

/// The properties of the model's node.
pub fn properties(m: &Model) -> Result<Vec<(&'static str, Value<'_>)>> {
    if m.arm.memory != m.memory.is_some() {
        return Err("the model's stages and its key-value memory disagree".into());
    }
    let n = |n: usize| Value::Uint(n as u64);
    let mut all = vec![
        (name::MEANING, Value::Text(meaning::BASE)),
        (ATTENTION, Value::Bool(m.arm.attention)),
        (WIDTH, n(m.d())),
        (KEY_WIDTH, n(m.address.q1)),
        (TOP, n(m.top)),
    ];
    all.extend(BANDS.into_iter().zip(m.address.bands.map(n)));
    all.extend(DISTANCES.into_iter().zip(m.relevance.bb.map(Value::Float)));
    Ok(all)
}
pub fn write(draft: &mut Draft, model: Id, words: Words<'_>, m: &Model) -> Result<()> {
    let d = m.d();
    let (rows, v1) = (m.readout.din + 1, m.readout.v1);
    let readout = transposed(&m.readout.w, rows, v1);
    let key = m.address.q1;
    let tables = [
        (
            role::EMBEDDING,
            table::write(draft, EMBEDDING, words, d, embedding(&m.embed.table())?)?,
        ),
        (
            role::ADDRESS_KEYS,
            table::write(draft, KEYS, words, key, &m.address.eq1)?,
        ),
        (
            role::RELEVANCE,
            table::write(draft, RELEVANCE, words, key, &m.relevance.m)?,
        ),
        (
            role::READOUT,
            table::write(draft, READOUT, words, rows, &readout)?,
        ),
        (
            role::SETTINGS,
            settings::write(draft, &m.attention.to_json())?,
        ),
    ];
    for (role, id) in tables {
        draft.link(model, role, id)?;
    }
    if let Some(v) = &m.values {
        let table = table::write(draft, EMBEDDING, words, d, embedding(&v.table())?)?;
        draft.link(model, role::READ_VALUES, table)?;
    }
    if let Some(q) = &m.relevance.qb {
        let table = table::write(draft, QUERY_BANDS, words, key, q)?;
        draft.link(model, role::QUERY_BANDS, table)?;
    }
    if let Some(memory) = &m.memory {
        let memory = memory::write(draft, words, memory)?;
        draft.link(model, role::MEMORY, memory)?;
    }
    Ok(())
}
/// Later stages square what they make of an embedding.
fn embedding(values: &[f64]) -> Result<&[f64]> {
    crate::bounds::numbers("an embedding", values)?;
    Ok(values)
}
/// A matrix of `rows` rows, by its columns.
fn transposed(m: &[f64], rows: usize, columns: usize) -> Vec<f64> {
    (0..columns)
        .flat_map(|c| (0..rows).map(move |r| m[r * columns + c]))
        .collect()
}

pub fn read(
    saved: &Revision<'_>,
    node: &Node<'_, '_>,
    words: Words<'_>,
    id: String,
) -> Result<Model> {
    let model = node.id();
    let n = |name| field(node, name, uint);
    let real = |name| field(node, name, crate::saved::revision::real);
    let width = |name| match n(name)? {
        n if (1..=MOST_WIDTH).contains(&n) => Ok(n),
        n => Err(Refusal::from(format!("no model has a {name} of {n}"))),
    };
    let (d, key, v) = (width(WIDTH)?, width(KEY_WIDTH)?, words.words.len());
    let one = |role| saved.maybe(model, role);
    let memory = one(role::MEMORY)?;
    let arm = Arm {
        attention: field(node, ATTENTION, flag)?,
        memory: memory.is_some(),
    };
    let state = d * (1 + usize::from(arm.attention));
    let din = d * arm.blocks();
    let get = |role, shape, width| {
        table::read::<f64>(saved, saved.one(model, role)?, shape, words, width)
    };
    let readout = get(role::READOUT, READOUT, din + 1)?;
    let attention: serde_json::Value = settings::of(saved, model)?;
    let config = AttentionConfig::from_json(&attention)?;
    settings::whole(&attention, config.to_json())?;
    let values = one(role::READ_VALUES)?
        .map(|t| table::read(saved, t, EMBEDDING, words, d))
        .transpose()?;
    let embed = get(role::EMBEDDING, EMBEDDING, d)?;
    embedding(&embed)?;
    embedding(values.as_deref().unwrap_or_default())?;
    let bands = one(role::QUERY_BANDS)?
        .map(|t| table::read(saved, t, QUERY_BANDS, words, key))
        .transpose()?;
    if bands
        .as_ref()
        .is_some_and(|b: &Vec<f64>| b.len() != DISTANCES.len() * key)
    {
        return Err("a query adds one row for each band of distance".into());
    }
    Ok(Model {
        id,
        derivation: None,
        arm,
        v,
        embed: Embeddings::dense(d, embed),
        values: values.map(|v| Embeddings::dense(d, v)),
        address: Addressing {
            q1: key,
            eq1: get(role::ADDRESS_KEYS, KEYS, key)?,
            bands: [n(BANDS[0])?, n(BANDS[1])?, n(BANDS[2])?],
        },
        relevance: Relevance {
            m: get(role::RELEVANCE, RELEVANCE, key)?,
            bb: [
                real(DISTANCES[0])?,
                real(DISTANCES[1])?,
                real(DISTANCES[2])?,
                real(DISTANCES[3])?,
            ],
            qb: bands,
        },
        top: n(TOP)?,
        attention: config,
        memory: memory
            .map(|m| memory::read(saved, m, words, state, d))
            .transpose()?,
        readout: Readout {
            din,
            v1: v + 1,
            w: transposed(&readout, v + 1, din + 1),
        },
    })
}
