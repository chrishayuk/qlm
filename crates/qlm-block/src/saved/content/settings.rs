//! A read's settings as typed nodes: a record's scalars are properties, its records and lists are nodes it uses.
//! Works for any type that says its fields through serde, and refuses what it cannot represent.
use crate::saved::{
    draft::Draft,
    revision::{field, text, Revision},
    schema::{label, name, role},
    Result,
};
use knotrail::{ordered2::Value as Property, Id};
use serde::{de::DeserializeOwned, Serialize};
use serde_json::{Map, Value};

/// A list's scalars are properties too, named by their place.
const PLACE: &str = "at_";

pub fn write(draft: &mut Draft, settings: &impl Serialize) -> Result<Id> {
    node(draft, &serde_json::to_value(settings)?, Nulls::Absent)
}
/// For records that are data and no type's: a null in one is not the same as an absent field, and has its own node.
pub fn write_exactly(draft: &mut Draft, v: &Value) -> Result<Id> {
    node(draft, v, Nulls::Kept)
}
/// What becomes of a null: a type reads an absent field as one, but a record that is only data does not.
#[derive(Clone, Copy, PartialEq)]
enum Nulls {
    Absent,
    Kept,
}
/// Whether the store takes it as the name of a property or of a use.
fn is_name(k: &str) -> bool {
    let mut c = k.chars();
    c.next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && c.all(|c| c.is_ascii_alphanumeric() || c == '_')
}
/// A record whose keys are texts: a node for each entry, which says its key and has the value like a record would.
fn map(draft: &mut Draft, o: &Map<String, Value>, nulls: Nulls) -> Result<Id> {
    let id = draft.node(label::MAP, &[])?;
    for (k, v) in o {
        let mut fields = vec![(name::TEXT, Property::Text(k))];
        let nested = matches!(v, Value::Object(_) | Value::Array(_) | Value::Null);
        if !nested {
            fields.push((name::VALUES, scalar(v)?));
        }
        let entry = draft.node(label::ENTRY, &fields)?;
        draft.link(id, role::ITEM, entry)?;
        if nested {
            let child = node(draft, v, nulls)?;
            draft.link(entry, role::ITEM, child)?;
        }
    }
    Ok(id)
}
fn read_map(saved: &Revision<'_>, id: Id) -> Result<Value> {
    saved.node(id, label::MAP)?;
    let mut all = Map::new();
    for e in saved.uses(id, role::ITEM)? {
        let entry = saved.node(e, label::ENTRY)?;
        let v = match entry.get(name::VALUES) {
            Some(v) if saved.maybe(e, role::ITEM)?.is_none() => {
                json(v).ok_or("an entry of no settings' type")?
            }
            Some(_) => return Err(format!("entry {e} has two values").into()),
            None => value(saved, saved.one(e, role::ITEM)?)?,
        };
        let key = field(&entry, name::TEXT, text)?;
        if all.insert(key.into(), v).is_some() {
            return Err(format!("map {id} says {key} twice").into());
        }
    }
    Ok(Value::Object(all))
}
fn json(v: Property<'_>) -> Option<Value> {
    Some(match v {
        Property::Bool(b) => b.into(),
        Property::Text(s) => s.into(),
        Property::Uint(n) => n.into(),
        Property::Int(n) => n.into(),
        Property::Float(x) => x.into(),
        _ => return None,
    })
}
fn node(draft: &mut Draft, v: &Value, nulls: Nulls) -> Result<Id> {
    match v {
        Value::Null if nulls == Nulls::Kept => return Ok(draft.node(label::NOTHING, &[])?),
        Value::Object(o) if !o.keys().all(|k| is_name(k)) => return map(draft, o, nulls),
        Value::Array(a) if nulls == Nulls::Absent && a.contains(&Value::Null) => {
            return Err("a list with a gap".into())
        }
        _ => {}
    }
    let place = |i: usize| format!("{PLACE}{i:06}");
    let (label, entries): (_, Vec<(String, &Value)>) = match v {
        Value::Object(o) => (
            label::SETTINGS,
            o.iter().map(|(k, v)| (k.clone(), v)).collect(),
        ),
        Value::Array(a) => (
            label::LIST,
            a.iter().enumerate().map(|(i, v)| (place(i), v)).collect(),
        ),
        scalar => return Err(format!("settings are a record or a list, not {scalar}").into()),
    };
    let (mut fields, mut nested) = (vec![], vec![]);
    for (k, v) in &entries {
        match v {
            Value::Null if nulls == Nulls::Absent => {}
            Value::Object(_) | Value::Array(_) | Value::Null => nested.push((k, *v)),
            v => fields.push((k.as_str(), scalar(v)?)),
        }
    }
    let id = draft.node(label, &fields)?;
    for (k, v) in nested {
        let child = node(draft, v, nulls)?;
        draft.link(id, k, child)?;
    }
    Ok(id)
}
fn scalar(v: &Value) -> Result<Property<'_>> {
    Ok(match v {
        Value::Bool(b) => Property::Bool(*b),
        Value::String(s) => Property::Text(s),
        Value::Number(n) => match (n.as_u64(), n.as_i64(), n.as_f64()) {
            (Some(n), ..) => Property::Uint(n),
            (_, Some(n), _) => Property::Int(n),
            (.., Some(x)) => Property::Float(x),
            _ => return Err(format!("no such number: {n}").into()),
        },
        v => return Err(format!("not a scalar: {v}").into()),
    })
}

/// The settings at `id`, as the type that wrote them. A field that the type does not take in is refused.
pub fn read<T: Serialize + DeserializeOwned>(saved: &Revision<'_>, id: Id) -> Result<T> {
    taken(&value(saved, id)?)
}
/// These settings as their type, if it takes in all that they say.
pub fn taken<T: Serialize + DeserializeOwned>(found: &Value) -> Result<T> {
    let read = T::deserialize(found)?;
    whole(found, serde_json::to_value(&read)?)?;
    Ok(read)
}
/// Refuses settings of which something was not taken in: `again` is how what was read would be saved.
pub fn whole(found: &Value, again: Value) -> Result<()> {
    match without_nulls(found.clone()) == without_nulls(again) {
        true => Ok(()),
        false => Err("settings that say more than the engine reads, or say it otherwise".into()),
    }
}
/// A type's own null is an absent field.
fn without_nulls(v: Value) -> Value {
    match v {
        Value::Object(o) => (o.into_iter())
            .filter(|(_, v)| !v.is_null())
            .map(|(k, v)| (k, without_nulls(v)))
            .collect(),
        Value::Array(a) => a.into_iter().map(without_nulls).collect(),
        v => v,
    }
}
fn value(saved: &Revision<'_>, id: Id) -> Result<Value> {
    let node = saved.any(id)?;
    if node.label() == label::NOTHING {
        saved.node(id, label::NOTHING)?;
        return Ok(Value::Null);
    }
    if node.label() == label::MAP {
        return read_map(saved, id);
    }
    let mut fields = Map::new();
    for (k, v) in node.properties() {
        let v = json(v).ok_or_else(|| format!("settings {id} have a {k} of no settings' type"))?;
        fields.insert(k.into(), v);
    }
    for (role, child) in saved.every_use(id)? {
        if fields.insert(role.into(), value(saved, child)?).is_some() {
            return Err(format!("settings {id} say {role} twice").into());
        }
    }
    match node.label() {
        label::SETTINGS => Ok(Value::Object(fields)),
        label::LIST => {
            let mut all: Vec<_> = fields.into_iter().collect();
            all.sort_by(|a, b| a.0.cmp(&b.0));
            let in_place = |(i, (k, _)): (usize, &(String, Value))| *k == format!("{PLACE}{i:06}");
            match all.iter().enumerate().all(in_place) {
                true => Ok(all.into_iter().map(|(_, v)| v).collect()),
                false => Err(format!("list {id} has a gap").into()),
            }
        }
        other => Err(format!("{other} {id} is no settings").into()),
    }
}
/// The settings that `owner` uses as [`role::SETTINGS`].
pub fn of<T: Serialize + DeserializeOwned>(saved: &Revision<'_>, owner: Id) -> Result<T> {
    read(saved, saved.one(owner, role::SETTINGS)?)
}
