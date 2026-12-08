//! Effects as JSON, beside the capability JSON of their programs.
//!
//! An effect refers to its programs by capability id; the programs themselves are written as
//! capabilities (`crate::capability::json::capabilities_json`, the store form `{"capabilities": {ID: ...}}`),
//! and read back into a [`Library`] that resolves the ids:
//!
//! ```text
//! {"arity": 2, "updates": ["keep", {"set": "<capability id>"}, "unknown"], "query": null | "<capability id>"}
//! ```
//!
//! Fields are checked strictly (an unknown field is refused), and an effect read back has the id it
//! was written with.

use super::{Effect, EffectError, Update};
use crate::capability::{Id, Library};
use serde_json::{json, Map, Value};

/// `effect` as JSON (its programs must be written as capabilities beside it: [`Effect::insert_into`]).
pub fn effect_json(effect: &Effect) -> Result<Value, EffectError> {
    effect.check()?;
    let id = |op| crate::capability::id(op).map_err(EffectError::Capability);
    let updates = (effect.updates.iter())
        .map(|u| {
            Ok(match u {
                Update::Keep => json!("keep"),
                Update::Unknown => json!("unknown"),
                Update::Set(op) => json!({"set": id(op)?.to_string()}),
            })
        })
        .collect::<Result<Vec<_>, EffectError>>()?;
    let query = match &effect.query {
        None => Value::Null,
        Some(q) => json!(id(q)?.to_string()),
    };
    Ok(json!({"arity": effect.arity, "updates": updates, "query": query}))
}

/// The effect `v` describes, its programs resolved in `library`; checked whole.
pub fn effect_from_json(v: &Value, library: &Library) -> Result<Effect, String> {
    let o = v.as_object().ok_or("an effect must be an object")?;
    only(o, "effect", &["arity", "updates", "query"])?;
    let arity = (o.get("arity").and_then(Value::as_u64)).ok_or("`arity` must be a whole number")?;
    let program = |s: &Value| -> Result<_, String> {
        let id: Id = (s.as_str().ok_or("a program id must be a string")?)
            .parse()
            .map_err(|e| format!("{e:?}"))?;
        library.get(id).map_err(|e| format!("{e:?}"))
    };
    let updates = (o.get("updates").and_then(Value::as_array))
        .ok_or("`updates` must be an array")?
        .iter()
        .map(|u| match u {
            Value::String(s) if s == "keep" => Ok(Update::Keep),
            Value::String(s) if s == "unknown" => Ok(Update::Unknown),
            Value::Object(m) => {
                only(m, "update", &["set"])?;
                Ok(Update::Set(program(
                    m.get("set").ok_or("an update object has `set`")?,
                )?))
            }
            _ => Err("an update is \"keep\", \"unknown\" or {\"set\": ID}".to_string()),
        })
        .collect::<Result<_, String>>()?;
    let query = match o.get("query") {
        None | Some(Value::Null) => None,
        Some(q) => Some(program(q)?),
    };
    let e = Effect {
        arity: usize::try_from(arity).map_err(|_| "`arity` too large")?,
        updates,
        query,
    };
    e.check().map_err(|e| format!("effect: {e:?}"))?;
    Ok(e)
}

fn only(o: &Map<String, Value>, what: &str, allowed: &[&str]) -> Result<(), String> {
    match o.keys().find(|k| !allowed.contains(&k.as_str())) {
        Some(k) => Err(format!("{what}: unknown field `{k}`")),
        None => Ok(()),
    }
}
