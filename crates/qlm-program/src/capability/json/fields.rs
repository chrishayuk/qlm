//! Strict reading of JSON objects: required fields, unknown fields refused, limits positive. The capability
//! forms use these, and so does `qlm-synth`'s request form (one implementation).

use serde_json::Value;

/// The field `key` of `v`, required.
pub fn field<'a>(v: &'a Value, key: &str) -> Result<&'a Value, String> {
    v.get(key).ok_or_else(|| format!("missing field `{key}`"))
}

/// Refuses any field of the object `v` that is not in `known`.
pub fn only(v: &Value, what: &str, known: &[&str]) -> Result<(), String> {
    let o = v
        .as_object()
        .ok_or_else(|| format!("{what} must be an object"))?;
    match o.keys().find(|k| !known.contains(&k.as_str())) {
        Some(k) => Err(format!("{what}: unknown field `{k}`")),
        None => Ok(()),
    }
}

/// A limit: a positive integer.
pub fn limit(v: &Value, key: &str) -> Result<u64, String> {
    match uint(v, key)? {
        0 => Err(format!("`{key}` must be positive")),
        n => Ok(n),
    }
}

/// A non-negative integer field.
pub fn uint(v: &Value, key: &str) -> Result<u64, String> {
    field(v, key)?
        .as_u64()
        .ok_or_else(|| format!("`{key}` must be a non-negative integer"))
}

/// An array of integers.
pub fn ints(v: &Value, what: &str) -> Result<Vec<i64>, String> {
    let items = v
        .as_array()
        .ok_or_else(|| format!("`{what}` must be an array"))?;
    items
        .iter()
        .map(|x| {
            x.as_i64()
                .ok_or_else(|| format!("`{what}` holds a non-integer"))
        })
        .collect()
}
