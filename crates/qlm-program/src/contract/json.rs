//! The JSON form of a contract. Reading is strict: every field of the format, nothing else, and every integer
//! a decimal string in canonical text. Writing gives the canonical record ([`Contract::canonical`], parsed).

use super::{Contract, ContractError, ContractId, Input, Limit, Limits, Type, FORMAT};
use crate::capability::Id;
use qlm_alu::BigInt;
use serde_json::{Map, Value};
use std::collections::BTreeMap;

fn shape(what: &str) -> ContractError {
    ContractError::Shape(what.to_string())
}

/// `v` as an object with exactly the fields `names`.
fn object<'a>(
    v: &'a Value,
    what: &str,
    names: &[&str],
) -> Result<&'a Map<String, Value>, ContractError> {
    let o = v
        .as_object()
        .ok_or_else(|| shape(&format!("{what} must be an object")))?;
    if let Some(k) = o.keys().find(|k| !names.contains(&k.as_str())) {
        return Err(ContractError::UnknownField(format!("{what}.{k}")));
    }
    if let Some(n) = names.iter().find(|n| !o.contains_key(**n)) {
        return Err(ContractError::MissingField(format!("{what}.{n}")));
    }
    Ok(o)
}

fn string<'a>(v: &'a Value, field: &str) -> Result<&'a str, ContractError> {
    v.as_str()
        .ok_or_else(|| shape(&format!("{field} must be a string")))
}

/// Canonical decimal text: `0`, or an optional `-` and digits not starting with `0`. At most `digits` digits.
fn canonical_decimal(s: &str, digits: usize) -> bool {
    let d = s.strip_prefix('-').unwrap_or(s);
    !d.is_empty()
        && d.len() <= digits
        && d.bytes().all(|b| b.is_ascii_digit())
        && (d == "0" && s == "0" || !d.starts_with('0'))
}

fn integer(v: &Value, field: &str, digits: usize) -> Result<BigInt, ContractError> {
    let s = string(v, field)?;
    let bad = || ContractError::Integer {
        field: field.to_string(),
        text: s.to_string(),
    };
    if !canonical_decimal(s, digits) {
        return Err(bad());
    }
    s.parse().map_err(|_| bad())
}

fn limit(o: &Map<String, Value>, name: &str, digits: usize) -> Result<u64, ContractError> {
    let field = format!("limits.{name}");
    let i = integer(&o[name], &field, digits)?;
    if i < BigInt::from(0) {
        return Err(ContractError::Integer {
            field,
            text: i.to_string(),
        });
    }
    u64::try_from(&i).map_err(|_| ContractError::LimitTooLarge {
        field,
        text: i.to_string(),
    })
}

fn kind(v: &Value, field: &str) -> Result<Type, ContractError> {
    let s = string(v, field)?;
    Type::from_name(s).ok_or_else(|| ContractError::Type(s.to_string()))
}

fn program(s: &str) -> Result<Id, ContractError> {
    s.parse().map_err(|_| ContractError::BadId(s.to_string()))
}

/// Reads a contract. `digits` bounds the length of every integer's text (the caller's limit: a bound has no
/// size limit of its own). Refused: a `format` other than [`FORMAT`], an unknown or missing field, an integer
/// that is not a canonical decimal string, a negative limit or one above 2^64 - 1, an unknown type, an id
/// that is not 64 lower-case hexadecimal digits, and an argument whose `min` is above its `max`.
pub fn contract(v: &Value, digits: usize) -> Result<Contract, ContractError> {
    let names = ["calls", "format", "inputs", "limits", "outputs", "program"];
    let o = object(v, "contract", &names)?;
    let format = string(&o["format"], "format")?;
    if format != FORMAT {
        return Err(ContractError::Format(format.to_string()));
    }
    let inputs = (o["inputs"]
        .as_array()
        .ok_or_else(|| shape("inputs must be an array"))?)
    .iter()
    .enumerate()
    .map(|(i, e)| {
        let e = object(e, &format!("inputs[{i}]"), &["max", "min", "type"])?;
        Ok(Input {
            kind: kind(&e["type"], "type")?,
            min: integer(&e["min"], &format!("inputs[{i}].min"), digits)?,
            max: integer(&e["max"], &format!("inputs[{i}].max"), digits)?,
        })
    })
    .collect::<Result<Vec<_>, ContractError>>()?;
    let outputs = (o["outputs"]
        .as_array()
        .ok_or_else(|| shape("outputs must be an array"))?)
    .iter()
    .map(|t| kind(t, "outputs"))
    .collect::<Result<Vec<_>, _>>()?;
    let l = object(
        &o["limits"],
        "limits",
        &[
            Limit::ResultBits.name(),
            Limit::StoreBits.name(),
            Limit::TotalSteps.name(),
            Limit::WorkBits.name(),
        ],
    )?;
    let limits = Limits {
        total_steps: limit(l, Limit::TotalSteps.name(), digits)?,
        result_bits: limit(l, Limit::ResultBits.name(), digits)?,
        work_bits: limit(l, Limit::WorkBits.name(), digits)?,
        store_bits: limit(l, Limit::StoreBits.name(), digits)?,
    };
    let mut calls = BTreeMap::new();
    let named = o["calls"]
        .as_object()
        .ok_or_else(|| shape("calls must be an object"))?;
    for (p, c) in named {
        let c: ContractId = string(c, "calls")?.parse()?;
        calls.insert(program(p)?, c);
    }
    let contract = Contract {
        program: program(string(&o["program"], "program")?)?,
        inputs,
        outputs,
        limits,
        calls,
    };
    contract.validate()?;
    Ok(contract)
}

/// The record of a contract (its canonical form as a JSON value; read back by [`contract`]).
pub fn contract_json(c: &Contract) -> Value {
    serde_json::from_str(&c.canonical()).expect("the canonical form is JSON")
}
