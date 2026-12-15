//! `config.read_policy` (version 1): the parameters of a derivation policy that is not the
//! engine's, by name. The engine stores and verifies them and hands them to the policy the
//! caller registered under that name; it does not interpret them.
//!
//! ```text
//! {"version": 1, "name": "numop/fec6c71",
//!  "description": {...},                       what the parameters mean (no reals)
//!  "params": [{"name": "theta", "shape": [F]}, {"name": "w", "shape": [B, D]}]}
//! read_policy_{param} <f8 [shape]>
//! ```
//! The description says what the policy computes from them (e.g. its feature templates), so
//! the checkpoint documents the policy it needs; it holds strings, integers and flags only
//! (hashed manifests hold no floats).

use super::fields::{bad, floats_kept, Out, Sec};
use crate::model::source::Source;
use qlm_format::{Array, Error, Result};
use serde_json::{json, Value};

pub(super) const NAME: &str = "read_policy";

/// A named policy's parameters and their description.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadPolicySection {
    /// The name a policy is registered under (e.g. "numop/fec6c71").
    pub name: String,
    /// What the parameters mean: strings, integers, flags (no reals).
    pub description: Value,
    /// The parameters by name, in order.
    pub params: Vec<(String, Array)>,
}

fn has_real(v: &Value) -> bool {
    match v {
        Value::Number(n) => !(n.is_u64() || n.is_i64()),
        Value::Array(a) => a.iter().any(has_real),
        Value::Object(o) => o.values().any(has_real),
        _ => false,
    }
}

impl ReadPolicySection {
    pub fn check(&self) -> Result<()> {
        if self.name.is_empty() {
            return bad("a read policy needs a name");
        }
        if has_real(&self.description) {
            return bad("the read policy's description holds a real (use a decimal string)");
        }
        let mut names: Vec<&str> = self.params.iter().map(|(n, _)| n.as_str()).collect();
        names.sort_unstable();
        let ok =
            |n: &str| !n.is_empty() && n.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        if names.iter().any(|n| !ok(n)) || names.windows(2).any(|w| w[0] == w[1]) {
            return bad("read policy parameter names: distinct, [A-Za-z0-9_]+");
        }
        if let Some((n, _)) =
            (self.params.iter()).find(|(_, a)| a.data.iter().any(|x| !x.is_finite()))
        {
            return bad(format!("read policy parameter {n} is not finite"));
        }
        Ok(())
    }

    /// A parameter by name.
    pub fn param(&self, name: &str) -> Option<&Array> {
        self.params.iter().find(|(n, _)| n == name).map(|(_, a)| a)
    }
}

pub(super) fn to_section(p: &ReadPolicySection, out: &mut Out) -> Value {
    let params: Vec<Value> = (p.params.iter())
        .map(|(n, a)| {
            out.float(&format!("{NAME}_{n}"), a.shape.clone(), a.data.clone());
            json!({"name": n, "shape": a.shape})
        })
        .collect();
    json!({"version": 1, "name": p.name, "description": p.description, "params": params})
}

pub(super) fn from_section(ck: &Source, v: &Value) -> Result<ReadPolicySection> {
    let _r = ck.reading(NAME);
    let s = Sec::versioned(
        &format!("config.{NAME}"),
        v,
        &["version", "name", "description", "params"],
    )?;
    let mut params = Vec::new();
    let list = s.get("params")?.as_array().ok_or(Error::Format(format!(
        "config.{NAME}.params must be a list"
    )))?;
    for (i, x) in list.iter().enumerate() {
        let p = Sec::new(&format!("config.{NAME}.params[{i}]"), x, &["name", "shape"])?;
        let name = p.text("name")?.to_string();
        let shape: Vec<Option<usize>> = (p.get("shape")?.as_array())
            .ok_or(Error::Format(format!("{}.shape must be a list", p.name)))?
            .iter()
            .map(|d| d.as_u64().map(|d| Some(d as usize)))
            .collect::<Option<_>>()
            .ok_or(Error::Format(format!("{}.shape: sizes", p.name)))?;
        let a = floats_kept(ck, &format!("{NAME}_{name}"), &shape)?;
        params.push((name, a));
    }
    let r = ReadPolicySection {
        name: s.text("name")?.into(),
        description: s.get("description")?.clone(),
        params,
    };
    r.check()?;
    Ok(r)
}
