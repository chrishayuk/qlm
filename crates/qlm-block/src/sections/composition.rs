//! `config.composition` (version 1): the stages in order, innermost first, with the optional
//! exact history prefix and slot decision rules (see the module above).

use super::fields::{bad, Sec};
use super::{CompositionStage, Sections};
use crate::compose::SlotRulesConfig;
use crate::compose::{MISSING_IDENTITY, MISSING_MAX_VERSIONS, NONPOSITIVE_MAX_VERSIONS};
use qlm_format::{Error, Result};
use serde_json::{json, Value};

const NAME: &str = "config.composition";

pub(super) fn write(s: &Sections) -> Value {
    let st: Vec<&str> = s.composition.iter().map(CompositionStage::name).collect();
    let mut v = json!({"version": 1, "stages": st});
    if !s.exact_prefix.is_empty() {
        v["exact_prefix"] = json!(s.exact_prefix);
    }
    if let Some(r) = &s.slot_rules {
        v["slot_rules"] = json!({"topic": r.topic, "pronouns": r.pronouns, "label": r.label,
            "question": r.question});
        v["slot_rules"]["max_versions"] = json!(r.max_versions);
        v["slot_rules"][crate::cycle::construct::keys::IDENTITY] =
            crate::compose::identity_to_json(&r.identity);
    }
    v
}

fn id(v: &Value, what: &str, v1: usize) -> Result<u32> {
    v.as_u64()
        .filter(|&t| (t as usize) < v1)
        .map(|t| t as u32)
        .ok_or(Error::Format(format!(
            "{what}: {v} is not a token id below {v1}"
        )))
}

fn ids(v: &Value, what: &str, v1: usize) -> Result<Vec<u32>> {
    v.as_array()
        .ok_or(Error::Format(format!("{what} must be a list")))?
        .iter()
        .map(|x| id(x, what, v1))
        .collect()
}

fn opt_id(s: &Sec<'_>, k: &str, v1: usize) -> Result<Option<u32>> {
    s.opt(k)
        .map(|v| id(v, &format!("{}.{k}", s.name), v1))
        .transpose()
}

/// Read the section into `out` (its stages, prefix and rules).
pub(super) fn read(v: &Value, v1: usize, out: &mut Sections) -> Result<()> {
    let c = Sec::versioned(
        NAME,
        v,
        &["version", "stages", "exact_prefix", "slot_rules"],
    )?;
    out.composition = c
        .get("stages")?
        .as_array()
        .ok_or(Error::Format(format!("{NAME}.stages must be a list")))?
        .iter()
        .map(|x| CompositionStage::parse(x.as_str().unwrap_or_default()))
        .collect::<Result<_>>()?;
    if let Some(p) = c.opt("exact_prefix") {
        out.exact_prefix = ids(p, &format!("{NAME}.exact_prefix"), v1)?;
        if out.exact_prefix.is_empty() {
            return bad(format!("{NAME}.exact_prefix: omit it when empty"));
        }
    }
    if let Some(r) = c.opt("slot_rules") {
        let r = Sec::new(
            &format!("{NAME}.slot_rules"),
            r,
            &[
                "topic",
                "pronouns",
                "label",
                "question",
                "max_versions",
                crate::cycle::construct::keys::IDENTITY,
            ],
        )?;
        out.slot_rules = Some(SlotRulesConfig {
            max_versions: match r.opt("max_versions") {
                None => return bad(format!("{NAME}.slot_rules: {MISSING_MAX_VERSIONS}")),
                Some(Value::Null) => return bad(NONPOSITIVE_MAX_VERSIONS),
                Some(_) => u32::try_from(r.uint("max_versions")?)
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| Error::Format(NONPOSITIVE_MAX_VERSIONS.into()))?,
            },
            identity: match r.opt(crate::cycle::construct::keys::IDENTITY) {
                None => return bad(format!("{NAME}.slot_rules: {MISSING_IDENTITY}")),
                Some(v) => crate::compose::identity_from_json(v)
                    .map_err(|e| Error::Format(format!("{NAME}.slot_rules.{e}")))?,
            },
            topic: r.flag("topic")?,
            pronouns: ids(r.get("pronouns")?, &format!("{}.pronouns", r.name), v1)?,
            label: opt_id(&r, "label", v1)?,
            question: opt_id(&r, "question", v1)?,
        });
    }
    Ok(())
}
