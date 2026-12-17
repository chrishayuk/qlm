//! `config.read_templates` (version 1): what the parameters of the `read_policy` section mean, as
//! data the engine executes ([`crate::quantity::scorer`]). With it a numeric read needs no
//! registered policy: the composition scores its derivations from the checkpoint alone. The
//! `read_policy` section stays as it was written.
//!
//! ```text
//! {"version": 1,
//!  "params": {"theta": "theta", "dense": "w",             the read_policy parameters that hold
//!             "word_classes": "word_classes",             the scorer's, by name
//!             "word_vectors": "word_embedding"},
//!  "templates": {"function_words": [...], "pair": [...], ...}}   its JSON form
//! ```

use super::fields::{bad, Sec};
use super::ReadPolicySection;
use crate::cycle::PolicyIdentity;
use crate::quantity::scorer::{ScorerData, ScorerParams, Templates};
use qlm_format::{Array, Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub(super) const NAME: &str = "read_templates";

/// The `read_policy` parameters that hold the scorer's, by name.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScorerParamNames {
    pub theta: String,
    pub dense: String,
    pub word_classes: String,
    pub word_vectors: String,
}

/// The templates and the names of the parameters they are scored with.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadTemplates {
    pub params: ScorerParamNames,
    pub templates: Templates,
}

impl ReadTemplates {
    /// From the section's JSON, with or without its version.
    pub fn from_json(v: &Value) -> Result<ReadTemplates> {
        let mut v = v.clone();
        if let Some(o) = v.as_object_mut() {
            o.entry("version").or_insert(1.into());
        }
        from_section(&v)
    }

    pub fn to_json(&self) -> Result<Value> {
        to_section(self)
    }

    /// The scorer of the policy's parameters, over a checkpoint vocabulary and the numeric read's
    /// number words.
    pub fn scorer<'a>(
        &self,
        policy: &ReadPolicySection,
        vocab: &[String],
        number_words: impl IntoIterator<Item = &'a String>,
    ) -> std::result::Result<ScorerData, String> {
        let get = |n: &str| {
            (policy.param(n)).ok_or_else(|| format!("the read policy has no parameter {n:?}"))
        };
        let table = |n: &str| match get(n) {
            Ok(a) if a.shape.len() == 2 => Ok(a),
            Ok(a) => Err(format!(
                "parameter {n:?} has shape {:?}, not a table",
                a.shape
            )),
            Err(e) => Err(e),
        };
        let p = &self.params;
        let (dense, vectors) = (table(&p.dense)?, table(&p.word_vectors)?);
        if dense.shape[0] != self.templates.dense.len() {
            return Err(format!(
                "the dense weights have {} rows for {} template blocks",
                dense.shape[0],
                self.templates.dense.len()
            ));
        }
        if dense.shape[1] != vectors.shape[1] {
            return Err(format!(
                "the dense weights are {} wide, the word vectors {}",
                dense.shape[1], vectors.shape[1]
            ));
        }
        let params = ScorerParams {
            theta: get(&p.theta)?.data.clone(),
            dense: dense.data.clone(),
            dim: dense.shape[1],
            word_classes: whole(&p.word_classes, get(&p.word_classes)?)?,
            word_vectors: vectors.data.clone(),
        };
        ScorerData::new(
            PolicyIdentity::Section(policy.content_id()),
            self.templates.clone(),
            params,
            vocab,
            number_words,
        )
    }
}

fn whole(name: &str, a: &Array) -> std::result::Result<Vec<i64>, String> {
    (a.data.iter())
        .map(|&x| match x as i64 {
            i if i as f64 == x && x.abs() < 9e15 => Ok(i),
            _ => Err(format!("parameter {name:?}: {x} is not a class")),
        })
        .collect()
}

pub(super) fn to_section(t: &ReadTemplates) -> Result<Value> {
    let json = |r: serde_json::Result<Value>| r.map_err(|e| Error::Format(e.to_string()));
    Ok(json!({
        "version": 1,
        "params": json(serde_json::to_value(&t.params))?,
        "templates": json(serde_json::to_value(&t.templates))?,
    }))
}

pub(super) fn from_section(v: &Value) -> Result<ReadTemplates> {
    let s = Sec::versioned(
        &format!("config.{NAME}"),
        v,
        &["version", "params", "templates"],
    )?;
    fn read<T: serde::de::DeserializeOwned>(s: &Sec, k: &str) -> Result<T> {
        serde_json::from_value(s.get(k)?.clone())
            .map_err(|e| Error::Format(format!("config.{NAME}.{k}: {e}")))
    }
    let t = ReadTemplates {
        params: read(&s, "params")?,
        templates: read(&s, "templates")?,
    };
    if let Err(e) = t.templates.check() {
        return bad(format!("config.{NAME}: {e}"));
    }
    Ok(t)
}
