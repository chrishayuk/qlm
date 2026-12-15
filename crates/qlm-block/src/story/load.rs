//! The story section of a checkpoint: reading (validated) and its written form.

use super::{Opening, SparseRows, StoryMemory, StoryParams, FEATURE, OPENING_FEATURE};
use crate::correct::Classes;
use crate::model::source::Source;
use qlm_format::{Array, Checkpoint, Error, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;

const PARAMS: [&str; 5] = [
    "cache_content",
    "cache_stop",
    "trigger",
    "signed",
    "in_sentence",
];

fn bad<T>(s: impl Into<String>) -> Result<T> {
    Err(Error::Format(s.into()))
}

/// A float array's values as indices (non-negative integers below `limit`).
fn ids(a: &Array, what: &str, limit: usize) -> Result<Vec<usize>> {
    a.data
        .iter()
        .map(|&x| {
            if x >= 0.0 && x.fract() == 0.0 && (x as usize) < limit {
                Ok(x as usize)
            } else {
                bad(format!("{what}: {x} is not an index below {limit}"))
            }
        })
        .collect()
}

/// A vector the memory keeps or converts (moved out of a taken checkpoint).
fn vector(ck: &Source, name: &str, len: Option<usize>) -> Result<Array> {
    let a = ck.take(name)?;
    if a.shape.len() != 1 || len.is_some_and(|n| a.shape[0] != n) {
        return bad(format!(
            "{name} has shape {:?}, expected a vector{}",
            a.shape,
            len.map(|n| format!(" of {n}")).unwrap_or_default()
        ));
    }
    Ok(a)
}

fn table(ck: &Source, name: &str, v1: usize) -> Result<SparseRows> {
    let indptr = ids(
        &vector(ck, &format!("story_{name}_indptr"), Some(v1 + 1))?,
        &format!("story_{name}_indptr"),
        usize::MAX,
    )?;
    let ix = vector(ck, &format!("story_{name}_indices"), None)?;
    let indices = ids(&ix, &format!("story_{name}_indices"), v1)?
        .into_iter()
        .map(|c| c as u32)
        .collect();
    let data = vector(ck, &format!("story_{name}_data"), None)?.data;
    SparseRows::new(v1, v1, indptr, indices, data)
        .map_err(|e| Error::Format(format!("story {name} table: {e}")))
}

/// The `config.story_opening` section (`{"version": 1, "weight": "<decimal>", "source": "..."}`)
/// with the `story_opening` array (V1); it and `story-opening/1` in `config.requires` come
/// together.
fn opening(ck: &Source, v1: usize) -> Result<Option<Opening>> {
    let _r = ck.reading("story_opening");
    let required = ck.requires()?.iter().any(|r| r == OPENING_FEATURE);
    let Some(sec) = ck.config("story_opening") else {
        if required {
            return bad(format!(
                "config.requires lists {OPENING_FEATURE} but there is no config.story_opening"
            ));
        }
        return Ok(None);
    };
    if !required {
        return bad(format!(
            "config.story_opening without {OPENING_FEATURE} in config.requires"
        ));
    }
    if sec.get("version").and_then(Value::as_u64) != Some(1) {
        return bad("config.story_opening.version must be 1");
    }
    let w = sec
        .get("weight")
        .and_then(Value::as_str)
        .ok_or(Error::Format(
            "config.story_opening.weight must be a decimal string".into(),
        ))?;
    let weight = w.parse::<f64>().map_err(|_| {
        Error::Format(format!(
            "config.story_opening.weight: {w:?} is not a number"
        ))
    })?;
    let source = sec
        .get("source")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let delta = vector(ck, "story_opening", Some(v1))?.data;
    Ok(Some(Opening {
        delta,
        weight,
        source,
    }))
}

impl StoryMemory {
    /// The checkpoint form of the sentence-opening operator, if any: the `config.story_opening`
    /// section and its array. The caller adds `story-opening/1` to `config.requires`.
    pub fn opening_to_checkpoint(&self) -> Option<(Value, Array)> {
        self.opening.as_ref().map(|o| {
            (
                json!({"version": 1, "weight": format!("{:?}", o.weight), "source": o.source}),
                Array::new(vec![o.delta.len()], o.delta.clone()),
            )
        })
    }

    /// The checkpoint's story memory over `v1` outcomes, if it has a story section. A section
    /// and the `story/1` requirement come together: either without the other is an error.
    pub fn from_checkpoint(ck: &Checkpoint, v1: usize) -> Result<Option<Self>> {
        Self::from_source(&Source::borrowed(ck), v1)
    }

    /// [`StoryMemory::from_checkpoint`] over a loader's source (borrowed or moving).
    pub(crate) fn from_source(ck: &Source, v1: usize) -> Result<Option<Self>> {
        let _r = ck.reading("story");
        let required = ck.requires()?.iter().any(|r| r == FEATURE);
        let Some(sec) = ck.config("story") else {
            if required {
                return bad(format!(
                    "config.requires lists {FEATURE} but there is no config.story"
                ));
            }
            return Ok(None);
        };
        if !required {
            return bad(format!(
                "config.story without {FEATURE} in config.requires (an engine without story memory would ignore it)"
            ));
        }
        if sec.get("version").and_then(Value::as_u64) != Some(1) {
            return bad("config.story.version must be 1");
        }
        let count = sec
            .get("classes")
            .and_then(Value::as_u64)
            .ok_or(Error::Format("config.story.classes must be a count".into()))?
            as usize;
        let status = sec
            .get("status")
            .and_then(Value::as_str)
            .ok_or(Error::Format("config.story.status must be a string".into()))?
            .to_string();
        let pv = sec
            .get("params")
            .and_then(Value::as_object)
            .ok_or(Error::Format(
                "config.story.params must be an object".into(),
            ))?;
        if let Some(k) = pv.keys().find(|k| !PARAMS.contains(&k.as_str())) {
            return bad(format!(
                "config.story.params has an unknown coefficient {k:?}"
            ));
        }
        let mut x = [0.0; 5];
        for (i, k) in PARAMS.iter().enumerate() {
            let s = pv
                .get(*k)
                .and_then(Value::as_str)
                .ok_or(Error::Format(format!(
                    "config.story.params.{k} must be a decimal string"
                )))?;
            x[i] = s.parse::<f64>().map_err(|_| {
                Error::Format(format!("config.story.params.{k}: {s:?} is not a number"))
            })?;
        }
        let params = StoryParams {
            cache_content: x[0],
            cache_stop: x[1],
            trigger: x[2],
            signed: x[3],
            in_sentence: x[4],
        };
        let stop = vector(ck, "story_stop", Some(v1))?
            .data
            .iter()
            .map(|&s| match s {
                0.0 => Ok(false),
                1.0 => Ok(true),
                _ => bad(format!("story_stop holds {s}; entries are 0 or 1")),
            })
            .collect::<Result<Vec<bool>>>()?;
        let of = ids(
            &vector(ck, "story_classes", Some(v1))?,
            "story_classes",
            count,
        )?;
        let classes = Classes::new(of.into_iter().map(|c| c as u32).collect(), count)
            .map_err(Error::Format)?;
        let trigger = table(ck, "trigger", v1)?;
        let signed = table(ck, "signed", v1)?;
        let mem = StoryMemory::new(params, stop, classes, trigger, signed, status)
            .map_err(Error::Format)?;
        let opening = opening(ck, v1)?;
        // consumed, not copied: the loader holds one copy of the tables
        mem.into_opening(opening).map(Some).map_err(Error::Format)
    }

    /// The checkpoint form of this memory: the `config.story` section and the arrays to add.
    /// The caller adds `story/1` to `config.requires`.
    pub fn to_checkpoint(&self) -> (Value, BTreeMap<String, Array>) {
        let p = self.params.as_array();
        let params: serde_json::Map<String, Value> = PARAMS
            .iter()
            .zip(p)
            .map(|(k, x)| (k.to_string(), Value::String(format!("{x:?}"))))
            .collect();
        let sec = json!({"version": 1, "classes": self.classes.count(), "status": self.status, "params": params});
        let v1 = self.v1();
        let mut ar = BTreeMap::new();
        let vec1 = |d: Vec<f64>| Array::new(vec![d.len()], d);
        ar.insert(
            "story_stop".into(),
            vec1(self.stop.iter().map(|&s| s as u8 as f64).collect()),
        );
        ar.insert(
            "story_classes".into(),
            vec1((0..v1).map(|w| self.classes.of(w) as f64).collect()),
        );
        for (name, t) in [("trigger", &self.trigger), ("signed", &self.signed)] {
            let (ip, ix, d) = t.parts();
            ar.insert(
                format!("story_{name}_indptr"),
                vec1(ip.iter().map(|&x| x as f64).collect()),
            );
            ar.insert(
                format!("story_{name}_indices"),
                vec1(ix.iter().map(|&x| x as f64).collect()),
            );
            ar.insert(format!("story_{name}_data"), vec1(d.to_vec()));
        }
        (sec, ar)
    }
}
