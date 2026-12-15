//! INTROSPECT-001, the checkpoint source: what a checkpoint stores, and which part of the engine reads each
//! array, as the loaders themselves record it ([`crate::model::source`]), never from a hand-kept list. An
//! array no part reads is reported as read by none: stored, verified, and unused.
//!
//! The parts are the sections (`exact_memory`, `readout_rows`, ...) and the base model's (`base`,
//! `values`, `roles.<prefix>`, `heads.<prefix>`, `context`, `story`, `story_opening`). An array read
//! by several parts is owned by the first that read it (loading order) and shared by the others, so totals
//! count it once.

use crate::model::source::Source;
use crate::{Model, Sections};
use qlm_format::{Checkpoint, IntData, Result};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

/// One stored array.
#[derive(Clone, Debug, PartialEq)]
pub struct StoredArray {
    pub name: String,
    pub dtype: &'static str,
    pub shape: Vec<usize>,
    pub bytes: u64,
    /// The parts that read it, in loading order; empty: no part reads it.
    pub read_by: Vec<String>,
}

fn int_size(d: &IntData) -> u64 {
    match d {
        IntData::U1(_) => 1,
        IntData::U2(_) => 2,
        IntData::U4(_) => 4,
        IntData::U8(_) | IntData::I8(_) => 8,
    }
}

/// Every array of `ck` (float and integer, by name), with the parts that read it: the checkpoint is loaded as a
/// composed session loads it (its sections, then the base model with its model sections). Refuses what that
/// load refuses.
pub fn stored_arrays(ck: &Checkpoint) -> Result<Vec<StoredArray>> {
    let src = Source::borrowed(ck);
    let sections = Sections::from_source(&src)?;
    Model::base_only(&src, || Ok(sections.model.clone()))?;
    let mut by: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (name, who) in src.reads() {
        by.entry(name).or_default().push(who);
    }
    let mut out: Vec<StoredArray> = (ck.arrays.iter())
        .map(|(n, a)| StoredArray {
            name: n.clone(),
            dtype: "<f8",
            shape: a.shape.clone(),
            bytes: 8 * a.data.len() as u64,
            read_by: by.get(n).cloned().unwrap_or_default(),
        })
        .collect();
    out.extend(ck.ints.iter().map(|(n, a)| StoredArray {
        name: n.clone(),
        dtype: a.data.descr(),
        shape: a.shape.clone(),
        bytes: int_size(&a.data) * a.shape.iter().product::<usize>() as u64,
        read_by: by.get(n).cloned().unwrap_or_default(),
    }));
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

/// The checkpoint block of `qlm info` (schema `qlm.introspect/1`, `"source": "checkpoint"`).
pub fn checkpoint_report(ck: &Checkpoint) -> Result<Value> {
    let arrays = stored_arrays(ck)?;
    let total: u64 = arrays.iter().map(|a| a.bytes).sum();
    let numbers: u64 = (arrays.iter())
        .map(|a| a.shape.iter().product::<usize>() as u64)
        .sum();
    let mut by_dtype: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
    // (owned arrays, owned bytes, arrays shared from others)
    let mut parts: BTreeMap<&str, (u64, u64, u64)> = BTreeMap::new();
    let mut order: Vec<&str> = Vec::new();
    for a in &arrays {
        let d = by_dtype.entry(a.dtype).or_default();
        d.0 += 1;
        d.1 += a.bytes;
        for (i, who) in a.read_by.iter().enumerate() {
            if !order.contains(&who.as_str()) {
                order.push(who);
            }
            let p = parts.entry(who).or_default();
            if i == 0 {
                p.0 += 1;
                p.1 += a.bytes;
            } else {
                p.2 += 1;
            }
        }
    }
    let mut components: Vec<(&str, (u64, u64, u64))> = parts.into_iter().collect();
    components.sort_by(|a, b| b.1 .1.cmp(&a.1 .1).then(a.0.cmp(b.0)));
    let unread: Vec<Value> = (arrays.iter())
        .filter(|a| a.read_by.is_empty())
        .map(|a| json!({"name": a.name, "dtype": a.dtype, "shape": a.shape, "bytes": a.bytes}))
        .collect();
    let unread_bytes: u64 = (arrays.iter())
        .filter(|a| a.read_by.is_empty())
        .map(|a| a.bytes)
        .sum();
    let dt: Map<String, Value> = (by_dtype.into_iter())
        .map(|(k, (n, b))| (k.to_string(), json!({"arrays": n, "bytes": b})))
        .collect();
    Ok(json!({
        "schema": "qlm.introspect/1",
        "source": "checkpoint",
        "checkpoint_id": ck.id,
        "label": ck.provenance().get("label"),
        "format_version": ck.format_version(),
        "arrays": arrays.len(),
        "bytes": total,
        "numbers": numbers,
        "by_dtype": dt,
        "components": components.iter().map(|(n, (k, b, s))| {
            json!({"name": n, "arrays": k, "bytes": b, "shared_from_others": s})
        }).collect::<Vec<_>>(),
        "unread": {"arrays": unread.len(), "bytes": unread_bytes, "list": unread},
        "array_detail": arrays.iter().map(|a| {
            json!({"name": a.name, "dtype": a.dtype, "shape": a.shape, "bytes": a.bytes, "read_by": a.read_by})
        }).collect::<Vec<_>>(),
    }))
}
