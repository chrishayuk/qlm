//! `config.slots` (version 1): the slot memory's data and parameters, and its read.
//!
//! ```text
//! {"version": 1, "vocab": V1, "end": E, "recency": "0.5", "rho": "0.5", "carry": true,
//!  "consume": false,
//!  "read": {"kind": "resolved", "context": C, "a": "0.1", "b": "4.0", "n_classes": K,
//!           "post_k": "50.0", "beta": "0.0"}
//!        | {"kind": "boost", "gamma": "1.0"}}
//! slots_slot_of       <u4 [V1]      slot class of every token
//! slots_value         |u1 [V1]      tokens that can be values
//! slots_addressable   |u1 [V1]      tokens addressable as keys
//! legacy "learned" input only (keys: C tokens each, -1 before the start; rows sorted):
//! slots_n_keys <i8 [R, C], slots_n <f8 [R]           positions with values to offer
//! slots_hit_keys <i8 [R, C], slots_hit <f8 [R]       of those, hits
//! slots_lam_keys <i8 [R, C], slots_lam <f8 [R]       fitted λ
//! resolved read (one shared index for all three inputs):
//! slots_rate_keys <i8 [R, C], slots_rate <f8 [R]     executable weight
//! slots_source |u1 [R]                               bits 1 n, 2 hit, 4 fit
//! slots_counts <f8 [R, 2]                            n and hit (absent = +0)
//! both layouts:
//! slots_class_keys <i8 [R, C + 1] (last: condition, -1 = none), slots_class <u4 [R],
//!   slots_class_count <f8 [R]                        class counts per (key, condition)
//! slots_post_keys <i8 [R, C], slots_post_next <u4 [R], slots_post_count <f8 [R]
//! ```
//! The caller's decisions (subject, focus, whether a span writes, the condition token) are not
//! data of the section: they stay with the caller.

use super::fields::{bad, dec, floats, i8s, mask, u4, Out, Sec};
use crate::slots::read::Key;
use crate::slots::{read::Tables, resolved::Source, Columns, ResolvedRead, SlotConfig};
use qlm_format::{Checkpoint, Error, IntData, Result};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};

pub(super) const NAME: &str = "slots";

/// How the slot memory is read.
#[derive(Clone, Debug, PartialEq)]
pub enum SlotRead {
    /// The learned read with its tables.
    /// Shared ([`std::sync::Arc`]): a composition built from these sections holds the same tables.
    Learned(std::sync::Arc<ResolvedRead>),
    /// The fixed-strength read.
    Boost { gamma: f64 },
}

/// The slots section.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotSection {
    pub config: SlotConfig,
    pub end: u32,
    pub read: SlotRead,
}

fn put_weights(out: &mut Out, t: &ResolvedRead) {
    let n = t.rows().len();
    out.int(
        "slots_rate_keys",
        vec![n, t.0.context],
        IntData::I8(t.rows().flat_map(|(k, _, _)| k.iter().copied()).collect()),
    );
    out.float("slots_rate", vec![n], t.rows().map(|(_, w, _)| w).collect());
    out.float(
        "slots_counts",
        vec![n, 2],
        t.rows().flat_map(|(_, _, s)| s.counts).collect(),
    );
    out.int(
        "slots_source",
        vec![n],
        IntData::U1(t.rows().map(|(_, _, s)| s.fields).collect()),
    );
}

fn put_nested(
    out: &mut Out,
    name: &str,
    next: &str,
    width: usize,
    m: Vec<(Vec<i64>, &BTreeMap<u32, f64>)>,
) {
    let mut r: Vec<(Vec<i64>, u32, f64)> = m
        .into_iter()
        .flat_map(|(k, c)| c.iter().map(move |(&t, &n)| (k.clone(), t, n)))
        .collect();
    r.sort_by(|a, b| (&a.0, a.1).cmp(&(&b.0, b.1)));
    let n = r.len();
    out.int(
        &format!("{NAME}_{name}_keys"),
        vec![n, width],
        IntData::I8(r.iter().flat_map(|x| x.0.iter().copied()).collect()),
    );
    out.int(
        &format!("{NAME}_{name}{next}"),
        vec![n],
        IntData::U4(r.iter().map(|x| x.1).collect()),
    );
    out.float(
        &format!("{NAME}_{name}_count"),
        vec![n],
        r.iter().map(|x| x.2).collect(),
    );
}

pub(super) fn to_section(s: &SlotSection, out: &mut Out) -> Value {
    let c = &s.config;
    out.int(
        &format!("{NAME}_slot_of"),
        vec![c.slot_of.len()],
        IntData::U4(c.slot_of.clone()),
    );
    out.mask(&format!("{NAME}_value"), &c.value);
    out.mask(&format!("{NAME}_addressable"), &c.addressable);
    let read = match &s.read {
        SlotRead::Boost { gamma } => json!({"kind": "boost", "gamma": dec(*gamma)}),
        SlotRead::Learned(t) => {
            put_weights(out, t);
            let t = &t.0;
            let w = t.context;
            let cls = t
                .classes
                .iter()
                .map(|((k, cond), m)| {
                    let mut key = k.clone();
                    key.push(cond.map_or(-1, |c| c as i64));
                    (key, m)
                })
                .collect();
            put_nested(out, "class", "", w + 1, cls);
            put_nested(
                out,
                "post",
                "_next",
                w,
                t.post.iter().map(|(k, m)| (k.clone(), m)).collect(),
            );
            json!({"kind": "resolved", "context": w, "a": dec(t.a), "b": dec(t.b),
                   "n_classes": t.n_classes, "post_k": dec(t.post_k), "beta": dec(t.beta)})
        }
    };
    json!({"version": 1, "vocab": c.slot_of.len(), "end": s.end, "recency": dec(c.recency),
           "rho": dec(c.rho), "carry": c.carry, "consume": c.consume, "read": read})
}

fn get_map(ck: &Checkpoint, name: &str, w: usize) -> Result<HashMap<Key, f64>> {
    let v = &floats(ck, &format!("{NAME}_{name}"), &[None])?.data;
    let k = i8s(
        ck,
        &format!("{NAME}_{name}_keys"),
        &[Some(v.len()), Some(w)],
    )?;
    let mut m = HashMap::with_capacity(v.len());
    for (i, &x) in v.iter().enumerate() {
        if m.insert(k[i * w..(i + 1) * w].to_vec(), x).is_some() {
            return bad(format!("{NAME}_{name}: key repeated at row {i}"));
        }
    }
    Ok(m)
}

type Nested = Vec<(Vec<i64>, u32, f64)>;

fn get_nested(ck: &Checkpoint, name: &str, next: &str, w: usize) -> Result<Nested> {
    let v = &floats(ck, &format!("{NAME}_{name}_count"), &[None])?.data;
    let n = v.len();
    let k = i8s(ck, &format!("{NAME}_{name}_keys"), &[Some(n), Some(w)])?;
    let t = u4(ck, &format!("{NAME}_{name}{next}"), &[Some(n)])?;
    Ok((0..n)
        .map(|i| (k[i * w..(i + 1) * w].to_vec(), t[i], v[i]))
        .collect())
}

fn learned(ck: &Checkpoint, v: &Value, resolved: bool) -> Result<ResolvedRead> {
    let s = Sec::new(
        &format!("config.{NAME}.read"),
        v,
        &["kind", "context", "a", "b", "n_classes", "post_k", "beta"],
    )?;
    let w = s.uint("context")? as usize;
    let mut classes: HashMap<(Key, Option<u32>), BTreeMap<u32, f64>> = HashMap::new();
    for (mut k, cls, n) in get_nested(ck, "class", "", w + 1)? {
        let cond = match k.pop() {
            Some(-1) => None,
            Some(c) if (0..=u32::MAX as i64).contains(&c) => Some(c as u32),
            c => return bad(format!("{NAME}_class_keys: condition {c:?}")),
        };
        if classes
            .entry((k, cond))
            .or_default()
            .insert(cls, n)
            .is_some()
        {
            return bad(format!("{NAME}_class: row repeated"));
        }
    }
    let mut post: HashMap<Key, BTreeMap<u32, f64>> = HashMap::new();
    for (k, t, n) in get_nested(ck, "post", "_next", w)? {
        if post.entry(k).or_default().insert(t, n).is_some() {
            return bad(format!("{NAME}_post: row repeated"));
        }
    }
    let t = Tables {
        context: w,
        gate: (),
        a: s.real("a")?,
        b: s.real("b")?,
        classes,
        n_classes: s.uint("n_classes")? as usize,
        post,
        post_k: s.real("post_k")?,
        beta: s.real("beta")?,
    };
    if resolved {
        let weights = &floats(ck, "slots_rate", &[None])?.data;
        let n = Some(weights.len());
        let keys = i8s(ck, "slots_rate_keys", &[n, Some(w)])?;
        let counts = &floats(ck, "slots_counts", &[n, Some(2)])?.data;
        let fields = super::fields::u1s(ck, "slots_source", &[n])?;
        let sources = fields
            .iter()
            .zip(counts.as_chunks::<2>().0)
            .map(|(&fields, c)| Source { fields, counts: *c })
            .collect();
        ResolvedRead::load(t, keys, weights, sources)
    } else {
        t.with_gate(Columns {
            n: get_map(ck, "n", w)?,
            hit: get_map(ck, "hit", w)?,
            lam: get_map(ck, "lam", w)?,
        })
        .resolve()
    }
    .map_err(|e| Error::Format(format!("{}: {e}", s.name)))
}

pub(super) fn from_section(ck: &Checkpoint, v: &Value, v1: usize) -> Result<SlotSection> {
    let s = Sec::versioned(
        &format!("config.{NAME}"),
        v,
        &[
            "version", "vocab", "end", "recency", "rho", "carry", "consume", "read",
        ],
    )?;
    let vocab = s.uint("vocab")? as usize;
    if vocab != v1 {
        return bad(format!(
            "{}.vocab {vocab}; the checkpoint has {v1} outcomes",
            s.name
        ));
    }
    let config = SlotConfig {
        slot_of: u4(ck, &format!("{NAME}_slot_of"), &[Some(v1)])?.to_vec(),
        value: mask(ck, &format!("{NAME}_value"), v1)?,
        addressable: mask(ck, &format!("{NAME}_addressable"), v1)?,
        recency: s.real("recency")?,
        rho: s.real("rho")?,
        carry: s.flag("carry")?,
        consume: s.flag("consume")?,
    };
    config
        .check()
        .map_err(|e| Error::Format(format!("{}: {e}", s.name)))?;
    let end = s.uint("end")?;
    if end as usize >= v1 {
        return bad(format!("{}.end {end} outside the vocabulary", s.name));
    }
    let rv = s.get("read")?;
    let kind = rv.get("kind").and_then(Value::as_str);
    for (owner, names) in [
        (
            "learned",
            &["n", "n_keys", "hit", "hit_keys", "lam", "lam_keys"][..],
        ),
        ("resolved", &["rate", "rate_keys", "counts", "source"][..]),
    ] {
        for suffix in names {
            let name = format!("{NAME}_{suffix}");
            if kind != Some(owner) && (ck.arrays.contains_key(&name) || ck.ints.contains_key(&name))
            {
                return bad(format!("{name} conflicts with slot read declaration"));
            }
        }
    }
    let read = match kind {
        Some("learned" | "resolved") => SlotRead::Learned(std::sync::Arc::new(learned(
            ck,
            rv,
            kind == Some("resolved"),
        )?)),
        Some("boost") => {
            let r = Sec::new(&format!("{}.read", s.name), rv, &["kind", "gamma"])?;
            let gamma = r.real("gamma")?;
            if !gamma.is_finite() {
                return bad(format!("{}.gamma must be finite", r.name));
            }
            SlotRead::Boost { gamma }
        }
        _ => {
            return bad(format!(
                "{}.read.kind must be \"learned\", \"resolved\" or \"boost\"",
                s.name
            ))
        }
    };
    Ok(SlotSection {
        config,
        end: end as u32,
        read,
    })
}

#[cfg(test)]
mod tests;
