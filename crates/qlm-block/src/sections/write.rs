//! Writing a checkpoint with sections: [`write`] adds sections to a base without them, and
//! [`replace`] copies a checkpoint with some of its sections replaced or added. Both carry every
//! other array, config value and provenance entry over unchanged.

use super::fields::bad;
use super::{feature_of, Dependency, EntryPoint, Sections, COMPOSITION, ENTRY_POINT};
use crate::Model;
use qlm_format::{Checkpoint, Error, Result};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::Path;

/// The refusal of a section only a native checkpoint can hold.
const NATIVE_ONLY: &str = "occurrence and clause reads require the native writer";

pub(super) type Object = Map<String, Value>;

/// Write a new checkpoint: `base` (its vocabulary, arrays, config, data and provenance) with
/// `sections` added, their features appended to `config.requires`, `provenance.sections` set
/// from `provenance` (one object per section written, each with `"writer"` and `"sources"`, a
/// list of `{"path", "sha256"}`) and `provenance.sections_base` the base's id (the base's own
/// provenance, `derived_from` included, is kept). `dependencies`, if any, is recorded as
/// `provenance.dependencies`, sorted by path: the frozen manifest of the files the checkpoint
/// was made from, so its id changes when any of them does. Refuses a base that already has any
/// of these sections, and model sections that do not fit the base's model. `by` is the entry point that
/// writes, recorded as `provenance.entry_point` in place of the base's. Returns the new checkpoint id.
pub fn write(
    base: &Checkpoint,
    out: impl AsRef<Path>,
    sections: &Sections,
    provenance: &BTreeMap<String, Value>,
    dependencies: &[Dependency],
    by: EntryPoint,
    created: &str,
) -> Result<String> {
    if sections.graph_calls.is_some() {
        return bad("graph calls require the source-bound composition writer");
    }
    if sections.occurrences.is_some() || sections.clauses.is_some() || sections.selected.is_some() {
        return bad(NATIVE_ONLY);
    }
    if sections.is_empty() {
        return bad("no sections to write");
    }
    sections.check()?;
    if !sections.model.is_empty() {
        let m = Model::from_checkpoint_base_only(base)?;
        sections.model.clone().apply(m)?;
    }
    let deps = Dependency::manifest(dependencies)?;
    let parts = assemble(base, sections, provenance, |po, secs| {
        if po.contains_key("sections") || po.contains_key("sections_base") {
            return bad("the base provenance already records sections");
        }
        if let Some(d) = deps {
            if po.contains_key("dependencies") {
                return bad("the base provenance already records dependencies");
            }
            po.insert("dependencies".into(), d);
        }
        po.insert("sections".into(), Value::Object(secs));
        po.insert("sections_base".into(), base.id.clone().into());
        Ok(())
    })?;
    save(parts, &base.vocab, by, out, created)
}

/// Write a copy of `parent` with `sections` in place of its own sections of those names, or added
/// where it has none. Every other section, array and config value is the parent's, unchanged.
///
/// `provenance` is as for [`write`], one object per section given. The copy's
/// `provenance.sections` has those entries in place of the parent's, and `provenance.parents`
/// gains `{"id", "replaced", "added", "engine_revision"}`; the rest of the parent's provenance is
/// kept. For a section of the parent's that is not given, `provenance` may add fields to its entry
/// (an audit's findings), never change one. `label`, if given, is recorded as `provenance.label`, and
/// `by` as for [`write`]. The sections together must pass the same checks as
/// any checkpoint's. Returns the new checkpoint id. The copy has format version 1 or 2, a native parent's too:
/// [`super::replace_native`] keeps such a copy native.
pub fn replace(
    parent: &Checkpoint,
    out: impl AsRef<Path>,
    sections: &Sections,
    provenance: &BTreeMap<String, Value>,
    label: Option<&str>,
    by: EntryPoint,
    created: &str,
) -> Result<String> {
    let parts = replacement(parent, sections, provenance, label)?;
    save(parts, &parent.vocab, by, out, created)
}

/// The provenance list of the checkpoints a copy was made from, the last step last.
pub(super) const PARENTS: &str = "parents";

/// The parts [`replace`] writes.
pub(super) fn replacement(
    parent: &Checkpoint,
    sections: &Sections,
    provenance: &BTreeMap<String, Value>,
    label: Option<&str>,
) -> Result<Assembled> {
    if sections.graph_calls.is_some() {
        return bad("graph calls require the source-bound composition writer");
    }
    if sections.occurrences.is_some() || sections.clauses.is_some() || sections.selected.is_some() {
        return bad(NATIVE_ONLY);
    }
    if sections.is_empty() {
        return bad("no sections to replace");
    }
    let mut merged = Sections::from_checkpoint(parent)?;
    if merged.graph_calls.is_some() {
        return bad("cannot replace an input of a bound graph composition");
    }
    if merged.occurrences.is_some() || merged.clauses.is_some() || merged.selected.is_some() {
        return bad(NATIVE_ONLY);
    }
    merged.model = super::ModelSections::from_checkpoint(parent)?;
    let old = merged.take_replaced(sections);
    merged.check()?;

    // the parent without the replaced sections, their features and their arrays
    let mut base = parent.clone();
    let (gone, arrays) = old.to_parts(&parent.vocab)?;
    let not_there = |n: &str| Error::Format(format!("the parent has no array {n}"));
    for n in arrays.floats.keys() {
        base.arrays.remove(n).ok_or_else(|| not_there(n))?;
    }
    for n in arrays.ints.keys() {
        base.ints.remove(n).ok_or_else(|| not_there(n))?;
    }
    let cfg = object(&mut base.manifest, "config")?;
    for (n, _) in &gone {
        cfg.remove(*n);
    }
    if let Some(Value::Array(r)) = cfg.get_mut("requires") {
        r.retain(|f| {
            !gone.iter().any(|(n, _)| {
                f.as_str() == Some(feature_of(n))
                    || (*n == super::numeric::NAME && f.as_str() == Some(super::LEGACY_NUMERIC))
            })
        });
    }
    let kept: Vec<String> = cfg.keys().cloned().collect();
    if !sections.model.is_empty() {
        let m = Model::from_checkpoint_base_only(&base)?;
        sections.model.clone().apply(m)?;
    }
    let replaced: Vec<&str> = gone.iter().map(|(n, _)| *n).collect();
    let (notes, provenance) =
        (provenance.clone().into_iter()).partition::<BTreeMap<_, _>, _>(|(n, _)| kept.contains(n));
    assemble(&base, sections, &provenance, |po, secs| {
        let added: Vec<&String> = (secs.keys())
            .filter(|n| !replaced.contains(&n.as_str()))
            .collect();
        let step = json!({"id": parent.id, "replaced": replaced, "added": added,
            "engine_revision": qlm_format::ENGINE_REVISION});
        match po.entry(PARENTS).or_insert(json!([])) {
            Value::Array(p) => p.push(step),
            _ => return bad("the parent's provenance.parents is not a list"),
        }
        match po.entry("sections").or_insert(json!({})) {
            Value::Object(all) => {
                all.extend(secs);
                for (n, v) in notes {
                    let entry = all.get_mut(&n).and_then(Value::as_object_mut);
                    let (Some(e), Value::Object(v)) = (entry, v) else {
                        return bad(format!("{n}: no provenance to add fields to"));
                    };
                    if let Some(k) = v.keys().find(|k| e.contains_key(*k)) {
                        return bad(format!("provenance of {n}: {k} is already recorded"));
                    }
                    e.extend(v);
                }
            }
            _ => return bad("the parent's provenance.sections is not an object"),
        }
        if let Some(l) = label {
            po.insert("label".into(), l.into());
        }
        Ok(())
    })
}

pub(super) fn object<'a>(manifest: &'a mut Value, key: &str) -> Result<&'a mut Object> {
    (manifest.as_object_mut())
        .and_then(|m| m.entry(key).or_insert(json!({})).as_object_mut())
        .ok_or(Error::Format(format!("base {key} is not an object")))
}

/// The parts of a checkpoint about to be written: arrays, config, data and provenance.
pub(super) struct Assembled {
    pub floats: BTreeMap<String, qlm_format::Array>,
    pub ints: BTreeMap<String, qlm_format::IntArray>,
    pub config: Value,
    pub data: Value,
    pub provenance: Value,
}

/// Write assembled parts as a version 1 or 2 checkpoint that `by` wrote, whatever wrote the one it is made from.
fn save(
    a: Assembled,
    vocab: &[String],
    by: EntryPoint,
    out: impl AsRef<Path>,
    created: &str,
) -> Result<String> {
    let mut provenance = a.provenance;
    provenance[ENTRY_POINT] = by.name().into();
    qlm_format::write_typed(
        out, &a.floats, &a.ints, vocab, a.config, a.data, provenance, created,
    )
}

/// `base` with `sections` added, which it must not have; `record` puts the sections' provenance
/// into the checkpoint's. The one assembly of sections into a checkpoint's parts, for every writer.
pub(super) fn assemble(
    base: &Checkpoint,
    sections: &Sections,
    provenance: &BTreeMap<String, Value>,
    record: impl FnOnce(&mut Object, Object) -> Result<()>,
) -> Result<Assembled> {
    let v1 = base.vocab.len() + 1;
    let mut manifest = base.manifest.clone();
    let (secs, arrays) = sections.to_parts(&base.vocab)?;
    let cfg = object(&mut manifest, "config")?;
    let mut req = base.requires()?;
    let mut prov_secs = Object::new();
    for (name, v) in secs {
        if cfg.contains_key(name) || req.iter().any(|r| r == feature_of(name)) {
            return bad(format!("the base checkpoint already has a {name} section"));
        }
        if name != COMPOSITION {
            let size = v.get("vocab").or(v.get("base")).and_then(Value::as_u64);
            if size.is_some_and(|s| s as usize != v1) {
                return bad(format!(
                    "section {name} covers {size:?} outcomes; the base has {v1}"
                ));
            }
        }
        let p = provenance
            .get(name)
            .ok_or(Error::Format(format!("no provenance for section {name}")))?;
        let ok = p.get("writer").is_some_and(Value::is_string)
            && p.get("sources").and_then(Value::as_array).is_some_and(|s| {
                s.iter().all(|x| {
                    x.get("path").is_some_and(Value::is_string)
                        && x.get("sha256").is_some_and(Value::is_string)
                })
            });
        if !ok {
            return bad(format!(
                "provenance of {name}: an object with \"writer\" and \"sources\" [{{\"path\", \"sha256\"}}]"
            ));
        }
        let mut p = p.clone();
        if let Some(o) = p.as_object_mut() {
            o.entry("engine_revision")
                .or_insert(qlm_format::ENGINE_REVISION.into());
        }
        prov_secs.insert(name.into(), p);
        cfg.insert(name.into(), v);
        req.push(feature_of(name).into());
    }
    if let Some(extra) = provenance.keys().find(|k| !prov_secs.contains_key(*k)) {
        return bad(format!("provenance for {extra}, which is not written"));
    }
    cfg.insert("requires".into(), json!(req));
    record(object(&mut manifest, "provenance")?, prov_secs)?;
    let (mut floats, mut ints) = (base.arrays.clone(), base.ints.clone());
    for (k, a) in arrays.floats {
        if floats.insert(k.clone(), a).is_some() || ints.contains_key(&k) {
            return bad(format!("array {k} exists in the base"));
        }
    }
    for (k, a) in arrays.ints {
        if ints.insert(k.clone(), a).is_some() || floats.contains_key(&k) {
            return bad(format!("array {k} exists in the base"));
        }
    }
    // config and provenance were made objects above; data is written by every writer: an absent one is refused
    let take = |k: &str| {
        (manifest.get(k).cloned())
            .ok_or_else(|| Error::Format(format!("the base manifest has no {k}")))
    };
    Ok(Assembled {
        floats,
        ints,
        config: take("config")?,
        data: take("data")?,
        provenance: take("provenance")?,
    })
}
