//! The one assembly of a checkpoint's manifest from its parts, shared by the writer ([`crate::checkpoint`]) and by
//! an unwritten checkpoint ([`unwritten`]), so both have the same manifest and checkpoint id.

use crate::canonical::canonical;
use crate::checkpoint::Checkpoint;
use crate::npy::{npy_bytes, npy_bytes_int, IntArray};
use crate::{bad, sha256_hex, Array, Error, Result, ENGINE_REVISION, FORMAT};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};

/// The parts' own refusals: array names that are not file names, or are given twice, and vocabularies a reader
/// would read otherwise.
pub(crate) fn check_parts(
    arrays: &BTreeMap<String, Array>,
    ints: &BTreeMap<String, IntArray>,
    vocab: &[String],
) -> Result<()> {
    if let Some(k) = ints.keys().find(|k| arrays.contains_key(*k)) {
        return bad(format!("array {k:?} is given as both float64 and integer"));
    }
    if let Some(k) = (arrays.keys().chain(ints.keys()))
        .find(|k| !matches!(Path::new(k).components().collect::<Vec<_>>()[..], [Component::Normal(c)] if c == k.as_str()))
    {
        return bad(format!("array name {k:?} is not a file name"));
    }
    // a file system may hold two names that differ only in case as one file
    let mut seen = BTreeSet::new();
    if let Some(k) = (arrays.keys().chain(ints.keys())).find(|k| !seen.insert(k.to_lowercase())) {
        return bad(format!(
            "array name {k:?} differs from another only in case"
        ));
    }
    crate::text::check_unique_vocabulary(vocab).map_err(Error::Format)?;
    // a carriage return too: readers in text mode take it as a line end
    if let Some(w) = vocab.iter().find(|w| w.contains(['\n', '\r'])) {
        return bad(format!("vocabulary word {w:?} holds a line end"));
    }
    Ok(())
}

/// The checkpoint of these parts, assembled and not written: the manifest, the checkpoint id, the vocabulary and the
/// arrays that writing them with the same `created` gives, built by the same code ([`assemble`]). Its `path` is
/// empty. What reads a written checkpoint reads this one the same way.
#[allow(clippy::too_many_arguments)]
pub(crate) fn unwritten(
    arrays: BTreeMap<String, Array>,
    ints: BTreeMap<String, IntArray>,
    vocab: Vec<String>,
    config: Value,
    data: Value,
    provenance: Value,
    created: &str,
    version: u64,
) -> Result<Checkpoint> {
    let (id, manifest) = assemble(
        &arrays,
        &ints,
        &vocab,
        config,
        data,
        provenance,
        created,
        version,
        &mut |_, _| Ok(()),
    )?;
    Ok(Checkpoint {
        path: PathBuf::new(),
        id,
        manifest,
        vocab,
        arrays,
        ints,
    })
}

/// The one assembly of a checkpoint's manifest from its parts: the id and the whole manifest (`created` included).
/// Each file's bytes are made once and given to `file` with its path inside the checkpoint, before the manifest
/// that hashes them is returned. An object `provenance` without `engine_revision` gets this build's.
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble(
    arrays: &BTreeMap<String, Array>,
    ints: &BTreeMap<String, IntArray>,
    vocab: &[String],
    config: Value,
    data: Value,
    provenance: Value,
    created: &str,
    version: u64,
    file: &mut dyn FnMut(&str, &[u8]) -> Result<()>,
) -> Result<(String, Value)> {
    check_parts(arrays, ints, vocab)?;
    let mut provenance = provenance;
    if let Value::Object(p) = &mut provenance {
        p.entry("engine_revision")
            .or_insert_with(|| ENGINE_REVISION.into());
    }
    let mut meta = Map::new();
    for (name, a) in arrays {
        let b = npy_bytes(a);
        let path = format!("arrays/{name}.npy");
        file(&path, &b)?;
        meta.insert(name.clone(), serde_json::json!({"file": path, "dtype": "<f8", "shape": a.shape, "sha256": sha256_hex(&b)}));
    }
    for (name, a) in ints {
        let b = npy_bytes_int(a);
        let path = format!("arrays/{name}.npy");
        file(&path, &b)?;
        meta.insert(name.clone(), serde_json::json!({"file": path, "dtype": a.data.descr(), "shape": a.shape, "sha256": sha256_hex(&b)}));
    }
    let vt = vocab.join("\n") + "\n";
    file("vocab.txt", vt.as_bytes())?;
    let mut body = Map::new();
    body.insert("format".into(), FORMAT.into());
    body.insert("format_version".into(), version.into());
    body.insert("config".into(), config);
    body.insert("data".into(), data);
    body.insert("provenance".into(), provenance);
    body.insert("vocab".into(), serde_json::json!({"file": "vocab.txt", "size": vocab.len(), "sha256": sha256_hex(vt.as_bytes())}));
    body.insert("arrays".into(), Value::Object(meta));
    let id = sha256_hex(canonical(&Value::Object(body.clone()))?.as_bytes());
    let mut man = body;
    man.insert("checkpoint_id".into(), id.clone().into());
    man.insert("created".into(), created.into());
    Ok((id, Value::Object(man)))
}
