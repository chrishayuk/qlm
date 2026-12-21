//! Opening, verifying and writing checkpoints.

use crate::canonical::{body_of, canonical};
use crate::native::{self, VERSION_NATIVE};
use crate::npy::{npy_bytes, npy_bytes_int, npy_parse_any, IntArray, NpyArray};
use crate::{
    bad, io, sha256_hex, Array, Error, Result, ENGINE_REVISION, FORMAT, VERSION, VERSION_INT,
};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// An opened, verified checkpoint.
#[derive(Debug, Clone)]
pub struct Checkpoint {
    pub path: PathBuf,
    pub id: String,
    pub manifest: Value,
    pub vocab: Vec<String>,
    /// The float64 arrays.
    pub arrays: BTreeMap<String, Array>,
    /// The integer arrays (format version 2 only; empty in a version 1 checkpoint).
    pub ints: BTreeMap<String, IntArray>,
}

/// A file named by a manifest: a relative path inside the checkpoint directory (no `..`, no root).
fn inside(dir: &Path, file: &str, what: &str) -> Result<PathBuf> {
    let p = Path::new(file);
    if file.is_empty() || !p.components().all(|c| matches!(c, Component::Normal(_))) {
        return bad(format!(
            "{what}: file {file:?} is not a relative path inside the checkpoint"
        ));
    }
    Ok(dir.join(p))
}

impl Checkpoint {
    /// Open and verify a checkpoint: its format and version, its id, every file's sha256 (each a
    /// relative path inside the checkpoint), and every array's dtype and shape against the
    /// manifest. Version 1 holds float64 arrays only; version 2 may also hold integer arrays,
    /// each with its dtype in the manifest.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mp = path.join("manifest.json");
        let man: Value = serde_json::from_slice(&io(&mp, fs::read(&mp))?)
            .map_err(|e| Error::Format(format!("{}: {e}", mp.display())))?;
        let obj = man
            .as_object()
            .ok_or(Error::Format("manifest is not an object".into()))?;
        let version = obj.get("format_version").and_then(Value::as_u64);
        if obj.get("format").and_then(Value::as_str) != Some(FORMAT)
            || !matches!(
                version,
                Some(VERSION) | Some(VERSION_INT) | Some(VERSION_NATIVE)
            )
        {
            return bad(format!(
                "{}: not a {FORMAT} v{VERSION}, v{VERSION_INT} or v{VERSION_NATIVE} checkpoint",
                path.display()
            ));
        }
        let typed = matches!(version, Some(VERSION_INT) | Some(VERSION_NATIVE));
        if version == Some(VERSION_NATIVE) {
            native::check_manifest(obj.get("config"), obj.get("provenance"))?;
        }
        let id = obj
            .get("checkpoint_id")
            .and_then(Value::as_str)
            .ok_or(Error::Format("manifest lacks checkpoint_id".into()))?
            .to_string();
        let got = sha256_hex(canonical(&body_of(obj))?.as_bytes());
        if got != id {
            return bad(format!(
                "{}: manifest does not match its checkpoint id ({got} != {id})",
                path.display()
            ));
        }
        let read_checked = |m: &Value, what: &str| -> Result<Vec<u8>> {
            let file = m
                .get("file")
                .and_then(Value::as_str)
                .ok_or(Error::Format(format!("{what}: no file")))?;
            let want = m
                .get("sha256")
                .and_then(Value::as_str)
                .ok_or(Error::Format(format!("{what}: no sha256")))?;
            let fp = inside(&path, file, what)?;
            let mut b = Vec::new();
            io(
                &fp,
                fs::File::open(&fp).and_then(|mut f| f.read_to_end(&mut b)),
            )?;
            if sha256_hex(&b) != want {
                return bad(format!(
                    "{what} ({}) does not match its sha256",
                    fp.display()
                ));
            }
            Ok(b)
        };
        let vm = obj
            .get("vocab")
            .ok_or(Error::Format("manifest lacks vocab".into()))?;
        let size = vm
            .get("size")
            .and_then(Value::as_u64)
            .ok_or(Error::Format("vocab: no size".into()))? as usize;
        let vt = String::from_utf8(read_checked(vm, "vocab")?)
            .map_err(|_| Error::Format("vocab is not UTF-8".into()))?;
        let mut words = vt.split('\n').map(str::to_string);
        let vocab: Vec<String> = words.by_ref().take(size).collect();
        if vocab.len() != size {
            return bad("vocab is shorter than its stated size");
        }
        // one word per line, the last line ended or not: more lines mean shifted ids
        let rest: Vec<String> = words.take(3).collect();
        let ended = match &rest[..] {
            // the last line not ended: it must hold a word, else the file is a word short
            [] if vocab.last().is_some_and(String::is_empty) => {
                return bad("vocab is shorter than its stated size");
            }
            [] => true,
            [last] => last.is_empty(),
            // no words at all is written as one empty line
            [a, b] => size == 0 && a.is_empty() && b.is_empty(),
            _ => false,
        };
        if !ended {
            return bad("vocab is longer than its stated size");
        }
        crate::text::check_unique_vocabulary(&vocab).map_err(Error::Format)?;
        let mut arrays = BTreeMap::new();
        let mut ints = BTreeMap::new();
        for (name, m) in obj
            .get("arrays")
            .and_then(Value::as_object)
            .ok_or(Error::Format("manifest lacks arrays".into()))?
        {
            let dtype = match (m.get("dtype"), typed) {
                (None, false) => "<f8",
                (Some(dt), _) if dt.as_str() == Some("<f8") => "<f8",
                (Some(dt), true)
                    if matches!(dt.as_str(), Some("|u1" | "<u2" | "<u4" | "<u8" | "<i8")) =>
                {
                    dt.as_str().unwrap_or_default()
                }
                (Some(dt), false) => {
                    return bad(format!(
                        "{name}: dtype {dt} (only \"<f8\" in a v{VERSION} checkpoint)"
                    ))
                }
                (Some(dt), true) => return bad(format!("{name}: dtype {dt} is not supported")),
                (None, true) => {
                    return bad(format!(
                        "{name}: a v{VERSION_INT} or v{VERSION_NATIVE} checkpoint gives every array's dtype"
                    ))
                }
            };
            let shape: Vec<usize> = m
                .get("shape")
                .and_then(Value::as_array)
                .and_then(|s| {
                    s.iter()
                        .map(|x| x.as_u64().map(|x| x as usize))
                        .collect::<Option<_>>()
                })
                .ok_or(Error::Format(format!(
                    "{name}: the manifest gives no shape (a list of sizes)"
                )))?;
            let a = npy_parse_any(&read_checked(m, name)?)?;
            let (got_dtype, got_shape) = match &a {
                NpyArray::F8(a) => ("<f8", &a.shape),
                NpyArray::Int(a) => (a.data.descr(), &a.shape),
            };
            if got_dtype != dtype {
                return bad(format!(
                    "{name}: dtype {got_dtype} differs from the manifest's {dtype}"
                ));
            }
            if &shape != got_shape {
                return bad(format!(
                    "{name}: shape {got_shape:?} differs from the manifest's {shape:?}"
                ));
            }
            match a {
                NpyArray::F8(a) => arrays.insert(name.clone(), a).map(|_| ()),
                NpyArray::Int(a) => ints.insert(name.clone(), a).map(|_| ()),
            };
        }
        Ok(Checkpoint {
            path,
            id,
            manifest: man,
            vocab,
            arrays,
            ints,
        })
    }

    /// The format version (1: float64 arrays only; 2: integer arrays too; 3: native, see [`crate::native`]).
    pub fn format_version(&self) -> u64 {
        self.manifest
            .get("format_version")
            .and_then(Value::as_u64)
            .unwrap_or(VERSION)
    }

    /// An integer array (format version 2).
    pub fn int_array(&self, name: &str) -> Result<&IntArray> {
        self.ints.get(name).ok_or(Error::Format(format!(
            "checkpoint has no integer array {name:?}"
        )))
    }

    pub fn array(&self, name: &str) -> Result<&Array> {
        self.arrays
            .get(name)
            .ok_or(Error::Format(format!("checkpoint has no array {name:?}")))
    }

    /// A configuration value (`manifest.config[key]`).
    pub fn config(&self, key: &str) -> Option<&Value> {
        self.manifest.get("config").and_then(|c| c.get(key))
    }

    /// The manifest's provenance section (`Null` if it has none).
    pub fn provenance(&self) -> &Value {
        self.manifest.get("provenance").unwrap_or(&Value::Null)
    }

    /// The features the checkpoint requires of the engine that executes it (`config.requires`, a
    /// list of strings such as `"story/1"`; empty when absent). A model whose meaning depends on
    /// a section an older engine would not read declares it here, so that engine refuses it
    /// instead of silently computing something else.
    pub fn requires(&self) -> Result<Vec<String>> {
        match self.config("requires") {
            None => Ok(Vec::new()),
            Some(Value::Array(a)) => a
                .iter()
                .map(|x| {
                    x.as_str().map(str::to_string).ok_or(Error::Format(
                        "config.requires must be a list of strings".into(),
                    ))
                })
                .collect(),
            Some(_) => bad("config.requires must be a list of strings"),
        }
    }

    /// Refuse a checkpoint that requires a feature not in `supported`.
    pub fn check_requires(&self, supported: &[&str]) -> Result<()> {
        let missing: Vec<String> = self
            .requires()?
            .into_iter()
            .filter(|r| !supported.contains(&r.as_str()))
            .collect();
        if missing.is_empty() {
            Ok(())
        } else {
            bad(format!(
                "{}: requires {missing:?}, which this engine ({ENGINE_REVISION}) does not implement",
                self.path.display()
            ))
        }
    }
}

/// Write a new checkpoint. Refuses an existing `out`. Returns the checkpoint id.
/// `config`, `data` and `provenance` must not contain floats (they are hashed canonically).
/// An object `provenance` without `engine_revision` gets this build's ([`ENGINE_REVISION`]).
/// Float64 arrays only: a format version 1 checkpoint, exactly as before.
pub fn write(
    out: impl AsRef<Path>,
    arrays: &BTreeMap<String, Array>,
    vocab: &[String],
    config: Value,
    data: Value,
    provenance: Value,
    created: &str,
) -> Result<String> {
    write_typed(
        out,
        arrays,
        &BTreeMap::new(),
        vocab,
        config,
        data,
        provenance,
        created,
    )
}

/// [`write`] with integer arrays too. Without any, the checkpoint is format version 1 (byte for
/// byte what [`write`] gives); with some, format version 2, and every array's manifest entry
/// gives its dtype. A name may not be both a float64 and an integer array.
#[allow(clippy::too_many_arguments)]
pub fn write_typed(
    out: impl AsRef<Path>,
    arrays: &BTreeMap<String, Array>,
    ints: &BTreeMap<String, IntArray>,
    vocab: &[String],
    config: Value,
    data: Value,
    provenance: Value,
    created: &str,
) -> Result<String> {
    let version = if ints.is_empty() {
        VERSION
    } else {
        VERSION_INT
    };
    write_versioned(
        out, arrays, ints, vocab, config, data, provenance, created, version,
    )
}

/// [`write_typed`] at an explicit format version (the native writer's route: [`crate::native::write_native`]
/// checks its own rules first). Every refusal of [`write_typed`] is made here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_versioned(
    out: impl AsRef<Path>,
    arrays: &BTreeMap<String, Array>,
    ints: &BTreeMap<String, IntArray>,
    vocab: &[String],
    config: Value,
    data: Value,
    provenance: Value,
    created: &str,
    version: u64,
) -> Result<String> {
    let out = out.as_ref();
    if let Some(k) = ints.keys().find(|k| arrays.contains_key(*k)) {
        return bad(format!("array {k:?} is given as both float64 and integer"));
    }
    if out.exists() {
        return bad(format!(
            "checkpoint {} exists: checkpoints are immutable",
            out.display()
        ));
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
    let mut provenance = provenance;
    if let Value::Object(p) = &mut provenance {
        p.entry("engine_revision")
            .or_insert_with(|| ENGINE_REVISION.into());
    }
    let tmp = partial(out)?;
    let r = write_into(
        &tmp, out, arrays, ints, vocab, config, data, provenance, created, version,
    );
    if r.is_err() {
        // only this call's own directory, made above
        let _ = fs::remove_dir_all(&tmp);
    }
    r
}

/// A new directory beside `out`, this call's own: named after the whole of `out` (two outputs may
/// differ only after a dot) and never one that exists.
fn partial(out: &Path) -> Result<PathBuf> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let Some(name) = out.file_name() else {
        return bad(format!("{} names no directory", out.display()));
    };
    if let Some(p) = out.parent() {
        io(p, fs::create_dir_all(p))?;
    }
    loop {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let mut name = name.to_os_string();
        name.push(format!(".partial-{}-{n}", std::process::id()));
        let tmp = out.with_file_name(name);
        match fs::create_dir(&tmp) {
            // left by a killed process that had this one's id: not ours to use or remove
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            r => io(&tmp, r)?,
        }
        return Ok(tmp);
    }
}

/// Writes the whole checkpoint in `tmp`, then renames it to `out`.
#[allow(clippy::too_many_arguments)]
fn write_into(
    tmp: &Path,
    out: &Path,
    arrays: &BTreeMap<String, Array>,
    ints: &BTreeMap<String, IntArray>,
    vocab: &[String],
    config: Value,
    data: Value,
    provenance: Value,
    created: &str,
    version: u64,
) -> Result<String> {
    io(tmp, fs::create_dir(tmp.join("arrays")))?;
    let mut meta = Map::new();
    for (name, a) in arrays {
        let b = npy_bytes(a);
        let fp = tmp.join("arrays").join(format!("{name}.npy"));
        io(&fp, fs::write(&fp, &b))?;
        meta.insert(name.clone(), serde_json::json!({"file": format!("arrays/{name}.npy"), "dtype": "<f8", "shape": a.shape, "sha256": sha256_hex(&b)}));
    }
    for (name, a) in ints {
        let b = npy_bytes_int(a);
        let fp = tmp.join("arrays").join(format!("{name}.npy"));
        io(&fp, fs::write(&fp, &b))?;
        meta.insert(name.clone(), serde_json::json!({"file": format!("arrays/{name}.npy"), "dtype": a.data.descr(), "shape": a.shape, "sha256": sha256_hex(&b)}));
    }
    let vt = vocab.join("\n") + "\n";
    let vp = tmp.join("vocab.txt");
    io(&vp, fs::write(&vp, vt.as_bytes()))?;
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
    let mp = tmp.join("manifest.json");
    let text = serde_json::to_string_pretty(&Value::Object(man)).unwrap();
    io(
        &mp,
        fs::File::create(&mp).and_then(|mut f| f.write_all(text.as_bytes())),
    )?;
    for e in io(tmp, fs::read_dir(tmp.join("arrays")))?.flatten() {
        let mut p = io(&e.path(), fs::metadata(e.path()))?.permissions();
        p.set_readonly(true);
        let _ = fs::set_permissions(e.path(), p);
    }
    for f in [&mp, &vp] {
        let mut p = io(f, fs::metadata(f))?.permissions();
        p.set_readonly(true);
        let _ = fs::set_permissions(f, p);
    }
    io(out, fs::rename(tmp, out))?;
    Ok(id)
}
