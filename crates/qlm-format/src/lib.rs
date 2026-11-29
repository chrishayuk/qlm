//! Q-LM portable model format: immutable checkpoints.
//!
//! A checkpoint is a directory written once and never modified (the research repo's
//! `q-lm/v6/ckpt.py` writes the same format):
//!
//! ```text
//! manifest.json   format, configuration, data identifiers, revisions, per-file sha256
//! vocab.txt       the vocabulary in id order
//! arrays/*.npy    little-endian float64, C order
//! ```
//!
//! The checkpoint id is the sha256 of the manifest's canonical content (every key except
//! `checkpoint_id` and `created`, keys sorted, no whitespace), so equal ids mean equal
//! checkpoints. [`Checkpoint::open`] verifies the format, every file's hash and the id.
//! [`write`] refuses an existing directory and writes through a temporary directory and a
//! rename, so a reader never sees a partial checkpoint.

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub const FORMAT: &str = "qlm-fblock-checkpoint";
pub const VERSION: u64 = 1;

#[derive(Debug)]
pub enum Error {
    Io(PathBuf, std::io::Error),
    Format(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(p, e) => write!(f, "{}: {e}", p.display()),
            Error::Format(s) => write!(f, "{s}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn io<T>(p: &Path, r: std::io::Result<T>) -> Result<T> {
    r.map_err(|e| Error::Io(p.to_path_buf(), e))
}

fn bad<T>(s: impl Into<String>) -> Result<T> {
    Err(Error::Format(s.into()))
}

/// A dense float64 array in C order.
#[derive(Clone, Debug, PartialEq)]
pub struct Array {
    pub shape: Vec<usize>,
    pub data: Vec<f64>,
}

impl Array {
    pub fn new(shape: Vec<usize>, data: Vec<f64>) -> Self {
        assert_eq!(
            shape.iter().product::<usize>(),
            data.len(),
            "shape does not match data"
        );
        Array { shape, data }
    }
    pub fn rows(&self) -> usize {
        self.shape.first().copied().unwrap_or(1)
    }
    pub fn cols(&self) -> usize {
        if self.shape.len() >= 2 {
            self.shape[1..].iter().product()
        } else {
            1
        }
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

// --- .npy (versions 1.0 to 3.0; '<f8' only) -------------------------------------------------------

/// Parse a .npy file holding a little-endian float64 C-order array.
pub fn npy_parse(bytes: &[u8]) -> Result<Array> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return bad("not a .npy file");
    }
    let major = bytes[6];
    let (hlen, start) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        2 | 3 => {
            if bytes.len() < 12 {
                return bad("truncated .npy header");
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12,
            )
        }
        v => return bad(format!(".npy version {v} not supported")),
    };
    let header = std::str::from_utf8(
        bytes
            .get(start..start + hlen)
            .ok_or(Error::Format("truncated .npy header".into()))?,
    )
    .map_err(|_| Error::Format(".npy header is not text".into()))?;
    let field = |k: &str| -> Result<&str> {
        let i = header
            .find(&format!("'{k}'"))
            .ok_or(Error::Format(format!(".npy header lacks {k}")))?;
        Ok(header[i + k.len() + 2..]
            .trim_start()
            .trim_start_matches(':')
            .trim_start())
    };
    let descr = field("descr")?;
    if !(descr.starts_with("'<f8'") || descr.starts_with("'float64'")) {
        return bad(format!(
            ".npy dtype {} (only '<f8')",
            &descr[..descr.find(',').unwrap_or(descr.len())]
        ));
    }
    if !field("fortran_order")?.starts_with("False") {
        return bad(".npy array is Fortran-ordered");
    }
    let sh = field("shape")?;
    let close = sh.find(')').ok_or(Error::Format(".npy shape".into()))?;
    let shape: Vec<usize> = sh[1..close]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse()
                .map_err(|_| Error::Format(format!(".npy shape {s:?}")))
        })
        .collect::<Result<_>>()?;
    let n: usize = shape.iter().product();
    let body = &bytes[start + hlen..];
    if body.len() != 8 * n {
        return bad(format!(
            ".npy body holds {} bytes, shape needs {}",
            body.len(),
            8 * n
        ));
    }
    let (chunks, _) = body.as_chunks::<8>();
    let data = chunks.iter().map(|c| f64::from_le_bytes(*c)).collect();
    Ok(Array { shape, data })
}

/// Serialise as a version 1.0 .npy (what `np.save` writes for small headers).
pub fn npy_bytes(a: &Array) -> Vec<u8> {
    let shape = match a.shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", a.shape[0]),
        _ => format!(
            "({})",
            a.shape
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let mut h = format!("{{'descr': '<f8', 'fortran_order': False, 'shape': {shape}, }}");
    let pad = 64 - (10 + h.len() + 1) % 64;
    h.push_str(&" ".repeat(pad % 64));
    h.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&(h.len() as u16).to_le_bytes());
    out.extend_from_slice(h.as_bytes());
    for x in &a.data {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

// --- canonical JSON (Python's json.dumps(sort_keys=True, separators=(",", ":"))) ------------------

fn canon_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7f => {
                // ensure_ascii: escape as UTF-16 code units
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{u:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Canonical JSON matching Python's `json.dumps(o, sort_keys=True, separators=(",", ":"))`.
/// Floats are not supported in hashed content (their text form is not portable); manifests
/// hold only strings, integers, booleans, null, lists and objects there.
pub fn canonical(v: &Value) -> Result<String> {
    fn go(v: &Value, out: &mut String) -> Result<()> {
        match v {
            Value::Null => out.push_str("null"),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Number(n) => {
                if n.is_f64() {
                    return bad("floats are not allowed in a checkpoint's hashed manifest");
                }
                out.push_str(&n.to_string())
            }
            Value::String(s) => canon_str(s, out),
            Value::Array(a) => {
                out.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    go(x, out)?;
                }
                out.push(']');
            }
            Value::Object(m) => {
                out.push('{');
                let sorted: BTreeMap<&String, &Value> = m.iter().collect();
                for (i, (k, x)) in sorted.into_iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    canon_str(k, out);
                    out.push(':');
                    go(x, out)?;
                }
                out.push('}');
            }
        }
        Ok(())
    }
    let mut s = String::new();
    go(v, &mut s)?;
    Ok(s)
}

fn body_of(man: &Map<String, Value>) -> Value {
    Value::Object(
        man.iter()
            .filter(|(k, _)| k.as_str() != "checkpoint_id" && k.as_str() != "created")
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect(),
    )
}

// --- checkpoints ---------------------------------------------------------------------------------

/// An opened, verified checkpoint.
#[derive(Debug, Clone)]
pub struct Checkpoint {
    pub path: PathBuf,
    pub id: String,
    pub manifest: Value,
    pub vocab: Vec<String>,
    pub arrays: BTreeMap<String, Array>,
}

impl Checkpoint {
    /// Open and verify a checkpoint: its format and version, every file's sha256, and its id.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mp = path.join("manifest.json");
        let man: Value = serde_json::from_slice(&io(&mp, fs::read(&mp))?)
            .map_err(|e| Error::Format(format!("{}: {e}", mp.display())))?;
        let obj = man
            .as_object()
            .ok_or(Error::Format("manifest is not an object".into()))?;
        if obj.get("format").and_then(Value::as_str) != Some(FORMAT)
            || obj.get("format_version").and_then(Value::as_u64) != Some(VERSION)
        {
            return bad(format!(
                "{}: not a {FORMAT} v{VERSION} checkpoint",
                path.display()
            ));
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
            let fp = path.join(file);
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
        let vocab: Vec<String> = vt.split('\n').take(size).map(str::to_string).collect();
        if vocab.len() != size {
            return bad("vocab is shorter than its stated size");
        }
        let mut arrays = BTreeMap::new();
        for (name, m) in obj
            .get("arrays")
            .and_then(Value::as_object)
            .ok_or(Error::Format("manifest lacks arrays".into()))?
        {
            let a = npy_parse(&read_checked(m, name)?)?;
            let shape: Vec<usize> = m
                .get("shape")
                .and_then(Value::as_array)
                .map(|s| {
                    s.iter()
                        .filter_map(Value::as_u64)
                        .map(|x| x as usize)
                        .collect()
                })
                .unwrap_or_default();
            if shape != a.shape {
                return bad(format!(
                    "{name}: shape {:?} differs from the manifest's {shape:?}",
                    a.shape
                ));
            }
            arrays.insert(name.clone(), a);
        }
        Ok(Checkpoint {
            path,
            id,
            manifest: man,
            vocab,
            arrays,
        })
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
}

/// Write a new checkpoint. Refuses an existing `out`. Returns the checkpoint id.
/// `config`, `data` and `provenance` must not contain floats (they are hashed canonically).
pub fn write(
    out: impl AsRef<Path>,
    arrays: &BTreeMap<String, Array>,
    vocab: &[String],
    config: Value,
    data: Value,
    provenance: Value,
    created: &str,
) -> Result<String> {
    let out = out.as_ref();
    if out.exists() {
        return bad(format!(
            "checkpoint {} exists: checkpoints are immutable",
            out.display()
        ));
    }
    let tmp = out.with_extension(format!("partial-{}", std::process::id()));
    io(&tmp, fs::create_dir_all(tmp.join("arrays")))?;
    let mut meta = Map::new();
    for (name, a) in arrays {
        let b = npy_bytes(a);
        let fp = tmp.join("arrays").join(format!("{name}.npy"));
        io(&fp, fs::write(&fp, &b))?;
        meta.insert(name.clone(), serde_json::json!({"file": format!("arrays/{name}.npy"), "dtype": "<f8", "shape": a.shape, "sha256": sha256_hex(&b)}));
    }
    let vt = vocab.join("\n") + "\n";
    let vp = tmp.join("vocab.txt");
    io(&vp, fs::write(&vp, vt.as_bytes()))?;
    let mut body = Map::new();
    body.insert("format".into(), FORMAT.into());
    body.insert("format_version".into(), VERSION.into());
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
    for e in io(&tmp, fs::read_dir(tmp.join("arrays")))?.flatten() {
        let mut p = io(&e.path(), fs::metadata(e.path()))?.permissions();
        p.set_readonly(true);
        let _ = fs::set_permissions(e.path(), p);
    }
    for f in [&mp, &vp] {
        let mut p = io(f, fs::metadata(f))?.permissions();
        p.set_readonly(true);
        let _ = fs::set_permissions(f, p);
    }
    io(out, fs::rename(&tmp, out))?;
    Ok(id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npy_round_trip() {
        for shape in [vec![], vec![3], vec![2, 3], vec![2, 1, 4]] {
            let n: usize = shape.iter().product();
            let a = Array::new(
                shape.clone(),
                (0..n).map(|i| i as f64 * 0.5 - 1.25).collect(),
            );
            let b = npy_bytes(&a);
            assert_eq!(
                (10 + u16::from_le_bytes([b[8], b[9]]) as usize) % 64,
                0,
                "header aligned to 64"
            );
            assert_eq!(npy_parse(&b).unwrap(), a);
        }
    }

    #[test]
    fn canonical_matches_python() {
        let v = serde_json::json!({"b": [1, true, null], "a": {"z": "é\n", "y": -3}});
        assert_eq!(
            canonical(&v).unwrap(),
            concat!(
                r#"{"a":{"y":-3,"z":""#,
                "\\u00e9\\n",
                r#""},"b":[1,true,null]}"#
            )
        );
        assert!(canonical(&serde_json::json!({"x": 0.5})).is_err());
    }

    #[test]
    fn write_open_verify_and_immutability() {
        let dir = std::env::temp_dir().join(format!("qlm-format-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let out = dir.join("ck");
        fs::create_dir_all(&dir).unwrap();
        let mut arrays = BTreeMap::new();
        arrays.insert(
            "w".to_string(),
            Array::new(vec![2, 2], vec![1.0, -2.0, 3.5, 0.0]),
        );
        let vocab = vec!["a".to_string(), "b".to_string()];
        let id = write(
            &out,
            &arrays,
            &vocab,
            serde_json::json!({"d": 2}),
            serde_json::json!({}),
            serde_json::json!({}),
            "now",
        )
        .unwrap();
        let ck = Checkpoint::open(&out).unwrap();
        assert_eq!(ck.id, id);
        assert_eq!(ck.vocab, vocab);
        assert_eq!(ck.array("w").unwrap(), &arrays["w"]);
        assert!(write(
            &out,
            &arrays,
            &vocab,
            serde_json::json!({}),
            serde_json::json!({}),
            serde_json::json!({}),
            "now"
        )
        .is_err());
        // tampering with an array is detected
        let fp = out.join("arrays/w.npy");
        let mut p = fs::metadata(&fp).unwrap().permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        p.set_readonly(false);
        fs::set_permissions(&fp, p).unwrap();
        let mut b = fs::read(&fp).unwrap();
        let k = b.len() - 1;
        b[k] ^= 1;
        fs::write(&fp, b).unwrap();
        assert!(Checkpoint::open(&out).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
