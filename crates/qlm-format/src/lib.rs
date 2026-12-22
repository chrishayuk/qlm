//! Q-LM portable model format: immutable checkpoints.
//!
//! A checkpoint is a directory written once and never modified (the research repo's
//! `q-lm/v6/ckpt.py` writes the same format):
//!
//! ```text
//! manifest.json   format, configuration, data identifiers, revisions, per-file sha256
//! vocab.txt       the vocabulary in id order
//! arrays/*.npy    little-endian float64, C order (format version 1); version 2 adds
//!                 integer arrays (|u1, <u2, <u4, <u8, <i8), each with its dtype in the manifest
//! ```
//!
//! **Versions.** A checkpoint with float64 arrays only is format version 1, written and hashed
//! exactly as before; one with integer arrays is version 2 ([`write_typed`]). This engine opens
//! both; an engine that knows only version 1 refuses a version 2 checkpoint by its version.
//!
//! The checkpoint id is the sha256 of the manifest's canonical content (every key except
//! `checkpoint_id` and `created`, keys sorted, no whitespace), so equal ids mean equal
//! checkpoints. [`Checkpoint::open`] verifies the format, every file's hash and the id.
//! [`write`] refuses an existing directory and writes through a temporary directory and a
//! rename, so a reader never sees a partial checkpoint.
//!
//! Layout: [`npy`] (array files), [`canonical`] (the hashed JSON form), [`checkpoint`]
//! (open, verify, write).
//!
//! **Compatibility.** `config.requires` lists features whose meaning an engine must implement
//! to execute the checkpoint ([`Checkpoint::check_requires`]); an engine refuses a checkpoint
//! requiring one it lacks rather than silently ignoring a section. Checkpoints without it load
//! as before. **Provenance** records the research revision (Python writer) and, from this
//! version, the engine revision ([`ENGINE_REVISION`]).

use sha2::{Digest, Sha256};
use std::fmt;
use std::path::{Path, PathBuf};

pub mod canonical;
pub mod checkpoint;
pub mod native;
pub mod npy;
pub mod pull;
pub mod text;

pub use canonical::canonical;
pub use checkpoint::{write, write_typed, Checkpoint};
pub use native::{write_native, NativeHashes, NativeRefusal, VERSION_NATIVE};
pub use npy::{npy_bytes, npy_bytes_int, npy_parse, npy_parse_any, IntArray, IntData, NpyArray};

pub const FORMAT: &str = "qlm-fblock-checkpoint";
/// Format version of a checkpoint with float64 arrays only.
pub const VERSION: u64 = 1;
/// Format version of a checkpoint that also holds integer arrays.
pub const VERSION_INT: u64 = 2;

/// The engine source revision this build was compiled from: `git describe`-style
/// `<commit>[-dirty]`, or `unknown` outside a git checkout (set by `build.rs`).
pub const ENGINE_REVISION: &str = env!("QLM_ENGINE_REVISION");

#[derive(Debug)]
pub enum Error {
    Io(PathBuf, std::io::Error),
    Format(String),
    /// A version 3 (native) checkpoint's own rules refused it ([`native::NativeRefusal`]).
    Native(native::NativeRefusal),
    /// The checkpoint at `path` requires features this engine does not implement
    /// ([`Checkpoint::check_requires`]).
    Unsupported {
        path: PathBuf,
        missing: Vec<String>,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(p, e) => write!(f, "{}: {e}", p.display()),
            Error::Format(s) => write!(f, "{s}"),
            Error::Native(r) => write!(f, "{r}"),
            Error::Unsupported { path, missing } => write!(
                f,
                "{}: requires {missing:?}, which this engine ({ENGINE_REVISION}) does not implement",
                path.display()
            ),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn io<T>(p: &Path, r: std::io::Result<T>) -> Result<T> {
    r.map_err(|e| Error::Io(p.to_path_buf(), e))
}

pub(crate) fn bad<T>(s: impl Into<String>) -> Result<T> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::fs;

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
