//! Q-LM portable model format: immutable checkpoints.
//!
//! A checkpoint is a directory written once and never modified:
//!
//! ```text
//! manifest.json   format, configuration, data identifiers, revisions, per-file sha256
//! vocab.txt       the vocabulary in id order
//! arrays/*.npy    little-endian float64 or integers (|u1, <u2, <u4, <u8, <i8), C order
//! ```
//!
//! There is one format version, [`VERSION_NATIVE`] ([`native`]). Every other version is refused.
//!
//! The checkpoint id is the sha256 of the manifest's canonical content (every key except
//! `checkpoint_id` and `created`, keys sorted, no whitespace), so equal ids mean equal
//! checkpoints. [`Checkpoint::open`] verifies the format, every file's hash and the id.
//! [`write_native`] refuses an existing directory and writes through a temporary directory and a
//! rename, so a reader never sees a partial checkpoint.
//!
//! Layout: [`npy`] (array files), [`canonical`] (the hashed JSON form), [`checkpoint`]
//! (open, verify, write).
//!
//! **Compatibility.** `config.requires` lists features whose meaning an engine must implement
//! to execute the checkpoint ([`Checkpoint::check_requires`]); an engine refuses a checkpoint
//! requiring one it lacks rather than silently ignoring a section. **Provenance** records the engine
//! revision ([`ENGINE_REVISION`]).

use sha2::{Digest, Sha256};
use std::fmt;
use std::path::{Path, PathBuf};

mod assemble;
pub mod canonical;
pub mod checkpoint;
pub mod native;
pub mod npy;
pub mod pull;
pub mod text;

pub use canonical::canonical;
pub use checkpoint::Checkpoint;
pub use native::{unwritten_native, write_native, NativeHashes, NativeRefusal, VERSION_NATIVE};
pub use npy::{npy_bytes, npy_bytes_int, npy_parse, npy_parse_any, IntArray, IntData, NpyArray};

pub const FORMAT: &str = "qlm-fblock-checkpoint";

/// The engine source revision this build was compiled from: `git describe`-style
/// `<commit>[-dirty]`, or `unknown` outside a git checkout (set by `build.rs`).
pub const ENGINE_REVISION: &str = env!("QLM_ENGINE_REVISION");

#[derive(Debug)]
pub enum Error {
    Io(PathBuf, std::io::Error),
    Format(String),
    /// A version 3 (native) checkpoint's own rules refused it ([`native::NativeRefusal`]).
    Native(native::NativeRefusal),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(p, e) => write!(f, "{}: {e}", p.display()),
            Error::Format(s) => write!(f, "{s}"),
            Error::Native(r) => write!(f, "{r}"),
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
}
