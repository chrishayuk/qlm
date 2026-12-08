//! The frozen manifest of the files a checkpoint was made from (`provenance.dependencies`).

use super::fields::bad;
use qlm_format::Result;
use serde_json::{json, Value};

/// A file a checkpoint was made from, by its path (as the writer names it) and content.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Dependency {
    pub path: String,
    /// sha256 of the file, 64 lowercase hex digits.
    pub sha256: String,
}

impl Dependency {
    /// The manifest of `deps`, sorted by path (`None` for none). Refuses an empty or repeated
    /// path and a malformed sha256.
    pub(super) fn manifest(deps: &[Dependency]) -> Result<Option<Value>> {
        if deps.is_empty() {
            return Ok(None);
        }
        let mut d = deps.to_vec();
        d.sort();
        for (i, x) in d.iter().enumerate() {
            if x.path.is_empty() || (i > 0 && d[i - 1].path == x.path) {
                return bad(format!("dependency path {:?} is empty or repeated", x.path));
            }
            let hex = x
                .sha256
                .bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c));
            if x.sha256.len() != 64 || !hex {
                return bad(format!(
                    "dependency {:?}: sha256 {:?} is not 64 lowercase hex digits",
                    x.path, x.sha256
                ));
            }
        }
        Ok(Some(
            d.iter()
                .map(|x| json!({"path": x.path, "sha256": x.sha256}))
                .collect(),
        ))
    }
}
