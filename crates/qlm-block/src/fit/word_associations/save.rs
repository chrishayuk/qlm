//! Saving a counted table with its parent as one new checkpoint.
use super::{Fitted, Settings};
use crate::fit::base::{decimals, Split};
use crate::sections::native::MODEL_PROVENANCE;
use crate::sections::{word_associations::NAME, write_native, NativeModel, Sections};
use qlm_format::native::{HASH_POPULATION, POLICIES};
use qlm_format::{sha256_hex, Checkpoint, Error, NativeHashes, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

const WRITER: &str = concat!(
    "qlm-block/fit/word_associations ",
    env!("CARGO_PKG_VERSION")
);

/// Write the parent's model and sections with the table added, and return the new checkpoint's id. `text` names the
/// text that was counted, and `text_sha256` is the digest of its words.
#[allow(clippy::too_many_arguments)]
pub fn save(
    parent: &Checkpoint,
    fitted: &Fitted,
    settings: &Settings,
    text: &Split,
    text_sha256: &str,
    engine: String,
    out: &Path,
    created: &str,
) -> Result<String> {
    let recorded = |key: &str| parent.provenance().get(key).cloned();
    let (Some(Value::Object(old)), Some(hashes), Some(policies), Some(_)) = (
        recorded("sections"),
        recorded("hashes"),
        parent.config(POLICIES).cloned(),
        recorded(MODEL_PROVENANCE),
    ) else {
        return Err(Error::Format(
            "the parent is not a native checkpoint".into(),
        ));
    };
    let sections = Sections::from_checkpoint(parent)?;
    let mut provenance: BTreeMap<String, Value> = old.into_iter().collect();
    provenance.insert(
        NAME.into(),
        json!({
            "writer": WRITER, "sources": [text.record()], "text_sha256": text_sha256, "parent": parent.id,
            "identity": crate::lexical::FORM, "settings": decimals(json!(settings)),
            "classes_from": "the parent's embedding, by k-means",
            "counted": fitted.measured,
            "classes": {"rounds": fitted.rounds, "settled": fitted.settled},
        }),
    );
    let model = NativeModel::of_checkpoint(parent, &sections)?;
    let mut joint = sections;
    joint.word_associations = Some(fitted.table.clone().into());
    let seen = json!([hashes[HASH_POPULATION], [text.role, text.sha256]]);
    let hashes = NativeHashes {
        engine,
        population: sha256_hex(seen.to_string().as_bytes()),
    };
    write_native(
        &model,
        &joint,
        policies,
        &provenance,
        &[],
        &hashes,
        out,
        created,
    )
}
