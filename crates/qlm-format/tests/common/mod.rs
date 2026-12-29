//! What the format's tests share: a checkpoint written from any parts under a valid declaration.
#![allow(dead_code)]

use qlm_format::native::{POLICIES, POLICY_KEYS};
use qlm_format::{write_native, Array, IntArray, NativeHashes, Result};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::path::Path;

pub const ENGINE: &str = "c9c09c733f57f02dce696c392d7676f105fc29096f1d6823d17314a47733fcd1";
pub const POPULATION: &str = "faecc327389034a0ff778bb53f45d213ef03af08015ab340fe2c4cd8ececf54c";

pub fn hashes() -> NativeHashes {
    NativeHashes {
        engine: ENGINE.into(),
        population: POPULATION.into(),
    }
}

/// `config` with every policy group declared as unused.
pub fn declared(mut config: Value) -> Value {
    let none = POLICY_KEYS.iter().map(|k| ((*k).into(), Value::Null));
    config[POLICIES] = Value::Object(none.collect());
    config
}

/// Writes these parts at `out` under a valid declaration.
#[allow(clippy::too_many_arguments)]
pub fn write(
    out: impl AsRef<Path>,
    arrays: &BTreeMap<String, Array>,
    ints: &BTreeMap<String, IntArray>,
    vocab: &[String],
    config: Value,
    data: Value,
    provenance: Value,
    created: &str,
) -> Result<String> {
    let provenance: Map<String, Value> = serde_json::from_value(provenance).unwrap();
    write_native(
        out,
        arrays,
        ints,
        vocab,
        declared(config),
        data,
        provenance,
        &hashes(),
        created,
    )
}
