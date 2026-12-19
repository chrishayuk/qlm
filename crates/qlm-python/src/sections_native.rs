//! The `native=` argument of `write_sections`: a format-3 checkpoint's model parts, policies and identity hashes,
//! parsed into qlm_block::sections::NativeModel (written by qlm_block::sections::write_native, with no base).
//!
//! `native` is a dict with exactly these keys:
//! - `vocab`: list of words;
//! - `arrays`: {name: float64 ndarray}, the model's own arrays;
//! - `ints`: {name: unsigned integer ndarray (uint8, uint16, uint32 or uint64)}, possibly empty;
//! - `config`: the model's config (no `requires`, no `policies`);
//! - `model_provenance`: {"writer", "sources": [{"path", "sha256"}]} for the model's own stages;
//! - `policies`: every policy group, each an object or None;
//! - `hashes`: {"engine": sha256 of the engine binary, "population": sha256 of the population manifest}.

use crate::args::err;
use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use qlm_block::sections::NativeModel;
use qlm_format::{Array, IntArray, IntData, NativeHashes};
use serde_json::Value;
use std::collections::BTreeMap;

/// The keys of the `native` dict.
pub const NATIVE_KEYS: &[&str] = &[
    "vocab",
    "arrays",
    "ints",
    "config",
    "model_provenance",
    "policies",
    "hashes",
];

/// The parsed `native` argument.
pub struct NativeArgs {
    pub model: NativeModel,
    pub policies: Value,
    pub hashes: NativeHashes,
}

fn get<'py>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<Bound<'py, PyAny>> {
    d.get_item(k)?
        .ok_or_else(|| PyValueError::new_err(format!("native: missing {k:?}")))
}

fn floats(d: &Bound<'_, PyDict>) -> PyResult<BTreeMap<String, Array>> {
    let mut out = BTreeMap::new();
    for (k, v) in d.iter() {
        let name: String = k.extract()?;
        let a: PyReadonlyArrayDyn<'_, f64> = v.extract().map_err(|_| {
            PyValueError::new_err(format!("native.arrays[{name:?}]: a float64 ndarray"))
        })?;
        let shape = a.shape().to_vec();
        let data = a.as_array().iter().copied().collect();
        out.insert(name, Array::new(shape, data));
    }
    Ok(out)
}

fn int_array(name: &str, v: &Bound<'_, PyAny>) -> PyResult<IntArray> {
    macro_rules! try_as {
        ($t:ty, $variant:ident) => {
            if let Ok(a) = v.extract::<PyReadonlyArrayDyn<'_, $t>>() {
                return Ok(IntArray {
                    shape: a.shape().to_vec(),
                    data: IntData::$variant(a.as_array().iter().copied().collect()),
                });
            }
        };
    }
    try_as!(u8, U1);
    try_as!(u16, U2);
    try_as!(u32, U4);
    try_as!(u64, U8);
    Err(PyValueError::new_err(format!(
        "native.ints[{name:?}]: a uint8, uint16, uint32 or uint64 ndarray"
    )))
}

fn ints(d: &Bound<'_, PyDict>) -> PyResult<BTreeMap<String, IntArray>> {
    let mut out = BTreeMap::new();
    for (k, v) in d.iter() {
        let name: String = k.extract()?;
        let a = int_array(&name, &v)?;
        out.insert(name, a);
    }
    Ok(out)
}

/// Parses the `native` dict (see the module documentation). Refuses a missing or unknown key.
pub fn parse(py: Python<'_>, d: &Bound<'_, PyDict>) -> PyResult<NativeArgs> {
    for k in d.keys() {
        let k: String = k.extract()?;
        if !NATIVE_KEYS.contains(&k.as_str()) {
            return Err(PyValueError::new_err(format!("native: unknown key {k:?}")));
        }
    }
    let config = match crate::from_py_json(py, &get(d, "config")?)? {
        Value::Object(c) => c,
        _ => return Err(PyValueError::new_err("native.config: a dict")),
    };
    let hashes = get(d, "hashes")?;
    let hashes = hashes
        .cast::<PyDict>()
        .map_err(|_| PyValueError::new_err("native.hashes: a dict"))?;
    for k in hashes.keys() {
        let k: String = k.extract()?;
        if !["engine", "population"].contains(&k.as_str()) {
            return Err(PyValueError::new_err(format!(
                "native.hashes: unknown key {k:?}"
            )));
        }
    }
    let as_dict = |k: &str| -> PyResult<Bound<'_, PyDict>> {
        get(d, k)?
            .cast_into::<PyDict>()
            .map_err(|_| PyValueError::new_err(format!("native.{k}: a dict")))
    };
    Ok(NativeArgs {
        model: NativeModel {
            vocab: get(d, "vocab")?.extract().map_err(err)?,
            arrays: floats(&as_dict("arrays")?)?,
            ints: ints(&as_dict("ints")?)?,
            config,
            provenance: crate::from_py_json(py, &get(d, "model_provenance")?)?,
        },
        policies: crate::from_py_json(py, &get(d, "policies")?)?,
        hashes: NativeHashes {
            engine: get(hashes, "engine")?.extract()?,
            population: get(hashes, "population")?.extract()?,
        },
    })
}
