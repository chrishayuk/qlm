//! Reading and writing a section's fields: decimal strings for reals (hashed manifests hold no
//! floats), integers, flags, and typed arrays with their shapes checked.

use crate::model::source::{Read, Source};
use qlm_format::{Array, Error, IntArray, IntData, Result};
use serde_json::Value;
use std::collections::BTreeMap;

pub(super) fn bad<T>(s: impl Into<String>) -> Result<T> {
    Err(Error::Format(s.into()))
}

/// A real as its shortest round-trip decimal string.
pub(super) fn dec(x: f64) -> Value {
    Value::String(format!("{x:?}"))
}

/// The arrays a section adds.
#[derive(Default)]
pub(super) struct Out {
    pub floats: BTreeMap<String, Array>,
    pub ints: BTreeMap<String, IntArray>,
}

impl Out {
    pub fn float(&mut self, name: &str, shape: Vec<usize>, data: Vec<f64>) {
        self.floats.insert(name.into(), Array::new(shape, data));
    }
    pub fn int(&mut self, name: &str, shape: Vec<usize>, data: IntData) {
        self.ints.insert(name.into(), IntArray::new(shape, data));
    }
    pub fn mask(&mut self, name: &str, m: &[bool]) {
        self.int(
            name,
            vec![m.len()],
            IntData::U1(m.iter().map(|&b| b as u8).collect()),
        );
    }
}

/// A section object: its fields, with unknown fields and other versions refused.
pub(super) struct Sec<'a> {
    pub name: String,
    obj: &'a serde_json::Map<String, Value>,
}

impl<'a> Sec<'a> {
    pub fn new(name: &str, v: &'a Value, fields: &[&str]) -> Result<Self> {
        let obj = v
            .as_object()
            .ok_or(Error::Format(format!("{name} must be an object")))?;
        if let Some(k) = obj.keys().find(|k| !fields.contains(&k.as_str())) {
            return bad(format!("{name} has an unknown field {k:?}"));
        }
        Ok(Sec {
            name: name.into(),
            obj,
        })
    }
    /// A top-level section: also its version (1).
    pub fn versioned(name: &str, v: &'a Value, fields: &[&str]) -> Result<Self> {
        let s = Self::new(name, v, fields)?;
        if s.obj.get("version").and_then(Value::as_u64) != Some(1) {
            return bad(format!("{name}.version must be 1"));
        }
        Ok(s)
    }
    pub fn get(&self, k: &str) -> Result<&'a Value> {
        self.obj
            .get(k)
            .ok_or(Error::Format(format!("{} lacks {k}", self.name)))
    }
    pub fn opt(&self, k: &str) -> Option<&'a Value> {
        self.obj.get(k).filter(|v| !v.is_null())
    }
    pub fn real(&self, k: &str) -> Result<f64> {
        real(self.get(k)?, &format!("{}.{k}", self.name))
    }
    pub fn uint(&self, k: &str) -> Result<u64> {
        self.get(k)?
            .as_u64()
            .ok_or(Error::Format(format!("{}.{k} must be a count", self.name)))
    }
    pub fn flag(&self, k: &str) -> Result<bool> {
        self.get(k)?.as_bool().ok_or(Error::Format(format!(
            "{}.{k} must be a boolean",
            self.name
        )))
    }
    pub fn text(&self, k: &str) -> Result<&'a str> {
        self.get(k)?
            .as_str()
            .ok_or(Error::Format(format!("{}.{k} must be a string", self.name)))
    }
}

/// A real from a decimal string.
pub(super) fn real(v: &Value, what: &str) -> Result<f64> {
    let s = v
        .as_str()
        .ok_or(Error::Format(format!("{what} must be a decimal string")))?;
    s.parse::<f64>()
        .map_err(|_| Error::Format(format!("{what}: {s:?} is not a number")))
}

/// An integer array a section keeps or converts (moved out of the checkpoint when its integer arrays
/// were taken), its shape checked.
fn shaped(ck: &Source, name: &str, shape: &[Option<usize>]) -> Result<IntArray> {
    let a = ck.take_int(name)?;
    let ok = a.shape.len() == shape.len()
        && a.shape
            .iter()
            .zip(shape)
            .all(|(&s, w)| w.is_none_or(|w| s == w));
    if !ok {
        return bad(format!("{name}: shape {:?}, expected {shape:?}", a.shape));
    }
    Ok(a)
}

pub(super) fn floats<'a>(ck: &Source<'a>, name: &str, shape: &[Option<usize>]) -> Result<Read<'a>> {
    let a = ck.array(name)?;
    let ok = a.shape.len() == shape.len()
        && a.shape
            .iter()
            .zip(shape)
            .all(|(&s, w)| w.is_none_or(|w| s == w));
    if !ok {
        return bad(format!("{name}: shape {:?}, expected {shape:?}", a.shape));
    }
    Ok(a)
}

/// [`floats`] for a table the section keeps whole: taken out of the checkpoint (moved in the moving form,
/// copied in the borrowed one), after the same shape check.
pub(super) fn floats_kept(ck: &Source, name: &str, shape: &[Option<usize>]) -> Result<Array> {
    drop(floats(ck, name, shape)?);
    ck.take(name)
}

pub(super) fn mask(ck: &Source, name: &str, len: usize) -> Result<Vec<bool>> {
    match &shaped(ck, name, &[Some(len)])?.data {
        IntData::U1(v) => v
            .iter()
            .map(|&b| match b {
                0 => Ok(false),
                1 => Ok(true),
                _ => bad(format!("{name} holds {b}; a mask holds 0 or 1")),
            })
            .collect(),
        d => bad(format!("{name}: dtype {}, a mask is |u1", d.descr())),
    }
}

pub(super) fn u2(
    ck: &Source,
    name: &str,
    shape: &[Option<usize>],
) -> Result<(Vec<u16>, Vec<usize>)> {
    let a = shaped(ck, name, shape)?;
    match a.data {
        IntData::U2(v) => Ok((v, a.shape)),
        d => bad(format!("{name}: dtype {}, expected <u2", d.descr())),
    }
}

pub(super) fn u4(ck: &Source, name: &str, shape: &[Option<usize>]) -> Result<Vec<u32>> {
    match shaped(ck, name, shape)?.data {
        IntData::U4(v) => Ok(v),
        d => bad(format!("{name}: dtype {}, expected <u4", d.descr())),
    }
}

pub(super) fn u8s(ck: &Source, name: &str, shape: &[Option<usize>]) -> Result<Vec<u64>> {
    match shaped(ck, name, shape)?.data {
        IntData::U8(v) => Ok(v),
        d => bad(format!("{name}: dtype {}, expected <u8", d.descr())),
    }
}

pub(super) fn i8s(ck: &Source, name: &str, shape: &[Option<usize>]) -> Result<Vec<i64>> {
    match shaped(ck, name, shape)?.data {
        IntData::I8(v) => Ok(v),
        d => bad(format!("{name}: dtype {}, expected <i8", d.descr())),
    }
}

pub(super) fn u1s(ck: &Source, name: &str, shape: &[Option<usize>]) -> Result<Vec<u8>> {
    match shaped(ck, name, shape)?.data {
        IntData::U1(v) => Ok(v),
        d => bad(format!("{name}: dtype {}, expected |u1", d.descr())),
    }
}
