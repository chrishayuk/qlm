//! `.npy` files (versions 1.0 to 3.0; C order only).
//!
//! Format version 1 checkpoints hold little-endian float64 arrays only ([`npy_parse`],
//! [`npy_bytes`]). Format version 2 adds integer arrays ([`IntArray`]: `|u1`, `<u2`, `<u4`,
//! `<u8`, `<i8`), read and written by [`npy_parse_any`] and [`npy_bytes_int`], so integer data
//! (context keys, token ids, counts, masks) is stored exactly instead of as float64.

use crate::{bad, Array, Error, Result};

/// The integer element types a format version 2 checkpoint may hold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IntData {
    /// `|u1`: masks (0 or 1) and small codes.
    U1(Vec<u8>),
    /// `<u2`: symbols.
    U2(Vec<u16>),
    /// `<u4`: token ids and counts.
    U4(Vec<u32>),
    /// `<u8`: packed context keys.
    U8(Vec<u64>),
    /// `<i8`: signed ids (-1 for "none").
    I8(Vec<i64>),
}

impl IntData {
    /// The numpy descr of the element type.
    pub fn descr(&self) -> &'static str {
        match self {
            IntData::U1(_) => "|u1",
            IntData::U2(_) => "<u2",
            IntData::U4(_) => "<u4",
            IntData::U8(_) => "<u8",
            IntData::I8(_) => "<i8",
        }
    }
    pub fn len(&self) -> usize {
        match self {
            IntData::U1(v) => v.len(),
            IntData::U2(v) => v.len(),
            IntData::U4(v) => v.len(),
            IntData::U8(v) => v.len(),
            IntData::I8(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn width(descr: &str) -> Option<usize> {
        match descr {
            "|u1" | "<u1" => Some(1),
            "<u2" => Some(2),
            "<u4" => Some(4),
            "<u8" | "<i8" => Some(8),
            _ => None,
        }
    }
    fn from_le(descr: &str, body: &[u8]) -> IntData {
        match descr {
            "<u2" => IntData::U2(
                body.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect(),
            ),
            "<u4" => IntData::U4(
                body.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect(),
            ),
            "<u8" => IntData::U8(
                body.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| u64::from_le_bytes(*c))
                    .collect(),
            ),
            "<i8" => IntData::I8(
                body.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| i64::from_le_bytes(*c))
                    .collect(),
            ),
            _ => IntData::U1(body.to_vec()),
        }
    }
    fn le_bytes(&self, out: &mut Vec<u8>) {
        match self {
            IntData::U1(v) => out.extend_from_slice(v),
            IntData::U2(v) => v
                .iter()
                .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
            IntData::U4(v) => v
                .iter()
                .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
            IntData::U8(v) => v
                .iter()
                .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
            IntData::I8(v) => v
                .iter()
                .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        }
    }
}

/// A dense integer array in C order (format version 2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntArray {
    pub shape: Vec<usize>,
    pub data: IntData,
}

impl IntArray {
    pub fn new(shape: Vec<usize>, data: IntData) -> Self {
        assert_eq!(
            shape.iter().product::<usize>(),
            data.len(),
            "shape does not match data"
        );
        IntArray { shape, data }
    }
    /// A 1-d array.
    pub fn vector(data: IntData) -> Self {
        IntArray {
            shape: vec![data.len()],
            data,
        }
    }
    pub fn rows(&self) -> usize {
        self.shape.first().copied().unwrap_or(1)
    }
}

/// A parsed .npy array of any supported element type.
#[derive(Clone, Debug, PartialEq)]
pub enum NpyArray {
    F8(Array),
    Int(IntArray),
}

/// Parse a .npy file holding a little-endian float64 C-order array.
pub fn npy_parse(bytes: &[u8]) -> Result<Array> {
    match npy_parse_any(bytes)? {
        NpyArray::F8(a) => Ok(a),
        NpyArray::Int(a) => bad(format!(".npy dtype '{}' (only '<f8')", a.data.descr())),
    }
}

/// Parse a .npy file holding a C-order array of float64 or a supported integer type.
pub fn npy_parse_any(bytes: &[u8]) -> Result<NpyArray> {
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
    let descr_field = field("descr")?;
    let descr = descr_field
        .strip_prefix('\'')
        .and_then(|d| d.split('\'').next())
        .unwrap_or("");
    let float = descr == "<f8" || descr == "float64";
    let width = if float {
        8
    } else {
        IntData::width(descr).ok_or(Error::Format(format!(
            ".npy dtype {} (only '<f8', '|u1', '<u2', '<u4', '<u8', '<i8')",
            &descr_field[..descr_field.find(',').unwrap_or(descr_field.len())]
        )))?
    };
    if !field("fortran_order")?.starts_with("False") {
        return bad(".npy array is Fortran-ordered");
    }
    let sh = field("shape")?;
    let (inside, _) = sh
        .strip_prefix('(')
        .and_then(|s| s.split_once(')'))
        .ok_or(Error::Format(".npy shape".into()))?;
    let shape: Vec<usize> = inside
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse()
                .map_err(|_| Error::Format(format!(".npy shape {s:?}")))
        })
        .collect::<Result<_>>()?;
    let need = shape
        .iter()
        .try_fold(width, |acc, &s| acc.checked_mul(s))
        .ok_or(Error::Format(format!(".npy shape {shape:?} overflows")))?;
    let body = &bytes[start + hlen..];
    if body.len() != need {
        return bad(format!(
            ".npy body holds {} bytes, shape needs {need}",
            body.len()
        ));
    }
    if float {
        let (chunks, _) = body.as_chunks::<8>();
        let data = chunks.iter().map(|c| f64::from_le_bytes(*c)).collect();
        return Ok(NpyArray::F8(Array { shape, data }));
    }
    Ok(NpyArray::Int(IntArray {
        shape,
        data: IntData::from_le(descr, body),
    }))
}

fn header(descr: &str, shape: &[usize]) -> Vec<u8> {
    let shape = match shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", shape[0]),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let mut h = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    let pad = 64 - (10 + h.len() + 1) % 64;
    h.push_str(&" ".repeat(pad % 64));
    h.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&(h.len() as u16).to_le_bytes());
    out.extend_from_slice(h.as_bytes());
    out
}

/// Serialise as a version 1.0 .npy (what `np.save` writes for small headers).
pub fn npy_bytes(a: &Array) -> Vec<u8> {
    let mut out = header("<f8", &a.shape);
    for x in &a.data {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// Serialise an integer array as a version 1.0 .npy (as `np.save` writes it).
pub fn npy_bytes_int(a: &IntArray) -> Vec<u8> {
    let mut out = header(a.data.descr(), &a.shape);
    a.data.le_bytes(&mut out);
    out
}
