//! `.npy` files (versions 1.0 to 3.0; little-endian float64, C order only).

use crate::{bad, Array, Error, Result};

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
    let need = shape
        .iter()
        .try_fold(8usize, |acc, &s| acc.checked_mul(s))
        .ok_or(Error::Format(format!(".npy shape {shape:?} overflows")))?;
    let body = &bytes[start + hlen..];
    if body.len() != need {
        return bad(format!(
            ".npy body holds {} bytes, shape needs {need}",
            body.len()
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
