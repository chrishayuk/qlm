//! One spelling of a JSON value, for content that is named by its digest: Python's
//! `json.dumps(o, sort_keys=True, separators=(",", ":"))`.
use serde_json::Value;
use std::collections::BTreeMap;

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
/// Floats are not supported in hashed content (their text form is not portable); what is
/// named by it holds only strings, integers, booleans, null, lists and objects.
pub fn canonical(v: &Value) -> Result<String, String> {
    fn go(v: &Value, out: &mut String) -> Result<(), String> {
        match v {
            Value::Null => out.push_str("null"),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Number(n) => {
                if n.is_f64() {
                    return Err("canonical JSON holds no real numbers".into());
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

/// The SHA-256 of some bytes, in lowercase hexadecimal digits.
pub fn sha256_hex(bytes: &[u8]) -> String {
    crate::saved::name_of(&crate::saved::digest_of(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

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
