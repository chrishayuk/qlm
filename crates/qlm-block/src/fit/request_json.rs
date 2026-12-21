//! Reading a declared request. A real is the value its digits name, correctly rounded.
//!
//! `serde_json`'s default reader multiplies or divides a truncated significand by a power of ten, so a real can be one
//! unit in the last place away from its digits: `1e-30` becomes 9.999999999999999e-31, and a fit would compute with,
//! and record, a setting that nobody declared. The crate's `float_roundtrip` feature corrects every reader of the
//! workspace at once, frozen data included, so requests are read here instead. Every request type goes through
//! [`read`].
use serde::de::{DeserializeOwned, Error as _};
use serde_json::value::RawValue;
use serde_json::{Error, Map, Number, Value};
use std::collections::BTreeMap;

/// The request in `bytes`, with every real exact.
pub fn read<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, Error> {
    // the ordinary reader refuses first: it sees repeated fields and names the line of an error
    serde_json::from_slice::<T>(bytes)?;
    serde_json::from_value(exact(serde_json::from_slice(bytes)?)?)
}

fn exact(raw: &RawValue) -> Result<Value, Error> {
    let text = raw.get();
    Ok(match text.as_bytes().first() {
        Some(b'{') => {
            let fields: BTreeMap<String, &RawValue> = serde_json::from_str(text)?;
            let fields = fields.into_iter().map(|(k, v)| Ok((k, exact(v)?)));
            Value::Object(fields.collect::<Result<Map<_, _>, Error>>()?)
        }
        Some(b'[') => {
            let items: Vec<&RawValue> = serde_json::from_str(text)?;
            Value::Array(items.into_iter().map(exact).collect::<Result<_, _>>()?)
        }
        Some(b'-' | b'0'..=b'9') if text.contains(['.', 'e', 'E']) => {
            let real = text.parse().ok().and_then(Number::from_f64);
            Value::Number(
                real.ok_or_else(|| Error::custom(format!("{text} is not a finite real")))?,
            )
        }
        _ => serde_json::from_str(text)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq, serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Nested {
        reals: Vec<f64>,
        count: usize,
        other: Value,
    }

    fn nested(reals: &str) -> String {
        format!(
            r#"{{"reals": [{reals}], "count": 7, "other": {{"deep": [{reals}], "n": null, "s": "1e-30\n"}}}}"#
        )
    }

    /// Each literal is one the default reader misses, except the last three.
    #[test]
    fn every_real_is_the_one_its_digits_name() {
        let literals = [
            "1e-30",
            "0.18114780545376238",
            "-3.0841736737632726",
            "0.1234567890123456789012345",
            "2.22e-9",
            "0.75",
            "-0.0",
        ];
        let text = nested(&literals.join(", "));
        let got: Nested = read(text.as_bytes()).unwrap();
        for (i, literal) in literals.iter().enumerate() {
            let want: f64 = literal.parse().unwrap();
            assert_eq!(got.reals[i].to_bits(), want.to_bits(), "{literal}");
            let deep = got.other["deep"][i].as_f64().unwrap();
            assert_eq!(deep.to_bits(), want.to_bits(), "{literal}");
        }
        assert_eq!((got.count, &got.other["n"]), (7, &Value::Null));
        assert_eq!(got.other["s"], "1e-30\n");
        // the reason this module exists: delete it when the default reader is exact
        assert_ne!(serde_json::from_str::<f64>("1e-30").unwrap(), 1e-30);
    }

    #[test]
    fn a_malformed_request_is_refused() {
        for bad in [
            r#"{"reals": [], "count": 1, "count": 2, "other": 0}"#,
            r#"{"reals": [], "count": 1, "other": 0, "extra": 0}"#,
            r#"{"reals": [], "count": 1.5, "other": 0}"#,
            r#"{"reals": [1e999], "count": 1, "other": 0}"#,
            r#"{"reals": [], "count": 1, "other": 0} 1"#,
            "",
        ] {
            assert!(read::<Nested>(bad.as_bytes()).is_err(), "{bad}");
        }
    }
}
