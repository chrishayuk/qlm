//! `config.segmentation` (version 1): how text is cut into tokens, as checkpoint data ([`Segmentation`]).
//!
//! ```text
//! {"version": 1, "name": "text/2", "fold_case": true, "letters": "alphabetic",
//!  "digit_zeros": [48, 1632, 2406], "unicode": "16.0.0"}
//! ```
//! `digit_zeros` are code points (each the zero of a ten-digit block); the section's writer computes them (from its
//! own Unicode tables), so no digit table is compiled into the engine. `unicode` is the Unicode version the classes
//! were written under: required when they depend on it, and refused when it is not the engine's. A checkpoint without
//! the section is segmented as [`TEXT_1`] ([`qlm_format::text::text_1`]).

use super::fields::{bad, Sec};
use qlm_format::text::{Letters, Segmentation};
use qlm_format::Result;
use serde_json::{json, Value};

pub(super) const NAME: &str = "segmentation";

/// The name of ts_prep's segmentation, the one every checkpoint without the section reads.
pub const TEXT_1: &str = "text/1";

/// A segmentation and its name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentationSection {
    pub name: String,
    pub segmentation: Segmentation,
}

impl SegmentationSection {
    /// [`TEXT_1`]: the value a checkpoint without the section reads.
    pub fn text_1() -> Self {
        SegmentationSection {
            name: TEXT_1.to_string(),
            segmentation: qlm_format::text::text_1(),
        }
    }
}

const FIELDS: [&str; 6] = [
    "version",
    "name",
    "fold_case",
    "letters",
    "digit_zeros",
    "unicode",
];

/// The section's JSON.
pub fn to_section(s: &SegmentationSection) -> Value {
    let g = &s.segmentation;
    let zeros: Vec<u32> = g.digit_zeros.iter().map(|&c| c as u32).collect();
    let mut v = json!({"version": 1, "name": s.name, "fold_case": g.fold_case, "letters": g.letters.name(),
        "digit_zeros": zeros});
    if let Some(u) = &g.unicode {
        v["unicode"] = json!(u);
    }
    v
}

/// The section's segmentation, checked ([`Segmentation::check`]).
pub fn from_section(v: &Value) -> Result<SegmentationSection> {
    let s = Sec::versioned(&format!("config.{NAME}"), v, &FIELDS)?;
    let letters = s.text("letters")?;
    let Some(letters) = Letters::from_name(letters) else {
        return bad(format!("{}: unknown letters {letters:?}", s.name));
    };
    let Some(zeros) = s.get("digit_zeros")?.as_array() else {
        return bad(format!("{}: digit_zeros is a list of code points", s.name));
    };
    let digit_zeros = (zeros.iter())
        .map(|z| {
            z.as_u64()
                .and_then(|u| u32::try_from(u).ok())
                .and_then(char::from_u32)
        })
        .collect::<Option<Vec<char>>>();
    let Some(digit_zeros) = digit_zeros else {
        return bad(format!("{}: a digit zero is not a code point", s.name));
    };
    let unicode = match s.opt("unicode") {
        None => None,
        Some(u) => Some(u.as_str().map(str::to_string).ok_or_else(|| {
            qlm_format::Error::Format(format!("{}: unicode is a version string", s.name))
        })?),
    };
    let segmentation = Segmentation {
        fold_case: s.flag("fold_case")?,
        letters,
        digit_zeros,
        unicode,
    };
    if let Err(e) = segmentation.check() {
        return bad(format!("{}: {e}", s.name));
    }
    Ok(SegmentationSection {
        name: s.text("name")?.to_string(),
        segmentation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlm_format::text::unicode_version;

    fn text_2() -> SegmentationSection {
        SegmentationSection {
            name: "text/2".into(),
            segmentation: Segmentation {
                fold_case: true,
                letters: Letters::Alphabetic,
                digit_zeros: vec!['0', '\u{660}'],
                unicode: Some(unicode_version()),
            },
        }
    }

    #[test]
    fn round_trips() {
        for s in [SegmentationSection::text_1(), text_2()] {
            assert_eq!(from_section(&to_section(&s)).unwrap(), s);
        }
        assert!(to_section(&SegmentationSection::text_1())
            .get("unicode")
            .is_none());
    }

    #[test]
    fn refuses_what_it_cannot_read() {
        let with = |k: &str, x: Value| {
            let mut v = to_section(&text_2());
            v[k] = x;
            from_section(&v).unwrap_err().to_string()
        };
        assert!(with("letters", json!("klingon")).contains("unknown letters"));
        assert!(with("digit_zeros", json!(48)).contains("list of code points"));
        assert!(with("digit_zeros", json!([0xD800])).contains("not a code point"));
        assert!(with("digit_zeros", json!([-1])).contains("not a code point"));
        assert!(with("unicode", json!(15)).contains("version string"));
        assert!(with("unicode", json!("1.0.0")).contains("segmented under Unicode 1.0.0"));
        assert!(with("version", json!(2)).contains("version"));
        let mut v = to_section(&text_2());
        v.as_object_mut().unwrap().remove("unicode");
        assert!(from_section(&v)
            .unwrap_err()
            .to_string()
            .contains("without the Unicode version"));
        v["extra"] = json!(1);
        assert!(from_section(&v).is_err());
    }
}
