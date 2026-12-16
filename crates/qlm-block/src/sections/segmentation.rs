//! `config.segmentation` (version 1): how text is cut into tokens, as checkpoint data ([`Segmentation`]).
//!
//! ```text
//! {"version": 1, "name": "text/2", "fold_case": true, "letters": "alphabetic",
//!  "digit_zeros": [48, 1632, 2406], "marks": [[768, 879], [2304, 2307]], "joiners": [8204, 8205],
//!  "unicode": "16.0.0"}
//! ```
//! Code points throughout. The section's writer computes `digit_zeros` (each the zero of a ten-digit Nd block),
//! `marks` (inclusive ranges of combining marks, category M*) and `joiners` (e.g. ZWNJ, ZWJ) from its own Unicode
//! tables, so no such table is compiled into the engine. `unicode` is the Unicode version the classes were written
//! under: required, and checked against the engine's, only when a class consults std's tables
//! ([`Segmentation::consults_std_tables`]). A checkpoint without the section is segmented as [`TEXT_1`]
//! ([`qlm_format::text::text_1`]); the name [`TEXT_1`] is reserved for that value.

use super::fields::{bad, Sec};
use qlm_format::text::{Letters, Segmentation};
use qlm_format::Result;
use serde_json::{json, Value};

pub(super) const NAME: &str = "segmentation";

/// The name of ts_prep's segmentation, the one every checkpoint without the section reads.
pub const TEXT_1: &str = "text/1";
/// The longest segmentation name.
pub const MAX_NAME_CHARS: usize = 64;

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

const FIELDS: [&str; 8] = [
    "version",
    "name",
    "fold_case",
    "letters",
    "digit_zeros",
    "marks",
    "joiners",
    "unicode",
];

/// The section's JSON.
pub fn to_section(s: &SegmentationSection) -> Value {
    let g = &s.segmentation;
    let cp = |c: &char| *c as u32;
    let zeros: Vec<u32> = g.digit_zeros.iter().map(cp).collect();
    let marks: Vec<[u32; 2]> = g.marks.iter().map(|(lo, hi)| [cp(lo), cp(hi)]).collect();
    let joiners: Vec<u32> = g.joiners.iter().map(cp).collect();
    let mut v = json!({"version": 1, "name": s.name, "fold_case": g.fold_case, "letters": g.letters.name(),
        "digit_zeros": zeros, "marks": marks, "joiners": joiners});
    if let Some(u) = &g.unicode {
        v["unicode"] = json!(u);
    }
    v
}

/// A code point, or None.
fn code_point(v: &Value) -> Option<char> {
    v.as_u64()
        .and_then(|u| u32::try_from(u).ok())
        .and_then(char::from_u32)
}

/// A list of code points.
fn code_points(s: &Sec, key: &str) -> Result<Vec<char>> {
    let Some(list) = s.get(key)?.as_array() else {
        return bad(format!("{}: {key} is a list of code points", s.name));
    };
    match list.iter().map(code_point).collect::<Option<Vec<char>>>() {
        Some(c) => Ok(c),
        None => bad(format!("{}: an entry of {key} is not a code point", s.name)),
    }
}

/// A list of inclusive code-point ranges, each `[lo, hi]`.
fn ranges(s: &Sec, key: &str) -> Result<Vec<(char, char)>> {
    let Some(list) = s.get(key)?.as_array() else {
        return bad(format!(
            "{}: {key} is a list of [lo, hi] code points",
            s.name
        ));
    };
    let pair = |r: &Value| match r.as_array().map(Vec::as_slice) {
        Some([lo, hi]) => Some((code_point(lo)?, code_point(hi)?)),
        _ => None,
    };
    match list.iter().map(pair).collect::<Option<Vec<_>>>() {
        Some(r) => Ok(r),
        None => bad(format!(
            "{}: an entry of {key} is not a [lo, hi] pair of code points",
            s.name
        )),
    }
}

/// A name a reader can quote: non-empty, at most [`MAX_NAME_CHARS`], printable ASCII without spaces; [`TEXT_1`] only
/// for ts_prep's segmentation.
fn check_name(s: &Sec, name: &str, segmentation: &Segmentation) -> Result<()> {
    let printable = name.chars().all(|c| c.is_ascii_graphic());
    if name.is_empty() || name.chars().count() > MAX_NAME_CHARS || !printable {
        return bad(format!(
            "{}: name {name:?} is not 1 to {MAX_NAME_CHARS} printable ASCII characters",
            s.name
        ));
    }
    if name == TEXT_1 && *segmentation != qlm_format::text::text_1() {
        return bad(format!(
            "{}: the name {TEXT_1} is reserved for ts_prep's segmentation",
            s.name
        ));
    }
    Ok(())
}

/// The section's segmentation, checked ([`Segmentation::check`]).
pub fn from_section(v: &Value) -> Result<SegmentationSection> {
    let s = Sec::versioned(&format!("config.{NAME}"), v, &FIELDS)?;
    let letters = s.text("letters")?;
    let Some(letters) = Letters::from_name(letters) else {
        return bad(format!("{}: unknown letters {letters:?}", s.name));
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
        digit_zeros: code_points(&s, "digit_zeros")?,
        marks: ranges(&s, "marks")?,
        joiners: code_points(&s, "joiners")?,
        unicode,
    };
    if let Err(e) = segmentation.check() {
        return bad(format!("{}: {e}", s.name));
    }
    let name = s.text("name")?;
    check_name(&s, name, &segmentation)?;
    Ok(SegmentationSection {
        name: name.to_string(),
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
                marks: vec![('\u{300}', '\u{36f}')],
                joiners: vec!['\u{200c}', '\u{200d}'],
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
        assert!(with("digit_zeros", json!([97])).contains("not ten numeric code points"));
        assert!(with("marks", json!([768])).contains("[lo, hi] pair"));
        assert!(with("marks", json!([[769, 768]])).contains("not ascending and disjoint"));
        assert!(with("joiners", json!([8205, 8204])).contains("not after the one before"));
        assert!(with("unicode", json!(15)).contains("version string"));
        assert!(with("unicode", json!("1.0.0")).contains("segmented under Unicode 1.0.0"));
        assert!(with("version", json!(2)).contains("version"));
        assert!(with("name", json!("")).contains("printable ASCII"));
        assert!(with("name", json!("text 2")).contains("printable ASCII"));
        assert!(with("name", json!("x".repeat(MAX_NAME_CHARS + 1))).contains("printable ASCII"));
        assert!(with("name", json!(TEXT_1)).contains("reserved"));
        let mut v = to_section(&text_2());
        v.as_object_mut().unwrap().remove("unicode");
        assert!(from_section(&v)
            .unwrap_err()
            .to_string()
            .contains("without the Unicode version"));
        v["extra"] = json!(1);
        assert!(from_section(&v).is_err());
    }

    /// A segmentation consulting no std table loads whatever Unicode version it records.
    #[test]
    fn text_1_loads_under_any_recorded_version() {
        let mut v = to_section(&SegmentationSection::text_1());
        v["name"] = json!("ascii");
        v["unicode"] = json!("1.0.0");
        assert_eq!(
            from_section(&v).unwrap().segmentation.unicode.as_deref(),
            Some("1.0.0")
        );
    }
}
