//! `config.segmentation` (version 1): how text is cut into tokens, as checkpoint data ([`Segmentation`]).
//!
//! ```text
//! {"version": 1, "name": "text/2", "fold": "declared", "fold_map": [[65, [97]], [304, [105, 775]], ...],
//!  "letters": "declared", "letter_ranges": [[65, 90], [97, 122], ...], "digit_zeros": [48, 1632, 2406],
//!  "marks": [[768, 879], ...], "joiners": [8204, 8205], "unicode": "15.0.0"}
//! ```
//! Code points throughout. The section's writer computes the declared lists from its own Unicode tables; the engine
//! consults none for them ([`qlm_format::text`]). `unicode` is the writer's Unicode version, provenance only.
//! `fold` is `none`, `std_lower` (text/1's) or `declared` (with `fold_map`); `letters` is `ascii_lower` (text/1's) or
//! `declared` (with `letter_ranges`). A checkpoint without the section is segmented as [`TEXT_1`]
//! ([`qlm_format::text::text_1`]); the name [`TEXT_1`] is reserved for that value.

use super::fields::{bad, Sec};
use qlm_format::text::{Fold, Letters, Segmentation};
use qlm_format::Result;
use serde_json::{json, Value};

pub(super) const NAME: &str = "segmentation";

/// The name of ts_prep's segmentation, the one every checkpoint without the section reads.
pub const TEXT_1: &str = "text/1";
/// The longest segmentation name.
pub const MAX_NAME_CHARS: usize = 64;

/// The values of `fold`.
pub const FOLD_NONE: &str = "none";
pub const FOLD_STD_LOWER: &str = "std_lower";
/// The value of `fold` and `letters` whose list is given (`fold_map`, `letter_ranges`).
pub const DECLARED: &str = "declared";
/// The value of `letters` for ASCII a-z.
pub const LETTERS_ASCII_LOWER: &str = "ascii_lower";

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

const FIELDS: [&str; 10] = [
    "version",
    "name",
    "fold",
    "fold_map",
    "letters",
    "letter_ranges",
    "digit_zeros",
    "marks",
    "joiners",
    "unicode",
];

fn cp(c: &char) -> u32 {
    *c as u32
}

fn ranges_json(r: &[(char, char)]) -> Value {
    json!(r
        .iter()
        .map(|(lo, hi)| [cp(lo), cp(hi)])
        .collect::<Vec<_>>())
}

/// The section's JSON.
pub fn to_section(s: &SegmentationSection) -> Value {
    let g = &s.segmentation;
    let mut v = json!({"version": 1, "name": s.name,
        "digit_zeros": g.digit_zeros.iter().map(cp).collect::<Vec<_>>(),
        "marks": ranges_json(&g.marks), "joiners": g.joiners.iter().map(cp).collect::<Vec<_>>()});
    v["fold"] = match &g.fold {
        Fold::None => json!(FOLD_NONE),
        Fold::StdLower => json!(FOLD_STD_LOWER),
        Fold::Declared(map) => {
            let m: Vec<Value> = (map.iter())
                .map(|(k, t)| json!([cp(k), t.chars().map(|c| cp(&c)).collect::<Vec<_>>()]))
                .collect();
            v["fold_map"] = json!(m);
            json!(DECLARED)
        }
    };
    v["letters"] = match &g.letters {
        Letters::AsciiLower => json!(LETTERS_ASCII_LOWER),
        Letters::Declared(r) => {
            v["letter_ranges"] = ranges_json(r);
            json!(DECLARED)
        }
    };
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

/// A fold map: `[[from, [to, ...]], ...]`.
fn fold_map(s: &Sec) -> Result<Vec<(char, String)>> {
    let Some(list) = s.get("fold_map")?.as_array() else {
        return bad(format!(
            "{}: fold_map is a list of [code point, [code points]]",
            s.name
        ));
    };
    let entry = |e: &Value| match e.as_array().map(Vec::as_slice) {
        Some([from, to]) => {
            let to: Option<String> = to.as_array()?.iter().map(code_point).collect();
            Some((code_point(from)?, to?))
        }
        _ => None,
    };
    match list.iter().map(entry).collect::<Option<Vec<_>>>() {
        Some(m) => Ok(m),
        None => bad(format!(
            "{}: an entry of fold_map is not [code point, [code points]]",
            s.name
        )),
    }
}

/// The declared list `key` is given exactly when `kind` is [`DECLARED`].
fn list_iff_declared(s: &Sec, field: &str, kind: &str, key: &str) -> Result<()> {
    match (kind == DECLARED, s.opt(key).is_some()) {
        (true, false) => bad(format!("{}: {field} {DECLARED} needs {key}", s.name)),
        (false, true) => bad(format!(
            "{}: {key} is given only with {field} {DECLARED}",
            s.name
        )),
        _ => Ok(()),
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
    let mut legacy = segmentation.clone();
    legacy.unicode = None;
    if name == TEXT_1 && legacy != qlm_format::text::text_1() {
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
    let fold_kind = s.text("fold")?;
    if ![FOLD_NONE, FOLD_STD_LOWER, DECLARED].contains(&fold_kind) {
        return bad(format!("{}: unknown fold {fold_kind:?}", s.name));
    }
    list_iff_declared(&s, "fold", fold_kind, "fold_map")?;
    let fold = match fold_kind {
        FOLD_NONE => Fold::None,
        FOLD_STD_LOWER => Fold::StdLower,
        _ => Fold::Declared(fold_map(&s)?),
    };
    let letters_kind = s.text("letters")?;
    if ![LETTERS_ASCII_LOWER, DECLARED].contains(&letters_kind) {
        return bad(format!("{}: unknown letters {letters_kind:?}", s.name));
    }
    list_iff_declared(&s, "letters", letters_kind, "letter_ranges")?;
    let letters = match letters_kind {
        LETTERS_ASCII_LOWER => Letters::AsciiLower,
        _ => Letters::Declared(ranges(&s, "letter_ranges")?),
    };
    let unicode = match s.opt("unicode") {
        None => None,
        Some(u) => Some(u.as_str().map(str::to_string).ok_or_else(|| {
            qlm_format::Error::Format(format!("{}: unicode is a version string", s.name))
        })?),
    };
    let segmentation = Segmentation {
        fold,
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

    fn text_2() -> SegmentationSection {
        SegmentationSection {
            name: "text/2".into(),
            segmentation: Segmentation {
                fold: Fold::Declared(vec![('A', "a".into()), ('\u{130}', "i\u{307}".into())]),
                letters: Letters::Declared(vec![('a', 'z'), ('\u{e0}', '\u{ff}')]),
                digit_zeros: vec!['0', '\u{660}'],
                marks: vec![('\u{300}', '\u{36f}')],
                joiners: vec!['\u{200c}', '\u{200d}'],
                unicode: Some("15.0.0".into()),
            },
        }
    }

    #[test]
    fn round_trips() {
        let mut none = text_2();
        none.segmentation.fold = Fold::None;
        for s in [SegmentationSection::text_1(), text_2(), none] {
            assert_eq!(from_section(&to_section(&s)).unwrap(), s);
        }
        let t1 = to_section(&SegmentationSection::text_1());
        assert!(
            t1.get("unicode").is_none()
                && t1.get("fold_map").is_none()
                && t1.get("letter_ranges").is_none()
        );
    }

    #[test]
    fn refuses_what_it_cannot_read() {
        let with = |k: &str, x: Value| {
            let mut v = to_section(&text_2());
            v[k] = x;
            from_section(&v).unwrap_err().to_string()
        };
        assert!(with("letters", json!("klingon")).contains("unknown letters"));
        assert!(with("letters", json!(LETTERS_ASCII_LOWER))
            .contains("letter_ranges is given only with"));
        assert!(with("fold", json!("upper")).contains("unknown fold"));
        assert!(with("fold", json!(FOLD_NONE)).contains("fold_map is given only with"));
        assert!(with("fold_map", json!([[65]])).contains("not [code point, [code points]]"));
        assert!(with("fold_map", json!([[65, []]])).contains("has 0 characters"));
        assert!(
            with("fold_map", json!([[66, [98]], [65, [97]]])).contains("fold entries at U+0041")
        );
        assert!(with("letter_ranges", json!([[98, 97]])).contains("letter ranges at U+0062"));
        assert!(with("digit_zeros", json!(48)).contains("list of code points"));
        assert!(with("digit_zeros", json!([0xD800])).contains("not a code point"));
        assert!(with("digit_zeros", json!([-1])).contains("not a code point"));
        assert!(with("digit_zeros", json!([97])).contains("not ten numeric code points"));
        assert!(with("marks", json!([768])).contains("[lo, hi] pair"));
        assert!(with("marks", json!([[769, 768]])).contains("mark ranges at U+0301"));
        assert!(with("joiners", json!([8205, 8204])).contains("joiners at U+200C"));
        assert!(with("unicode", json!(15)).contains("version string"));
        assert!(with("version", json!(2)).contains("version"));
        assert!(with("name", json!("")).contains("printable ASCII"));
        assert!(with("name", json!("text 2")).contains("printable ASCII"));
        assert!(with("name", json!("x".repeat(MAX_NAME_CHARS + 1))).contains("printable ASCII"));
        assert!(with("name", json!(TEXT_1)).contains("reserved"));
        let mut v = to_section(&text_2());
        v.as_object_mut().unwrap().remove("fold_map");
        assert!(from_section(&v)
            .unwrap_err()
            .to_string()
            .contains("needs fold_map"));
        let mut v = to_section(&text_2());
        v["extra"] = json!(1);
        assert!(from_section(&v).is_err());
    }

    /// The recorded Unicode version is provenance: any value loads, text/1 included.
    #[test]
    fn the_recorded_version_is_provenance() {
        for s in [SegmentationSection::text_1(), text_2()] {
            let mut v = to_section(&s);
            v["unicode"] = json!("1.0.0");
            assert_eq!(
                from_section(&v).unwrap().segmentation.unicode.as_deref(),
                Some("1.0.0")
            );
        }
    }
}
