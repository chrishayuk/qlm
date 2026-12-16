//! **Text**: one tokenizer for the CLI and the Python bindings, segmenting by a checkpoint's declared classes
//! ([`Segmentation`], checkpoint data). [`text_1`] is the segmentation the training data was prepared with
//! (`q-lm/tools/ts_prep.py`), the value every checkpoint without a text section reads.

/// Which characters are letters (after case folding).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Letters {
    /// ASCII a-z (ts_prep).
    AsciiLower,
    /// The Unicode property Alphabetic, as the engine's Unicode version defines it ([`Segmentation::unicode`] records
    /// the version a checkpoint was segmented under).
    Alphabetic,
}

impl Letters {
    /// The name a text section writes.
    pub fn name(&self) -> &'static str {
        match self {
            Letters::AsciiLower => "ascii_lower",
            Letters::Alphabetic => "alphabetic",
        }
    }
    /// The class named `name`.
    pub fn from_name(name: &str) -> Option<Letters> {
        [Letters::AsciiLower, Letters::Alphabetic]
            .into_iter()
            .find(|l| l.name() == name)
    }
}

/// The literal ts_prep writes for an out-of-vocabulary word; it stays one token, so prepared text round-trips.
pub const UNK_LITERAL: &str = "<unk>";
/// A digit block: ten consecutive code points, its zero first (as every Unicode Nd block is laid out).
pub const DIGIT_BLOCK: u32 = 10;
/// The most digit blocks a segmentation declares (Unicode has under a hundred Nd blocks).
pub const MAX_DIGIT_BLOCKS: usize = 256;

/// How text is cut into tokens: lowercase if `fold_case` (Unicode `to_lowercase`), then runs of letters, runs of
/// digits of one block, and every other non-space character alone. The classes are data: the digits are the blocks
/// starting at `digit_zeros` (no digit table is compiled in), the letters a named class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segmentation {
    pub fold_case: bool,
    pub letters: Letters,
    /// The zero of each digit block, ascending; digits of different blocks are different runs.
    pub digit_zeros: Vec<char>,
    /// The Unicode version the classes were written under (`"15.1.0"`), when they depend on it.
    pub unicode: Option<String>,
}

/// The engine's Unicode version, as a text section records it.
pub fn unicode_version() -> String {
    let (a, b, c) = char::UNICODE_VERSION;
    format!("{a}.{b}.{c}")
}

/// ts_prep's segmentation (`text/1`): lowercase; [a-z]+ | [0-9]+ | one other non-space character.
pub fn text_1() -> Segmentation {
    Segmentation {
        fold_case: true,
        letters: Letters::AsciiLower,
        digit_zeros: vec!['0'],
        unicode: None,
    }
}

impl Segmentation {
    /// The declared classes are well formed: digit blocks ascending, not overlapping, within the code space; a class
    /// that depends on the Unicode version records one, and it is the engine's (a typed refusal otherwise: the same
    /// text could be cut differently).
    pub fn check(&self) -> Result<(), String> {
        if self.digit_zeros.len() > MAX_DIGIT_BLOCKS {
            return Err(format!(
                "{} digit blocks, at most {MAX_DIGIT_BLOCKS}",
                self.digit_zeros.len()
            ));
        }
        for w in self.digit_zeros.windows(2) {
            if (w[1] as u32) < w[0] as u32 + DIGIT_BLOCK {
                return Err(format!(
                    "digit blocks at U+{:04X} and U+{:04X} are not ascending and apart",
                    w[0] as u32, w[1] as u32
                ));
            }
        }
        if let Some(z) = (self.digit_zeros.iter())
            .find(|&&z| char::from_u32(z as u32 + DIGIT_BLOCK - 1).is_none())
        {
            return Err(format!(
                "the digit block at U+{:04X} leaves the code space",
                *z as u32
            ));
        }
        let needs_version =
            self.letters == Letters::Alphabetic || (self.fold_case && self.unicode.is_some());
        match (&self.unicode, needs_version) {
            (None, true) => {
                Err("Unicode letters without the Unicode version they were written under".into())
            }
            (Some(v), _) if *v != unicode_version() => Err(format!(
                "segmented under Unicode {v}; this engine has Unicode {}",
                unicode_version()
            )),
            _ => Ok(()),
        }
    }

    /// The class of `c` (after folding): 1 a letter, 2 + i a digit of block i, 0 anything else.
    fn class(&self, c: char) -> usize {
        let letter = match self.letters {
            Letters::AsciiLower => c.is_ascii_lowercase(),
            Letters::Alphabetic => c.is_alphabetic(),
        };
        if letter {
            return 1;
        }
        let u = c as u32;
        // blocks are ascending: the last zero at or below c
        let i = self.digit_zeros.partition_point(|&z| z as u32 <= u);
        match i.checked_sub(1) {
            Some(i) if u < self.digit_zeros[i] as u32 + DIGIT_BLOCK => 2 + i,
            _ => 0,
        }
    }
}

/// ts_prep's tokens of `text` ([`text_1`]).
pub fn tokenize(text: &str) -> Vec<String> {
    tokenize_with(&text_1(), text)
}

/// The tokens of `text` under `seg`. The literal [`UNK_LITERAL`] (in any case) stays one token.
pub fn tokenize_with(seg: &Segmentation, text: &str) -> Vec<String> {
    let folded;
    let text = match seg.fold_case {
        true => {
            folded = text.to_lowercase();
            folded.as_str()
        }
        false => text,
    };
    let mut out = Vec::new();
    for (i, part) in text.split(UNK_LITERAL).enumerate() {
        if i > 0 {
            out.push(UNK_LITERAL.to_string());
        }
        plain(seg, part, &mut out);
    }
    out
}

fn plain(seg: &Segmentation, text: &str, out: &mut Vec<String>) {
    let mut cur = String::new();
    let mut kind = 0;
    for c in text.chars() {
        let k = seg.class(c);
        if k != 0 && k == kind {
            cur.push(c);
            continue;
        }
        if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
        kind = k;
        if k != 0 {
            cur.push(c);
        } else if !c.is_whitespace() {
            out.push(c.to_string());
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Unicode segmentation over ASCII, Arabic-Indic (U+0660) and Devanagari (U+0966) digits.
    fn text_2() -> Segmentation {
        Segmentation {
            fold_case: true,
            letters: Letters::Alphabetic,
            digit_zeros: vec!['0', '\u{660}', '\u{966}'],
            unicode: Some(unicode_version()),
        }
    }

    #[test]
    fn tokenizes_like_ts_prep() {
        assert_eq!(
            tokenize("Lily's dog ran 22 miles!\"Wow\""),
            vec!["lily", "'", "s", "dog", "ran", "22", "miles", "!", "\"", "wow", "\""]
        );
        assert_eq!(tokenize("  a  b12c "), vec!["a", "b", "12", "c"]);
        assert!(tokenize("   ").is_empty());
        assert_eq!(
            tokenize("the <unk> ran.<UNK>"),
            vec!["the", "<unk>", "ran", ".", "<unk>"]
        );
        // ts_prep cuts a non-ASCII letter out of its word
        assert_eq!(tokenize("Café"), vec!["caf", "é"]);
    }

    /// ASCII text is cut identically under text/1 and a Unicode segmentation (every printable ASCII character, in
    /// many arrangements).
    #[test]
    fn ascii_tokenizes_identically_under_both() {
        let chars: Vec<char> = (0x20u8..0x7f).map(char::from).chain(['\n', '\t']).collect();
        let mut seed = 0x9e3779b97f4a7c15u64;
        for len in 0..400 {
            let s: String = (0..len % 60)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    chars[(seed % chars.len() as u64) as usize]
                })
                .collect();
            assert_eq!(tokenize(&s), tokenize_with(&text_2(), &s), "{s:?}");
        }
    }

    /// Pinned letters and their folding: é, ж and ß are letters of their words; capitals fold.
    #[test]
    fn unicode_letters_stay_in_their_words() {
        let t = |s| tokenize_with(&text_2(), s);
        assert_eq!(t("Café"), vec!["café"]);
        assert_eq!(t("ЖУК жук"), vec!["жук", "жук"]);
        assert_eq!(t("Straße"), vec!["straße"]);
        assert_eq!(t("ÉCOLE"), vec!["école"]);
        assert_eq!(t("naïve-ish!"), vec!["naïve", "-", "ish", "!"]);
    }

    /// Digits are runs within one declared block: another script's digits are another run; undeclared digits are
    /// other characters.
    #[test]
    fn digits_are_runs_of_one_block() {
        let t = |s| tokenize_with(&text_2(), s);
        assert_eq!(t("\u{661}\u{662}3"), vec!["\u{661}\u{662}", "3"]);
        assert_eq!(t("\u{967}\u{968}"), vec!["\u{967}\u{968}"]);
        // Bengali (U+09E6) is not declared: each digit is an other character
        assert_eq!(t("\u{9e7}\u{9e8}"), vec!["\u{9e7}", "\u{9e8}"]);
    }

    #[test]
    fn a_malformed_segmentation_is_refused() {
        assert!(text_1().check().is_ok() && text_2().check().is_ok());
        let mut s = text_2();
        s.unicode = None;
        assert!(s
            .check()
            .unwrap_err()
            .contains("without the Unicode version"));
        s.unicode = Some("1.0.0".into());
        assert!(s
            .check()
            .unwrap_err()
            .contains("segmented under Unicode 1.0.0"));
        let mut s = text_2();
        s.digit_zeros = vec!['5', '0'];
        assert!(s.check().unwrap_err().contains("ascending"));
        s.digit_zeros = vec!['0', '5'];
        assert!(s.check().unwrap_err().contains("ascending and apart"));
        s.digit_zeros = vec!['\u{10FFF9}'];
        assert!(s.check().unwrap_err().contains("code space"));
        s.digit_zeros = vec!['0'; MAX_DIGIT_BLOCKS + 1];
        assert!(s.check().unwrap_err().contains("at most"));
    }

    #[test]
    fn letters_have_names() {
        for l in [Letters::AsciiLower, Letters::Alphabetic] {
            assert_eq!(Letters::from_name(l.name()), Some(l));
        }
        assert_eq!(Letters::from_name("klingon"), None);
    }
}
