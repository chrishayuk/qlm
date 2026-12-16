//! **Text**: one tokenizer for the CLI and the Python bindings, segmenting by a checkpoint's declared classes
//! ([`Segmentation`], checkpoint data). [`text_1`] is the segmentation the training data was prepared with
//! (`q-lm/tools/ts_prep.py`), the value every checkpoint without a text section reads.
//!
//! **Case folding** (`fold_case`) is std's locale-free `str::to_lowercase`, under every segmentation (text/1
//! included, as ts_prep did): final sigma becomes ς at a word's end, `ß` is kept, `İ` becomes `i` followed by
//! U+0307. Its mapping is the engine's Unicode version's.
//!
//! **What is data:** the digit blocks, the combining marks and the joiners are declared by the section's writer from its
//! own Unicode tables, so no table of them is compiled in. Only `letters = alphabetic` consults std's Unicode tables
//! (`char::is_alphabetic`); a segmentation that does records the Unicode version it was written under, and a
//! different engine version is refused ([`SegmentationError::UnicodeVersion`]). Segmentations that consult no std
//! table (text/1) load under any version.

use std::fmt;

/// Which characters are letters (after case folding).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Letters {
    /// ASCII a-z (ts_prep).
    AsciiLower,
    /// The Unicode property Alphabetic, as the engine's Unicode version defines it (std's `char::is_alphabetic`).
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
/// The most mark ranges a segmentation declares.
pub const MAX_MARK_RANGES: usize = 4096;
/// The most joiners a segmentation declares.
pub const MAX_JOINERS: usize = 64;

/// How text is cut into tokens: lowercase if `fold_case`, then runs of letters (a declared mark or joiner continues a
/// letter run), runs of digits of one declared block, and every other non-space character alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segmentation {
    pub fold_case: bool,
    pub letters: Letters,
    /// The zero of each digit block, ascending; digits of different blocks are different runs.
    pub digit_zeros: Vec<char>,
    /// Combining marks, as inclusive code-point ranges, ascending and disjoint: a mark continues the letter run it
    /// follows (`é` written e + U+0301, a virama, a tone mark).
    pub marks: Vec<(char, char)>,
    /// Joiners (e.g. ZWJ, ZWNJ), ascending: a joiner continues the letter run it follows.
    pub joiners: Vec<char>,
    /// The Unicode version the classes were written under (`"15.1.0"`), when they consult std's tables.
    pub unicode: Option<String>,
}

/// Why a segmentation is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SegmentationError {
    TooManyDigitBlocks {
        n: usize,
    },
    /// Digit blocks not ascending and ten apart.
    DigitBlockOrder {
        zero: char,
        next: char,
    },
    /// A digit block running past the code space.
    DigitBlockOutsideCodeSpace {
        zero: char,
    },
    /// A declared block whose ten code points are not all numeric.
    NotADigitBlock {
        zero: char,
    },
    TooManyMarkRanges {
        n: usize,
    },
    /// Mark ranges not ascending, disjoint and each `lo <= hi`.
    MarkRangeOrder {
        lo: char,
        hi: char,
    },
    TooManyJoiners {
        n: usize,
    },
    /// Joiners not strictly ascending.
    JoinerOrder {
        joiner: char,
    },
    /// A class that consults std's Unicode tables without the version it was written under.
    MissingUnicodeVersion,
    /// Written under another Unicode version than the engine's, with a class that consults std's tables.
    UnicodeVersion {
        written: String,
        engine: String,
    },
}

impl fmt::Display for SegmentationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use SegmentationError as E;
        let u = |c: &char| *c as u32;
        match self {
            E::TooManyDigitBlocks { n } => {
                write!(f, "{n} digit blocks, at most {MAX_DIGIT_BLOCKS}")
            }
            E::DigitBlockOrder { zero, next } => write!(
                f,
                "digit blocks at U+{:04X} and U+{:04X} are not ascending and ten apart",
                u(zero),
                u(next)
            ),
            E::DigitBlockOutsideCodeSpace { zero } => {
                write!(
                    f,
                    "the digit block at U+{:04X} leaves the code space",
                    u(zero)
                )
            }
            E::NotADigitBlock { zero } => {
                write!(
                    f,
                    "the block at U+{:04X} is not ten numeric code points",
                    u(zero)
                )
            }
            E::TooManyMarkRanges { n } => write!(f, "{n} mark ranges, at most {MAX_MARK_RANGES}"),
            E::MarkRangeOrder { lo, hi } => write!(
                f,
                "mark range U+{:04X}..U+{:04X} is not ascending and disjoint from the one before",
                u(lo),
                u(hi)
            ),
            E::TooManyJoiners { n } => write!(f, "{n} joiners, at most {MAX_JOINERS}"),
            E::JoinerOrder { joiner } => {
                write!(f, "joiner U+{:04X} is not after the one before", u(joiner))
            }
            E::MissingUnicodeVersion => {
                write!(
                    f,
                    "Unicode letters without the Unicode version they were written under"
                )
            }
            E::UnicodeVersion { written, engine } => write!(
                f,
                "segmented under Unicode {written}; this engine has Unicode {engine}"
            ),
        }
    }
}

impl std::error::Error for SegmentationError {}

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
        marks: Vec::new(),
        joiners: Vec::new(),
        unicode: None,
    }
}

impl Segmentation {
    /// Whether the classes consult std's Unicode tables (and so depend on the engine's Unicode version).
    pub fn consults_std_tables(&self) -> bool {
        self.letters == Letters::Alphabetic
    }

    /// The declared classes are well formed, and a segmentation that consults std's tables was written under the
    /// engine's Unicode version.
    pub fn check(&self) -> Result<(), SegmentationError> {
        use SegmentationError as E;
        let z = &self.digit_zeros;
        if z.len() > MAX_DIGIT_BLOCKS {
            return Err(E::TooManyDigitBlocks { n: z.len() });
        }
        if let Some(w) = z
            .windows(2)
            .find(|w| (w[1] as u32) < w[0] as u32 + DIGIT_BLOCK)
        {
            return Err(E::DigitBlockOrder {
                zero: w[0],
                next: w[1],
            });
        }
        for &zero in z {
            let block: Option<Vec<char>> = (0..DIGIT_BLOCK)
                .map(|i| char::from_u32(zero as u32 + i))
                .collect();
            let Some(block) = block else {
                return Err(E::DigitBlockOutsideCodeSpace { zero });
            };
            if !block.iter().all(|c| c.is_numeric()) {
                return Err(E::NotADigitBlock { zero });
            }
        }
        if self.marks.len() > MAX_MARK_RANGES {
            return Err(E::TooManyMarkRanges {
                n: self.marks.len(),
            });
        }
        let mut prev: Option<char> = None;
        for &(lo, hi) in &self.marks {
            if lo > hi || prev.is_some_and(|p| lo <= p) {
                return Err(E::MarkRangeOrder { lo, hi });
            }
            prev = Some(hi);
        }
        if self.joiners.len() > MAX_JOINERS {
            return Err(E::TooManyJoiners {
                n: self.joiners.len(),
            });
        }
        if let Some(w) = self.joiners.windows(2).find(|w| w[1] <= w[0]) {
            return Err(E::JoinerOrder { joiner: w[1] });
        }
        match (&self.unicode, self.consults_std_tables()) {
            (None, true) => Err(E::MissingUnicodeVersion),
            (Some(v), true) if *v != unicode_version() => Err(E::UnicodeVersion {
                written: v.clone(),
                engine: unicode_version(),
            }),
            _ => Ok(()),
        }
    }

    /// The class of `c` (after folding).
    fn class(&self, c: char) -> Class {
        let letter = match self.letters {
            Letters::AsciiLower => c.is_ascii_lowercase(),
            Letters::Alphabetic => c.is_alphabetic(),
        };
        if letter {
            return Class::Letter;
        }
        let u = c as u32;
        // blocks are ascending: the last zero at or below c
        let i = self.digit_zeros.partition_point(|&z| z as u32 <= u);
        if let Some(i) = i.checked_sub(1) {
            if u < self.digit_zeros[i] as u32 + DIGIT_BLOCK {
                return Class::Digit(i);
            }
        }
        let m = self.marks.partition_point(|&(lo, _)| lo <= c);
        if m.checked_sub(1).is_some_and(|m| c <= self.marks[m].1)
            || self.joiners.binary_search(&c).is_ok()
        {
            return Class::Continues;
        }
        Class::Other
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Letter,
    Digit(usize),
    /// A mark or joiner: continues an open letter run, else an other character.
    Continues,
    Other,
}

/// ts_prep's tokens of `text` ([`text_1`]).
pub fn tokenize(text: &str) -> Vec<String> {
    tokenize_with(&text_1(), text)
}

/// The tokens of `text` under `seg`. The literal [`UNK_LITERAL`] (in any case, when folding) stays one token.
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
    let mut run: Option<Class> = None;
    for c in text.chars() {
        let k = match seg.class(c) {
            Class::Continues if run == Some(Class::Letter) => Class::Letter,
            Class::Continues => Class::Other,
            k => k,
        };
        if k != Class::Other && Some(k) == run {
            cur.push(c);
            continue;
        }
        if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
        run = (k != Class::Other).then_some(k);
        if k != Class::Other {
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

    /// A Unicode segmentation over ASCII, Arabic-Indic and Devanagari digits, with the marks these tests use
    /// (combining diacritics, Devanagari signs) and ZWNJ/ZWJ as joiners: the data a writer would declare.
    fn text_2() -> Segmentation {
        Segmentation {
            fold_case: true,
            letters: Letters::Alphabetic,
            digit_zeros: vec!['0', '\u{660}', '\u{966}'],
            marks: vec![
                ('\u{300}', '\u{36f}'),
                ('\u{900}', '\u{903}'),
                ('\u{93a}', '\u{94f}'),
            ],
            joiners: vec!['\u{200c}', '\u{200d}'],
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

    /// ASCII text is cut identically under text/1 and a Unicode segmentation.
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

    /// Pinned letters and their folding.
    #[test]
    fn unicode_letters_stay_in_their_words() {
        let t = |s| tokenize_with(&text_2(), s);
        assert_eq!(t("Café"), vec!["café"]);
        assert_eq!(t("ЖУК жук"), vec!["жук", "жук"]);
        assert_eq!(t("Straße"), vec!["straße"]);
        assert_eq!(t("ÉCOLE"), vec!["école"]);
        assert_eq!(t("naïve-ish!"), vec!["naïve", "-", "ish", "!"]);
    }

    /// Declared marks and joiners continue the word they follow: decomposed é, a Hindi word with a virama, İstanbul
    /// (folded to i + U+0307), a ZWNJ inside a word. Without a letter before them they are other characters.
    #[test]
    fn marks_and_joiners_continue_a_word() {
        let t = |s| tokenize_with(&text_2(), s);
        let decomposed = "cafe\u{301}";
        assert_eq!(t(decomposed), vec![decomposed]);
        // the virama (U+094D) and the vowel sign (U+0947) are marks
        let hindi = "\u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947}";
        assert_eq!(t(hindi), vec![hindi]);
        assert_eq!(t("İstanbul"), vec!["i\u{307}stanbul"]);
        let zwnj = "a\u{200c}b";
        assert_eq!(t(zwnj), vec![zwnj]);
        assert_eq!(t("\u{301}a"), vec!["\u{301}", "a"]);
        // text/1 declares none: a mark is an other character
        assert_eq!(tokenize(decomposed), vec!["cafe", "\u{301}"]);
    }

    /// Digits are runs within one declared block.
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
        use SegmentationError as E;
        assert_eq!(text_1().check(), Ok(()));
        assert_eq!(text_2().check(), Ok(()));
        let with = |f: &dyn Fn(&mut Segmentation)| {
            let mut s = text_2();
            f(&mut s);
            s.check().unwrap_err()
        };
        assert_eq!(with(&|s| s.unicode = None), E::MissingUnicodeVersion);
        assert!(matches!(
            with(&|s| s.unicode = Some("1.0.0".into())),
            E::UnicodeVersion { .. }
        ));
        assert!(matches!(
            with(&|s| s.digit_zeros = vec!['5', '0']),
            E::DigitBlockOrder { .. }
        ));
        assert!(matches!(
            with(&|s| s.digit_zeros = vec!['0', '5']),
            E::DigitBlockOrder { .. }
        ));
        assert!(matches!(
            with(&|s| s.digit_zeros = vec!['\u{10fff9}']),
            E::DigitBlockOutsideCodeSpace { .. }
        ));
        assert_eq!(
            with(&|s| s.digit_zeros = vec!['a']),
            E::NotADigitBlock { zero: 'a' }
        );
        assert!(matches!(
            with(&|s| s.digit_zeros = vec!['0'; MAX_DIGIT_BLOCKS + 1]),
            E::TooManyDigitBlocks { .. }
        ));
        assert!(matches!(
            with(&|s| s.marks = vec![('b', 'a')]),
            E::MarkRangeOrder { .. }
        ));
        assert!(matches!(
            with(&|s| s.marks = vec![('a', 'c'), ('b', 'd')]),
            E::MarkRangeOrder { .. }
        ));
        assert!(matches!(
            with(&|s| s.joiners = vec!['b', 'a']),
            E::JoinerOrder { .. }
        ));
        // a segmentation that consults no std table loads under any version
        let mut t1 = text_1();
        t1.unicode = Some("1.0.0".into());
        assert_eq!(t1.check(), Ok(()));
    }

    #[test]
    fn letters_have_names() {
        for l in [Letters::AsciiLower, Letters::Alphabetic] {
            assert_eq!(Letters::from_name(l.name()), Some(l));
        }
        assert_eq!(Letters::from_name("klingon"), None);
    }
}
