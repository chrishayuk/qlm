//! **Text**: one tokenizer for the CLI and the Python bindings, segmenting by a checkpoint's declared classes
//! ([`Segmentation`], checkpoint data). [`text_1`] is the segmentation the training data was prepared with
//! (`q-lm/tools/ts_prep.py`), the value every checkpoint without a text section reads.
//!
//! **Everything but text/1 is data.** A segmentation's writer declares, from its own Unicode tables, the letters
//! ([`Letters::Declared`] ranges), the case fold ([`Fold::Declared`], a per-character lowercase map whose targets may
//! be several characters, e.g. İ to i + U+0307), the digit blocks, the combining marks and the joiners. The engine
//! consults no Unicode table for them, so the Unicode version a section records is provenance only, never a reason
//! to refuse it. A declared fold is per character: it has no context rules (Σ always folds to σ).
//!
//! **text/1** keeps ts_prep's exact behaviour: letters are ASCII a-z, and the fold is std's locale-free
//! `str::to_lowercase` ([`Fold::StdLower`]: final sigma becomes ς at a word's end, ß is kept, İ becomes i + U+0307).
//! That is the one std table still consulted. Frozen checkpoints depend on it, and `tests/text_1_frozen.rs` pins it
//! against a frozen copy of the old tokenizer.

use std::fmt;

/// Which characters are letters (after folding).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Letters {
    /// ASCII a-z (ts_prep).
    AsciiLower,
    /// Declared inclusive code-point ranges, ascending and disjoint.
    Declared(Vec<(char, char)>),
}

/// How text is case-folded before it is cut.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fold {
    /// No folding.
    None,
    /// std's `str::to_lowercase` (text/1; consults the engine's Unicode tables).
    StdLower,
    /// A declared per-character map, keys strictly ascending; a character not in it is kept.
    Declared(Vec<(char, String)>),
}

/// The literal ts_prep writes for an out-of-vocabulary word; it stays one token, so prepared text round-trips.
pub const UNK_LITERAL: &str = "<unk>";
/// A digit block: ten consecutive code points, its zero first (as every Unicode Nd block is laid out).
pub const DIGIT_BLOCK: u32 = 10;
/// The most digit blocks a segmentation declares (Unicode has under a hundred Nd blocks).
pub const MAX_DIGIT_BLOCKS: usize = 256;
/// The most letter ranges a segmentation declares (Unicode's letters form under a thousand).
pub const MAX_LETTER_RANGES: usize = 8192;
/// The most mark ranges a segmentation declares.
pub const MAX_MARK_RANGES: usize = 4096;
/// The most joiners a segmentation declares.
pub const MAX_JOINERS: usize = 64;
/// The most entries of a declared fold (Unicode's lowercase mappings number under two thousand).
pub const MAX_FOLD_ENTRIES: usize = 8192;
/// The longest target of a declared fold, in characters (Unicode's longest lowercase mapping has two).
pub const MAX_FOLD_TARGET_CHARS: usize = 3;

/// How text is cut into tokens: folded, then runs of letters (a declared mark or joiner continues a letter run), runs
/// of digits of one declared block, and every other non-space character alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segmentation {
    pub fold: Fold,
    pub letters: Letters,
    /// The zero of each digit block, ascending; digits of different blocks are different runs.
    pub digit_zeros: Vec<char>,
    /// Combining marks, as inclusive code-point ranges, ascending and disjoint: a mark continues the letter run it
    /// follows (`é` written e + U+0301, a virama, a tone mark).
    pub marks: Vec<(char, char)>,
    /// Joiners (e.g. ZWJ, ZWNJ), ascending: a joiner continues the letter run it follows.
    pub joiners: Vec<char>,
    /// The Unicode version the writer's tables had (provenance only).
    pub unicode: Option<String>,
}

/// Which declared list a refusal is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum List {
    DigitBlocks,
    LetterRanges,
    MarkRanges,
    Joiners,
    FoldEntries,
}

impl List {
    pub fn name(self) -> &'static str {
        match self {
            List::DigitBlocks => "digit blocks",
            List::LetterRanges => "letter ranges",
            List::MarkRanges => "mark ranges",
            List::Joiners => "joiners",
            List::FoldEntries => "fold entries",
        }
    }
    /// The most entries the list may have.
    pub fn limit(self) -> usize {
        match self {
            List::DigitBlocks => MAX_DIGIT_BLOCKS,
            List::LetterRanges => MAX_LETTER_RANGES,
            List::MarkRanges => MAX_MARK_RANGES,
            List::Joiners => MAX_JOINERS,
            List::FoldEntries => MAX_FOLD_ENTRIES,
        }
    }
}

/// Why a segmentation is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SegmentationError {
    /// A list longer than its limit ([`List::limit`]).
    TooMany { list: List, n: usize },
    /// A list's entry not after the one before (ranges: `lo <= hi`, ascending and disjoint).
    Order { list: List, at: char },
    /// A digit block running past the code space.
    DigitBlockOutsideCodeSpace { zero: char },
    /// A declared block whose ten code points are not all numeric.
    NotADigitBlock { zero: char },
    /// A fold target that is empty or longer than [`MAX_FOLD_TARGET_CHARS`].
    FoldTarget { from: char, chars: usize },
}

impl fmt::Display for SegmentationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use SegmentationError as E;
        let u = |c: &char| *c as u32;
        match self {
            E::TooMany { list, n } => write!(f, "{n} {}, at most {}", list.name(), list.limit()),
            E::Order { list, at } => write!(
                f,
                "{} at U+{:04X} are not ascending and disjoint",
                list.name(),
                u(at)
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
            E::FoldTarget { from, chars } => write!(
                f,
                "the fold of U+{:04X} has {chars} characters, not 1 to {MAX_FOLD_TARGET_CHARS}",
                u(from)
            ),
        }
    }
}

impl std::error::Error for SegmentationError {}

/// The engine's Unicode version (the version of the one std table text/1 consults).
pub fn unicode_version() -> String {
    let (a, b, c) = char::UNICODE_VERSION;
    format!("{a}.{b}.{c}")
}

/// ts_prep's segmentation (`text/1`): std's lowercase; [a-z]+ | [0-9]+ | one other non-space character.
pub fn text_1() -> Segmentation {
    Segmentation {
        fold: Fold::StdLower,
        letters: Letters::AsciiLower,
        digit_zeros: vec!['0'],
        marks: Vec::new(),
        joiners: Vec::new(),
        unicode: None,
    }
}

/// `list` is at most its limit long.
fn bounded<T>(list: List, v: &[T]) -> Result<(), SegmentationError> {
    match v.len() > list.limit() {
        true => Err(SegmentationError::TooMany { list, n: v.len() }),
        false => Ok(()),
    }
}

/// Inclusive ranges with `lo <= hi`, ascending and disjoint.
fn ranges_ordered(list: List, r: &[(char, char)]) -> Result<(), SegmentationError> {
    bounded(list, r)?;
    let mut prev: Option<char> = None;
    for &(lo, hi) in r {
        if lo > hi || prev.is_some_and(|p| lo <= p) {
            return Err(SegmentationError::Order { list, at: lo });
        }
        prev = Some(hi);
    }
    Ok(())
}

/// Keys strictly ascending.
fn keys_ordered(list: List, keys: impl Iterator<Item = char>) -> Result<(), SegmentationError> {
    let mut prev: Option<char> = None;
    for k in keys {
        if prev.is_some_and(|p| k <= p) {
            return Err(SegmentationError::Order { list, at: k });
        }
        prev = Some(k);
    }
    Ok(())
}

/// Whether `c` is in the ascending disjoint `ranges`.
fn in_ranges(ranges: &[(char, char)], c: char) -> bool {
    let i = ranges.partition_point(|&(lo, _)| lo <= c);
    i.checked_sub(1).is_some_and(|i| c <= ranges[i].1)
}

impl Segmentation {
    /// Every declared list is within its limit and ordered; digit blocks are ten numeric code points; fold targets
    /// are 1 to [`MAX_FOLD_TARGET_CHARS`] characters.
    pub fn check(&self) -> Result<(), SegmentationError> {
        use SegmentationError as E;
        let z = &self.digit_zeros;
        bounded(List::DigitBlocks, z)?;
        if let Some(w) = z
            .windows(2)
            .find(|w| (w[1] as u32) < w[0] as u32 + DIGIT_BLOCK)
        {
            return Err(E::Order {
                list: List::DigitBlocks,
                at: w[1],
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
        if let Letters::Declared(r) = &self.letters {
            ranges_ordered(List::LetterRanges, r)?;
        }
        ranges_ordered(List::MarkRanges, &self.marks)?;
        bounded(List::Joiners, &self.joiners)?;
        keys_ordered(List::Joiners, self.joiners.iter().copied())?;
        if let Fold::Declared(map) = &self.fold {
            bounded(List::FoldEntries, map)?;
            keys_ordered(List::FoldEntries, map.iter().map(|(k, _)| *k))?;
            if let Some((from, to)) = map
                .iter()
                .find(|(_, to)| to.is_empty() || to.chars().count() > MAX_FOLD_TARGET_CHARS)
            {
                return Err(E::FoldTarget {
                    from: *from,
                    chars: to.chars().count(),
                });
            }
        }
        Ok(())
    }

    /// `text` folded.
    fn folded<'t>(&self, text: &'t str) -> std::borrow::Cow<'t, str> {
        match &self.fold {
            Fold::None => text.into(),
            Fold::StdLower => text.to_lowercase().into(),
            Fold::Declared(map) => {
                let mut out = String::with_capacity(text.len());
                for c in text.chars() {
                    match map.binary_search_by_key(&c, |(k, _)| *k) {
                        Ok(i) => out.push_str(&map[i].1),
                        Err(_) => out.push(c),
                    }
                }
                out.into()
            }
        }
    }

    /// The class of `c` (after folding).
    fn class(&self, c: char) -> Class {
        let letter = match &self.letters {
            Letters::AsciiLower => c.is_ascii_lowercase(),
            Letters::Declared(r) => in_ranges(r, c),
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
        if in_ranges(&self.marks, c) || self.joiners.binary_search(&c).is_ok() {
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

/// The tokens of `text` under `seg`. The literal [`UNK_LITERAL`] (after folding) stays one token.
pub fn tokenize_with(seg: &Segmentation, text: &str) -> Vec<String> {
    let text = seg.folded(text);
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

    /// Letters and a fold as a writer would declare them (here from std's tables, below U+3000), with Arabic-Indic and
    /// Devanagari digits, the marks these tests use, and ZWNJ/ZWJ.
    fn text_2() -> Segmentation {
        let cps = || (0u32..0x3000).filter_map(char::from_u32);
        let mut letters: Vec<(char, char)> = Vec::new();
        for c in cps().filter(|c| c.is_alphabetic() && !c.is_numeric()) {
            match letters.last_mut() {
                Some((_, hi)) if *hi as u32 + 1 == c as u32 => *hi = c,
                _ => letters.push((c, c)),
            }
        }
        let fold = cps()
            .map(|c| (c, c.to_lowercase().collect::<String>()))
            .filter(|(c, l)| *l != c.to_string())
            .collect();
        Segmentation {
            fold: Fold::Declared(fold),
            letters: Letters::Declared(letters),
            digit_zeros: vec!['0', '\u{660}', '\u{966}'],
            marks: vec![
                ('\u{300}', '\u{36f}'),
                ('\u{900}', '\u{903}'),
                ('\u{93a}', '\u{94f}'),
            ],
            joiners: vec!['\u{200c}', '\u{200d}'],
            unicode: Some("written-by-test".into()),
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

    /// ASCII text is cut identically under text/1 and a declared Unicode segmentation.
    #[test]
    fn ascii_tokenizes_identically_under_both() {
        let t2 = text_2();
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
            assert_eq!(tokenize(&s), tokenize_with(&t2, &s), "{s:?}");
        }
    }

    /// Pinned letters and their declared folding.
    #[test]
    fn declared_letters_stay_in_their_words() {
        let t2 = text_2();
        let t = |s| tokenize_with(&t2, s);
        assert_eq!(t("Café"), vec!["café"]);
        assert_eq!(t("ЖУК жук"), vec!["жук", "жук"]);
        assert_eq!(t("Straße"), vec!["straße"]);
        assert_eq!(t("ÉCOLE"), vec!["école"]);
        assert_eq!(t("naïve-ish!"), vec!["naïve", "-", "ish", "!"]);
        // per character: no final-sigma rule
        assert_eq!(t("ΟΔΟΣ"), vec!["οδοσ"]);
        assert_eq!(tokenize("ΟΔΟΣ"), vec!["ο", "δ", "ο", "ς"]);
    }

    /// Declared marks and joiners continue the word they follow: decomposed é, a Hindi word with a virama, İstanbul
    /// (folded to i + U+0307 by the declared map), a ZWNJ inside a word. Without a letter before them they are other
    /// characters.
    #[test]
    fn marks_and_joiners_continue_a_word() {
        let t2 = text_2();
        let t = |s| tokenize_with(&t2, s);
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
        let t2 = text_2();
        let t = |s| tokenize_with(&t2, s);
        assert_eq!(t("\u{661}\u{662}3"), vec!["\u{661}\u{662}", "3"]);
        assert_eq!(t("\u{967}\u{968}"), vec!["\u{967}\u{968}"]);
        // Bengali (U+09E6) is not declared: each digit is an other character
        assert_eq!(t("\u{9e7}\u{9e8}"), vec!["\u{9e7}", "\u{9e8}"]);
    }

    #[test]
    fn no_fold_keeps_case() {
        let mut s = text_2();
        s.fold = Fold::None;
        assert_eq!(tokenize_with(&s, "Café"), vec!["Café"]);
        s.letters = Letters::AsciiLower;
        assert_eq!(tokenize_with(&s, "Cafe"), vec!["C", "afe"]);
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
        let order = |list| move |e: E| matches!(e, E::Order { list: l, .. } if l == list);
        assert!(order(List::DigitBlocks)(with(
            &|s| s.digit_zeros = vec!['5', '0']
        )));
        assert!(order(List::DigitBlocks)(with(
            &|s| s.digit_zeros = vec!['0', '5']
        )));
        assert!(matches!(
            with(&|s| s.digit_zeros = vec!['\u{10fff9}']),
            E::DigitBlockOutsideCodeSpace { .. }
        ));
        assert_eq!(
            with(&|s| s.digit_zeros = vec!['a']),
            E::NotADigitBlock { zero: 'a' }
        );
        assert_eq!(
            with(&|s| s.digit_zeros = vec!['0'; MAX_DIGIT_BLOCKS + 1]),
            E::TooMany {
                list: List::DigitBlocks,
                n: MAX_DIGIT_BLOCKS + 1
            }
        );
        assert!(order(List::LetterRanges)(with(
            &|s| s.letters = Letters::Declared(vec![('b', 'a')])
        )));
        assert!(order(List::LetterRanges)(with(
            &|s| s.letters = Letters::Declared(vec![('a', 'c'), ('b', 'd')])
        )));
        assert_eq!(
            with(&|s| s.letters = Letters::Declared(vec![('a', 'a'); MAX_LETTER_RANGES + 1])),
            E::TooMany {
                list: List::LetterRanges,
                n: MAX_LETTER_RANGES + 1
            }
        );
        assert!(order(List::MarkRanges)(with(
            &|s| s.marks = vec![('b', 'a')]
        )));
        assert!(order(List::Joiners)(with(&|s| s.joiners = vec!['b', 'a'])));
        assert_eq!(
            with(&|s| s.joiners = vec!['a'; MAX_JOINERS + 1]),
            E::TooMany {
                list: List::Joiners,
                n: MAX_JOINERS + 1
            }
        );
        assert!(order(List::FoldEntries)(with(
            &|s| s.fold = Fold::Declared(vec![('B', "b".into()), ('A', "a".into())])
        )));
        assert_eq!(
            with(&|s| s.fold = Fold::Declared(vec![('A', String::new())])),
            E::FoldTarget {
                from: 'A',
                chars: 0
            }
        );
        assert_eq!(
            with(&|s| s.fold = Fold::Declared(vec![('A', "abcd".into())])),
            E::FoldTarget {
                from: 'A',
                chars: 4
            }
        );
        // the recorded version is provenance: any value is accepted
        let mut s = text_2();
        s.unicode = Some("1.0.0".into());
        assert_eq!(s.check(), Ok(()));
    }
}
