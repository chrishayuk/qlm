/// ts_prep's tokenizer as it was compiled in at main 92d4797 (crates/qlm-format/src/text.rs), frozen here verbatim: the
/// reference `tokenize` (text/1 as data) must equal on every input.
mod frozen {
    pub fn tokenize(text: &str) -> Vec<String> {
        let lower = text.to_lowercase();
        let mut out = Vec::new();
        for (i, part) in lower.split("<unk>").enumerate() {
            if i > 0 {
                out.push("<unk>".to_string());
            }
            tokenize_plain(part, &mut out);
        }
        out
    }

    fn tokenize_plain(text: &str, out: &mut Vec<String>) {
        let mut cur = String::new();
        let mut kind = 0u8; // 1 letters, 2 digits
        for c in text.chars() {
            let k = if c.is_ascii_lowercase() {
                1
            } else if c.is_ascii_digit() {
                2
            } else {
                0
            };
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
}

use qlm_format::text::tokenize;

/// Characters from many scripts and classes: ASCII, Latin-1 and Latin Extended letters, Greek (with final sigma),
/// Cyrillic, Armenian, Hebrew, Arabic and its digits, Devanagari with its signs and digits, Thai with tone marks, CJK,
/// Hangul, combining marks, ZWJ/ZWNJ, emoji, fullwidth forms, Unicode spaces, case-changing letters (İ, ẞ, Σ), and the
/// `<unk>` literal in several cases.
fn pool() -> Vec<String> {
    let ranges: [(u32, u32); 24] = [
        (0x20, 0x7e),
        (0xa0, 0xff),
        (0x100, 0x17f),
        (0x370, 0x3ff),
        (0x400, 0x45f),
        (0x531, 0x556),
        (0x5d0, 0x5ea),
        (0x620, 0x64a),
        (0x660, 0x669),
        (0x900, 0x97f),
        (0xe01, 0xe4f),
        (0x300, 0x36f),
        (0x1e00, 0x1eff),
        (0x2000, 0x200f),
        (0x2028, 0x202f),
        (0x3000, 0x3003),
        (0x4e00, 0x4e3f),
        (0xac00, 0xac3f),
        (0xff01, 0xff5e),
        (0x1f600, 0x1f64f),
        (0x130, 0x131),
        (0x1e9e, 0x1e9e),
        (0x3a3, 0x3a3),
        (0x9e6, 0x9ef),
    ];
    let mut out: Vec<String> = ranges
        .iter()
        .flat_map(|&(lo, hi)| (lo..=hi).filter_map(char::from_u32).map(String::from))
        .collect();
    out.extend(
        [
            "<unk>", "<UNK>", "<Unk>", "<unk", "unk>", "\n", "\t", "\r\n",
        ]
        .map(String::from),
    );
    out
}

/// text/1 as data cuts every generated mixed-script text exactly as the frozen compiled-in tokenizer did.
#[test]
fn text_1_cuts_mixed_scripts_as_the_frozen_tokenizer_did() {
    let pool = pool();
    let mut seed = 0x2545f4914f6cdd1du64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut cases = 0usize;
    for len in 0..20_000usize {
        let s: String = (0..len % 48)
            .map(|_| pool[(next() % pool.len() as u64) as usize].as_str())
            .collect();
        assert_eq!(tokenize(&s), frozen::tokenize(&s), "{s:?}");
        cases += 1;
    }
    // every pool entry alone, and between letters and digits
    for p in &pool {
        for s in [
            p.clone(),
            format!("ab{p}cd"),
            format!("12{p}34"),
            format!("{p}{p}"),
        ] {
            assert_eq!(tokenize(&s), frozen::tokenize(&s), "{s:?}");
            cases += 1;
        }
    }
    assert!(cases > 20_000);
}
