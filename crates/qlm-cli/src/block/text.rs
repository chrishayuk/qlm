//! Text as the training data was prepared (`q-lm/tools/ts_prep.py`), and token ids.

use super::{fail, Loaded};

/// ts_prep's normalisation: lowercase; [a-z]+ | [0-9]+ | one other non-space character. The
/// literal `<unk>`, which ts_prep writes for out-of-vocabulary words, stays one token, so prepared
/// text (such as the dev split) round-trips.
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

pub(crate) fn ids(l: &Loaded, text: &str) -> Vec<usize> {
    let unk = l.index.get("<unk>").copied();
    tokenize(text)
        .iter()
        .map(|w| {
            l.index.get(w).copied().or(unk).unwrap_or_else(|| {
                fail(&format!(
                    "{w:?} is not in the vocabulary (and it has no <unk>)"
                ))
            })
        })
        .collect()
}

pub(crate) fn word(l: &Loaded, i: usize) -> &str {
    if i == l.m.start() {
        "START"
    } else if i == l.m.end() {
        "END"
    } else {
        &l.ck.vocab[i]
    }
}

#[cfg(test)]
mod tests {
    use super::tokenize;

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
    }
}
