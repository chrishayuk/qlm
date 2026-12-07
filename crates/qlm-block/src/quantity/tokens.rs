//! Splitting a text into the tokens a quantity state reads: numerals (with an optional prefix,
//! digit groups and a decimal part), runs of letters, and single other symbols; whitespace
//! separates. Every symbol is the caller's data.
//!
//! Reference: `q-lm-arch/v6/numop.py` (`TOK = \$?\d+(?:,\d{3})*(?:\.\d+)?|[a-z]+|[^\sa-z\d]`
//! applied to the lower-cased text): prefixes ["$"], group separator ',', group length 3,
//! decimal separator '.'. Letters are ASCII a–z and digits ASCII 0–9 (the reference's `\d` also
//! matches other Unicode decimal digits, which its vocabulary does not hold).

/// The tokeniser's symbols.
#[derive(Clone, Debug, PartialEq)]
pub struct NumeralTokens {
    /// Prefixes a numeral may start with (e.g. a currency sign); one at most.
    pub prefixes: Vec<String>,
    /// Digit-group separator and the group length (e.g. ',' and 3).
    pub group_sep: Option<char>,
    pub group_len: usize,
    /// Decimal separator (e.g. '.').
    pub decimal_sep: Option<char>,
}

fn digits(c: &[char], i: usize) -> usize {
    c[i..].iter().take_while(|x| x.is_ascii_digit()).count()
}

impl NumeralTokens {
    /// The length (in chars) of a numeral starting at `i`, if one does.
    fn numeral(&self, c: &[char], i: usize) -> Option<usize> {
        let mut starts = vec![0usize];
        for p in &self.prefixes {
            let p: Vec<char> = p.chars().collect();
            if !p.is_empty() && c[i..].starts_with(&p) {
                starts.push(p.len());
            }
        }
        // the regex tries the prefix first (greedy optional), then without it
        starts.sort_unstable_by(|a, b| b.cmp(a));
        for s in starts {
            let mut j = i + s;
            let d = digits(c, j);
            if d == 0 {
                continue;
            }
            j += d;
            if let Some(g) = self.group_sep {
                while j < c.len()
                    && c[j] == g
                    && self.group_len > 0
                    && digits(c, j + 1) >= self.group_len
                {
                    j += 1 + self.group_len;
                }
            }
            if let Some(dp) = self.decimal_sep {
                if j < c.len() && c[j] == dp {
                    let d = digits(c, j + 1);
                    if d > 0 {
                        j += 1 + d;
                    }
                }
            }
            return Some(j - i);
        }
        None
    }

    /// The tokens of `text`, lower-cased first.
    pub fn split(&self, text: &str) -> Vec<String> {
        let c: Vec<char> = text.to_lowercase().chars().collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < c.len() {
            if let Some(n) = self.numeral(&c, i) {
                out.push(c[i..i + n].iter().collect());
                i += n;
            } else if c[i].is_ascii_lowercase() {
                let n = c[i..].iter().take_while(|x| x.is_ascii_lowercase()).count();
                out.push(c[i..i + n].iter().collect());
                i += n;
            } else if c[i].is_whitespace() {
                i += 1;
            } else {
                out.push(c[i].to_string());
                i += 1;
            }
        }
        out
    }
}
