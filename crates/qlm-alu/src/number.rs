//! Reading and writing numbers in text, independent of any language vocabulary: a small adapter between
//! tokens and exact values. SUPPLIED machinery, not acquired knowledge.
//!
//! A numeral is digits, with an optional leading `-`, optional groups of three (`1,234`) and an optional
//! decimal part (`2.50`, exact, as a ratio). Number WORDS are the caller's: a list of words and the values they name, matched
//! whole. Nothing is composed (`twenty one` is two words), and nothing is said about what a number is of.

use crate::value::Value;
use num_bigint::BigInt;
use std::collections::HashMap;

/// Number words and the values they name.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NumberWords(HashMap<String, Value>);

impl NumberWords {
    pub fn new(words: impl IntoIterator<Item = (String, Value)>) -> NumberWords {
        NumberWords(words.into_iter().collect())
    }
}

/// The value of a numeral of at most `max_chars` characters (checked before any arithmetic), or `None` if
/// `token` is not one.
pub fn read(token: &str, max_chars: usize) -> Option<Value> {
    if token.len() > max_chars {
        return None;
    }
    let (negative, body) = match token.strip_prefix('-') {
        Some(b) => (true, b),
        None => (false, token),
    };
    let (whole, part) = match body.split_once('.') {
        Some((w, p)) => (w, Some(p)),
        None => (body, None),
    };
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let mut groups = whole.split(',');
    let first = groups.next()?;
    let mut all = first.to_string();
    let mut grouped = false;
    for g in groups {
        if g.len() != 3 {
            return None;
        }
        grouped = true;
        all.push_str(g);
    }
    if !digits(&all) || grouped && !(1..=3).contains(&first.len()) {
        return None;
    }
    if part.is_some_and(|p| !digits(p)) {
        return None;
    }
    let part = part.unwrap_or("");
    all.push_str(part);
    let mut numer: BigInt = all.parse().ok()?;
    if negative {
        numer = -numer;
    }
    if part.is_empty() {
        return Some(Value::Int(numer));
    }
    Value::ratio(numer, BigInt::from(10).pow(u32::try_from(part.len()).ok()?))
}

/// The numbers among `tokens`: position and value. A numeral, or one of `words`; every other token is
/// left alone.
pub fn locate<S: AsRef<str>>(
    tokens: &[S],
    words: &NumberWords,
    max_chars: usize,
) -> Vec<(usize, Value)> {
    (tokens.iter().enumerate())
        .filter_map(|(i, t)| {
            let t = t.as_ref();
            let v = words.0.get(t).cloned().or_else(|| read(t, max_chars))?;
            Some((i, v))
        })
        .collect()
}

/// The numeral of an integer, or of a ratio whose decimal expansion ends within `max_places`; `None` for any
/// other value. [`read`] gives it back.
pub fn write(v: &Value, max_places: usize) -> Option<String> {
    match v {
        Value::Int(i) => Some(i.to_string()),
        Value::Rational(r) => {
            let (n, d) = (r.get().numer(), r.get().denom());
            let ten = BigInt::from(10);
            let mut scale = BigInt::from(1);
            for places in 1..=max_places {
                scale *= &ten;
                if &scale % d == BigInt::from(0) {
                    let all = n * (&scale / d);
                    let negative = all < BigInt::from(0);
                    let text = all.magnitude().to_string();
                    let text = format!("{text:0>width$}", width = places + 1);
                    let (whole, part) = text.split_at(text.len() - places);
                    return Some(format!("{}{whole}.{part}", if negative { "-" } else { "" }));
                }
            }
            None
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAX: usize = 400;

    #[test]
    fn numerals() {
        for (t, v) in [
            ("0", Value::int(0)),
            ("137", Value::int(137)),
            ("-5", Value::int(-5)),
            ("007", Value::int(7)),
            ("1,234,567", Value::int(1_234_567)),
            ("2.50", Value::ratio(5, 2).unwrap()),
            ("-0.125", Value::ratio(-1, 8).unwrap()),
            ("3.0", Value::int(3)),
        ] {
            assert_eq!(read(t, MAX), Some(v), "{t}");
        }
        for t in [
            "", "-", ".", "1.", ".5", "1,23", "12,3456", ",123", "1234,567", "1,", "1.2.3", "12a",
            "+3", "--3", "1e5", "½", "٣", "seven", "1 2",
        ] {
            assert_eq!(read(t, MAX), None, "{t}");
        }
        let long = "9".repeat(300);
        assert_eq!(read(&long, 300).unwrap().to_string(), long);
        assert_eq!(read(&long, 299), None);
    }

    #[test]
    fn positions_and_words() {
        let words = NumberWords::new([("two".to_string(), Value::int(2))]);
        let t: Vec<&str> = "lucy has 137 apples and two 1,000 bags ."
            .split(' ')
            .collect();
        assert_eq!(
            locate(&t, &words, MAX),
            vec![
                (2, Value::int(137)),
                (5, Value::int(2)),
                (6, Value::int(1000))
            ]
        );
        assert_eq!(locate(&t, &NumberWords::default(), 2), vec![]);
    }

    #[test]
    fn writing_reads_back() {
        for (n, d) in [
            (7, 1),
            (-7, 1),
            (5, 2),
            (-1, 8),
            (1, 625),
            (123_456, 1000),
            (-3, 10),
        ] {
            let v = Value::ratio(n, d).unwrap();
            let t = write(&v, 10).unwrap();
            assert_eq!(read(&t, MAX), Some(v), "{t}");
        }
        assert_eq!(write(&Value::ratio(1, 3).unwrap(), 50), None);
        assert_eq!(write(&Value::ratio(1, 1024).unwrap(), 9), None);
        assert_eq!(write(&Value::Bool(true), 5), None);
    }
}
