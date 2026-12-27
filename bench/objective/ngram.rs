//! External word accuracy comparator only. No QLM code consumes these counts.
use std::{collections::BTreeMap, fs};
type Counts<'a> = BTreeMap<&'a str, u32>;
fn top<'a>(map: &Counts<'a>) -> &'a str {
    map.iter()
        .max_by_key(|(s, n)| (**n, std::cmp::Reverse(**s)))
        .unwrap()
        .0
}
fn main() {
    let paths: Vec<_> = std::env::args().skip(1).collect();
    let text = fs::read_to_string(&paths[0]).unwrap();
    let mut uni = Counts::new();
    let mut bi = BTreeMap::new();
    for line in text.lines() {
        let words = line.split_whitespace().collect::<Vec<_>>();
        for w in &words {
            *uni.entry(w).or_default() += 1;
        }
        for pair in words.windows(2) {
            *bi.entry(pair[0])
                .or_insert_with(Counts::new)
                .entry(pair[1])
                .or_default() += 1;
        }
    }
    let mode = top(&uni);
    for w in fs::read_to_string(&paths[1]).unwrap().lines() {
        let pred = bi.get(w).map(top).unwrap_or(mode);
        println!("{mode} {pred}");
    }
}
