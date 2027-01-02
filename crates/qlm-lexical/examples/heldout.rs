//! Fit the standard rule on stories from one file and score held-out stories
//! from another, as the unseen figures of the v7 and v8 measurements were.
//!
//! ```text
//! cargo run --release --locked -p qlm-lexical --example heldout -- \
//!     TRAIN FIT_STORIES HELD HELD_STORIES NEW_DIRECTORY
//! ```
//!
//! Each file holds one story per line, with a newline inside a story written
//! `\n` and a backslash written `\\`. The first FIT_STORIES lines of TRAIN are
//! fitted. HELD is read in order, stories equal to a fitted one are skipped,
//! and the first HELD_STORIES others are scored. Each story is scored from an
//! empty prefix with one stop. The result is one JSON object with the SHA-256
//! of both files, the pin, and bits per UTF-8 byte and per symbol, which
//! counts each stop as a symbol as a byte-level model with a stop symbol does.
use qlm_lexical::Model;
use sha2::{Digest, Sha256};
use std::{collections::HashSet, error::Error, path::Path, time::Instant};

fn unescape(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('\\') => out.push('\\'),
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out
}
fn read(path: &str) -> Result<(Vec<String>, String), Box<dyn Error>> {
    let bytes = std::fs::read(path)?;
    let sha = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let text = String::from_utf8(bytes)?;
    Ok((text.lines().map(unescape).collect(), sha))
}
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [train, fit, held, scored, dir] = args.as_slice() else {
        return Err("use: TRAIN FIT_STORIES HELD HELD_STORIES NEW_DIRECTORY".into());
    };
    let (stories, train_sha) = read(train)?;
    let fit: usize = fit.parse()?;
    let stories = stories
        .get(..fit)
        .ok_or("fewer training stories than asked")?;
    let (candidates, held_sha) = read(held)?;
    let seen: HashSet<&String> = stories.iter().collect();
    let held: Vec<&String> = candidates
        .iter()
        .filter(|s| !seen.contains(s))
        .take(scored.parse()?)
        .collect();
    if held.len() != scored.parse::<usize>()? || held.is_empty() {
        return Err("fewer held stories than asked, or none".into());
    }
    let path = Path::new(dir).join("model.db");
    if Path::new(dir).exists() {
        return Err("supply a new directory".into());
    }
    std::fs::create_dir(dir)?;
    let start = Instant::now();
    let pin = Model::build(&path, stories)?;
    let fit_seconds = start.elapsed().as_secs_f64();
    let m = Model::open(&path, &pin)?;
    let (mut bits, mut bytes, mut non_ascii) = (0., 0, 0);
    for s in &held {
        let r = m.score(s)?;
        bits += r.bits;
        bytes += r.bytes;
        non_ascii += s.bytes().filter(|b| !b.is_ascii()).count();
    }
    println!(
        "{{\"train_sha256\": \"{train_sha}\", \"fit_stories\": {fit}, \"held_sha256\": \"{held_sha}\", \
         \"held_stories\": {}, \"bytes\": {bytes}, \"non_ascii_bytes\": {non_ascii}, \"pin\": \"{pin}\", \
         \"fit_seconds\": {fit_seconds:.1}, \"bits\": {bits}, \"bits_per_byte\": {:.4}, \"bits_per_symbol\": {:.4}}}",
        held.len(),
        bits / bytes as f64,
        bits / (bytes + held.len()) as f64,
    );
    Ok(())
}
