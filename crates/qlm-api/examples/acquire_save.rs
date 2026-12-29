//! Acquire, check before saving, save, open cold, inspect and replay, through `qlm_api` alone.
//!
//! ```text
//! acquire_save CORPUS OUT CREATED < requests.jsonl
//! CORPUS     UTF-8 documents, one per line
//! OUT        the checkpoint directory to write (refused if it exists)
//! requests   one request per line, as `qlm run` reads them
//! ```
//! Prints the header of the saved checkpoint, then each request's answer after the cold open. Exits 1 if any answer
//! or the header differs from the one given before saving.
use qlm_api::acquisition::{self, Limits};
use std::io::BufRead;
use std::path::Path;

/// The caller's budgets: every search and execution is bounded by them.
const LIMITS: Limits = Limits {
    documents: 1000,
    tokens: 64,
    paths: 4096,
    trials: 100000,
    rules: 31,
    positions: 20000,
    symbols: 64,
};
const MAX_TOKENS: usize = 64;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [corpus, out, created] = &args[..] else {
        eprintln!("acquire_save CORPUS OUT CREATED < requests.jsonl");
        std::process::exit(2);
    };
    let fail = |e: String| -> ! {
        eprintln!("acquire_save: {e}");
        std::process::exit(2)
    };
    let raw = std::fs::read_to_string(corpus).unwrap_or_else(|e| fail(e.to_string()));
    let acquired = acquisition::acquire(&raw, LIMITS, &|| false, &mut |_| true)
        .unwrap_or_else(|e| fail(format!("{e:?}")));
    let requests: Vec<String> = (std::io::stdin().lock().lines())
        .map(|l| l.unwrap_or_else(|e| fail(e.to_string())))
        .collect();
    let answer = |model: &qlm_api::Loaded, r: &str| match model.answer(r, false) {
        Ok(v) => v.to_string(),
        Err(e) => format!("refused: {e}"),
    };
    let (before, header) = acquisition::before_save(&acquired, created, MAX_TOKENS)
        .unwrap_or_else(|e| fail(format!("{e:?}")));
    let expected: Vec<String> = requests.iter().map(|r| answer(&before, r)).collect();
    acquisition::save(&acquired, Path::new(out), created)
        .unwrap_or_else(|e| fail(format!("{e:?}")));
    let (cold, cold_header) =
        qlm_api::load(out, MAX_TOKENS).unwrap_or_else(|e| fail(e.to_string()));
    println!("{cold_header}");
    let mut same = cold_header == header;
    for (r, want) in requests.iter().zip(&expected) {
        let got = answer(&cold, r);
        same &= &got == want;
        println!("{got}");
    }
    if !same {
        eprintln!("acquire_save: an answer differs after saving");
        std::process::exit(1);
    }
}
