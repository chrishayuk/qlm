//! `qlm-synth REQUEST.json`: acquires a program from the examples in a request
//! (`qlm_synth::json::run_request`) and prints the result as JSON on stdout. `-` reads the request
//! from stdin.
//! `qlm-synth merge FILE...`: merges libraries of acquired programs (`qlm_synth::json::merge`).

use qlm_synth::json::{merge, run_request};
use std::io::Read;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(("merge", files)) = args.split_first().map(|(a, b)| (a.as_str(), b)) {
        return merge_files(files);
    }
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: qlm-synth REQUEST.json   (or - for stdin)");
        std::process::exit(2)
    });
    let mut text = String::new();
    let read = if path == "-" {
        std::io::stdin().read_to_string(&mut text).map(|_| ())
    } else {
        std::fs::read_to_string(&path).map(|t| text = t)
    };
    read.unwrap_or_else(|e| fail(e.to_string()));
    let value = serde_json::from_str(&text).unwrap_or_else(|e| fail(e.to_string()));
    let result = run_request(&value, Arc::new(AtomicBool::new(false)));
    println!("{}", result.unwrap_or_else(|e| fail(e)));
}

fn fail(msg: String) -> ! {
    eprintln!("qlm-synth: {msg}");
    std::process::exit(1)
}

fn merge_files(files: &[String]) {
    let result = files
        .iter()
        .map(|f| {
            let text = std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?;
            serde_json::from_str(&text).map_err(|e| format!("{f}: {e}"))
        })
        .collect::<Result<Vec<_>, String>>()
        .and_then(|d| merge(&d));
    match result {
        Ok(v) => println!("{v}"),
        Err(e) => fail(e),
    }
}
