//! `qlm run CKPT [FILE]`: a checkpoint's whole model answering requests, from the checkpoint alone.
//!
//! Requests are read from FILE or standard input, one JSON object per line, and answered in order,
//! one line each; the first line printed says what is answering. Every request is a new document.
//!
//! ```text
//! request  {"prompt": "...",            text, encoded by the checkpoint's text layer, observed
//!           "max_tokens": 32,           how many ids to generate at most
//!           "ends": 1,                  stop after this many sentence ends (0: never)
//!           "close": false,             end the prompt's last sentence if it is open
//!           "sample": {"temperature": 0.7, "top": 20, "uniforms": [...]},
//!                                       one draw per number; without it, the most probable id
//!           "admission": {"story_read": {"observed": "all", "statistical": 1}, "memory": null},
//!           "derivations": false}       every derivation of every number read
//! header   {"checkpoint_id", "engine_revision", "label", "exposure": {section: ...}}
//! answer   {"prompt_ids", "ids", "text", "record", "reads": [{"value", "p", "expression", "printed",
//!           "most_probable", "gate", "records"?, "derivations"?, "graph"?}], "error"?}
//! ```
//! A read's `value` is the number printed, `p` its probability over all its derivations, and
//! `printed` the most probable of those, which `expression` shows. `most_probable` is the read's most
//! probable derivation whatever its value: it can give another number, so it explains no answer.
//! Both are indices into `derivations`.
//!
//! With `"derivations": true` a read also has `graph`: what it left in the document's working graph, read after
//! generation (nothing is computed). `goal` is the read's Goal node; `results` are the Result nodes it kept, each
//! with its index in `derivations`, its status and its `derived_from` edges (`kind` "quantity" or "result"; a
//! quantity's value, sentence and position as the node holds them); `said` are the Token nodes that said a value in
//! response to the Goal (`responds_to`), with the span length and the Results they express. Node ids are the
//! document graph's and stay valid for the whole request.
//!
//! `record` says what produced the answer (`ComposedSession::record`): nothing here comes from the
//! caller, so no part of it is untracked.
//!
//! A request that cannot be run is answered with its `error` and what was generated before it;
//! the program goes on, and ends with status 1.
//!
//! `--timings` adds wall-clock times measured inside the process, for comparing runners like for like:
//! the header gets `"timings": {"load_s"}` (open, verify and build everything), and each answer
//! `"timings": {"session_s", "prompt_s", "generate_s", "prompt_ids", "ids", "text_bytes",
//! "ids_per_s"}` (making the session; encoding and observing the prompt; generating; `ids_per_s` is
//! generated ids over `generate_s`). Times vary from run to run, so without the flag nothing printed
//! changes and the output stays comparable line for line.

use crate::fail;
use qlm_api::load;
use serde_json::{json, Value};
use std::io::{BufRead, Write};
use std::time::Instant;
pub fn main(args: &[String]) {
    let timings = args.iter().any(|a| a == "--timings");
    let at = args.iter().position(|a| a == "--max-tokens");
    let max_tokens = match at.map(|i| args.get(i + 1).and_then(|n| n.parse().ok())) {
        None => 4096,
        Some(Some(n)) => n,
        Some(None) => fail("--max-tokens takes a number"),
    };
    let files: Vec<&String> = (args.iter().enumerate())
        .filter(|(i, _)| at.is_none_or(|a| *i != a && *i != a + 1))
        .map(|(_, a)| a)
        .filter(|a| *a != "--timings")
        .collect();
    let (path, requests) = match files[..] {
        [c] if !c.starts_with("--") => (c, None),
        [c, f] if !c.starts_with("--") && !f.starts_with("--") => (c, Some(f)),
        _ => fail("qlm run CKPT [FILE] [--max-tokens N] [--timings]"),
    };
    let start = Instant::now();
    let (l, mut header) = load(path, max_tokens).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    if timings {
        header["timings"] = json!({"load_s": start.elapsed().as_secs_f64()});
    }
    let input: Box<dyn BufRead> = match requests {
        None => Box::new(std::io::stdin().lock()),
        Some(f) => match std::fs::File::open(f) {
            Ok(x) => Box::new(std::io::BufReader::new(x)),
            Err(e) => fail(&format!("{f}: {e}")),
        },
    };
    let mut out = std::io::stdout().lock();
    let mut put = |v: &Value| {
        if writeln!(out, "{v}").and_then(|_| out.flush()).is_err() {
            std::process::exit(1)
        }
    };
    put(&header);
    let mut failed = false;
    for line in input.lines() {
        let line = line.unwrap_or_else(|e| fail(&format!("the requests: {e}")));
        if line.trim().is_empty() {
            continue;
        }
        let mut answer = l
            .answer(&line, timings)
            .unwrap_or_else(|e| json!({"error": e.to_string()}));
        // Preserve the frozen CLI record. The native API additionally reports resolved options.
        if let Some(fields) = answer.as_object_mut() {
            fields.remove("settings");
        }
        failed |= answer.get("error").is_some();
        put(&answer);
    }
    if failed {
        std::process::exit(1)
    }
}
