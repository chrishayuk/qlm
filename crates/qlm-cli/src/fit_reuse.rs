//! Fit a read over the document's words over a saved checkpoint and save both as a new one. The request file declares the
//! parent, the text, the types of evidence, every setting and every budget. Progress goes to stderr, one JSON object a line.
use qlm_api::{new_words, reuse};
use serde_json::{json, Value};
use std::{fs, path::Path, time::Instant};

pub const USAGE: &str = "qlm fit-reuse | fit-new-words REQUEST OUT CREATED";

/// Which read to fit.
#[derive(Clone, Copy)]
pub enum Read {
    Reuse,
    NewWords,
}

pub fn main(read: Read, args: &[String]) {
    if let Err(e) = run(read, args) {
        super::fail(&e)
    }
}

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn run(read: Read, args: &[String]) -> Result<(), String> {
    let [path, out, created] = args else {
        return Err(USAGE.into());
    };
    let request = fs::read(path).map_err(text)?;
    let refused = |e| format!("{path}: {e}");
    let out = Path::new(out);
    if out.exists() {
        return Err(format!("{} already exists", out.display()));
    }
    let engine = super::engine_digest()?;
    let began = Instant::now();
    let report = |step: Value, p| {
        let mut row = json!(p);
        row["step"] = step;
        row["elapsed_s"] = json!(began.elapsed().as_secs_f64());
        eprintln!("{row}");
    };
    let (id, policy, fits) = match read {
        Read::Reuse => {
            let request = serde_json::from_slice(&request).map_err(refused)?;
            let report = |step, p| report(json!(step), p);
            let f = reuse::fit(request, &|| false, &report).map_err(text)?;
            let id = f.save(out, engine.clone(), created).map_err(text)?;
            (id, json!(f.read()), f.outcomes())
        }
        Read::NewWords => {
            let request = serde_json::from_slice(&request).map_err(refused)?;
            let report = |p| report(json!("new_words"), p);
            let f = new_words::fit(request, &|| false, &report).map_err(text)?;
            let id = f.save(out, engine.clone(), created).map_err(text)?;
            (id, json!(f.read()), f.outcomes())
        }
    };
    // the model that was written, as a later process will read it
    qlm_api::load(&out.to_string_lossy(), 1).map_err(|e| format!("{e:?}"))?;
    println!(
        "{}",
        json!({"checkpoint_id": id, "engine": engine, "read": policy, "fits": fits,
            "elapsed_s": began.elapsed().as_secs_f64()})
    );
    Ok(())
}
