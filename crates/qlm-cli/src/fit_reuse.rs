//! Fit the count-and-recency read over a saved checkpoint and save both as a new one. The request file declares the
//! parent, the text, the path types, every setting and every budget. Progress goes to stderr, one JSON object a line.
use qlm_api::reuse::{fit, Request};
use serde_json::json;
use std::{fs, path::Path, time::Instant};

pub const USAGE: &str = "qlm fit-reuse REQUEST OUT CREATED";

pub fn main(args: &[String]) {
    if let Err(e) = run(args) {
        super::fail(&e)
    }
}

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn run(args: &[String]) -> Result<(), String> {
    let [path, out, created] = args else {
        return Err(USAGE.into());
    };
    let request: Request = serde_json::from_slice(&fs::read(path).map_err(text)?)
        .map_err(|e| format!("{path}: {e}"))?;
    let out = Path::new(out);
    if out.exists() {
        return Err(format!("{} already exists", out.display()));
    }
    let engine = super::engine_digest()?;
    let began = Instant::now();
    let report = |p| {
        let mut row = json!(p);
        row["elapsed_s"] = json!(began.elapsed().as_secs_f64());
        eprintln!("{row}");
    };
    let fitted = fit(request, &|| false, &report).map_err(text)?;
    let id = fitted.save(out, engine.clone(), created).map_err(text)?;
    // the model that was written, as a later process will read it
    qlm_api::load(&out.to_string_lossy(), 1).map_err(|e| format!("{e:?}"))?;
    let e = &fitted.estimate;
    println!(
        "{}",
        json!({"checkpoint_id": id, "engine": engine, "read": fitted.read(), "positions": e.positions,
            "objective": e.loss, "criterion": e.criterion, "converged": e.criterion.converged(),
            "iterations": e.iterations, "elapsed_s": began.elapsed().as_secs_f64()})
    );
    Ok(())
}
