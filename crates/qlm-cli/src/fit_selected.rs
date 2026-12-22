//! Acquire a single read policy without refitting upstream stages.
use qlm_api::selected::{fit, Request};
use serde_json::json;
use std::{fs, path::Path};

pub fn main(args: &[String]) {
    if let Err(e) = run(args) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
fn run(args: &[String]) -> Result<(), String> {
    let [path, out, created] = args else {
        return Err("qlm fit-selected REQUEST OUT CREATED".into());
    };
    if Path::new(out).exists() {
        return Err(format!("{out} already exists"));
    }
    let req: Request = serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    crate::interrupt::watch();
    let fitted = fit(req, &crate::interrupt::requested)?;
    let id = fitted.save(Path::new(out), super::engine_digest()?, created)?;
    qlm_api::load(out, 1).map_err(|e| format!("{e:?}"))?;
    println!(
        "{}",
        json!({"checkpoint_id":id,"read":fitted.read(),"fit":fitted.record()})
    );
    Ok(())
}
