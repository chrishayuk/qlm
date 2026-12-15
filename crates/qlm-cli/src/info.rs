//! `qlm info CKPT [--json]`: what a checkpoint stores and which part of the engine reads each array
//! (INTROSPECT-001, the checkpoint source). The checkpoint is opened and verified, then loaded as a composed
//! session loads it, and each loader records the arrays it reads; an array no part reads is listed as unread.
//! `--json` prints the whole report (schema `qlm.introspect/1`); without it, a summary.
//!
//! `--registry DIR` (or `QLM_REGISTRY`): the registry's entries for this checkpoint, matched by checkpoint id
//! (`DIR/models/<name>.toml`, `[checkpoint] id`), passed through unchanged under `"source": "registry"`; the
//! model's name is the registered name. Only the CLI reads the registry, and it never computes a registry fact.
//!
//! `--memory` (the runtime source): the model is loaded as `qlm run` loads it (the same function), and the heap
//! meter ([`crate::meter`]) gives the heap bytes live after each stage and the peak within it;
//! `--prompt TEXT [--max-tokens N]` also answers one request as `qlm run` would and gives its peak above the
//! loaded model. Heap bytes requested, not the process footprint (which also counts allocator slack and code).

use crate::fail;
use qlm_format::Checkpoint;
use serde_json::{json, Value};
use std::path::Path;

/// The registry's entries for checkpoint `id`: (name, file, entry), by name. An unreadable registry or entry is
/// refused, never skipped.
fn registered(dir: &Path, id: &str) -> Result<Vec<(String, String, Value)>, String> {
    let models = dir.join("models");
    let mut files: Vec<_> = std::fs::read_dir(&models)
        .map_err(|e| format!("registry {}: {e}", models.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "toml"))
        .collect();
    files.sort();
    let mut out = Vec::new();
    for f in files {
        let text = std::fs::read_to_string(&f).map_err(|e| format!("{}: {e}", f.display()))?;
        let entry: toml::Table = text.parse().map_err(|e| format!("{}: {e}", f.display()))?;
        let matches = (entry.get("checkpoint"))
            .and_then(|c| c.get("id"))
            .and_then(|x| x.as_str())
            == Some(id);
        if matches {
            let name = f
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            let entry =
                serde_json::to_value(&entry).map_err(|e| format!("{}: {e}", f.display()))?;
            out.push((
                name,
                format!(
                    "models/{}",
                    f.file_name().unwrap_or_default().to_string_lossy()
                ),
                entry,
            ));
        }
    }
    Ok(out)
}

fn mb(b: &serde_json::Value) -> String {
    format!("{:.1} MB", b.as_f64().unwrap_or(0.0) / 1e6)
}

pub fn main(args: &[String]) {
    let json = args.iter().any(|a| a == "--json");
    let memory = args.iter().any(|a| a == "--memory");
    let mut prompt: Option<String> = None;
    let mut max_tokens: usize = 32;
    let mut files: Vec<&String> = Vec::new();
    let mut registry: Option<String> = std::env::var("QLM_REGISTRY").ok().filter(|s| !s.is_empty());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--json" | "--memory" => {}
            "--prompt" => prompt = Some(it.next().cloned().unwrap_or_else(|| fail("--prompt needs a text"))),
            "--max-tokens" => {
                max_tokens = (it.next().and_then(|s| s.parse().ok()))
                    .unwrap_or_else(|| fail("--max-tokens needs a whole number"))
            }
            "--registry" => {
                registry = Some(
                    it.next()
                        .cloned()
                        .unwrap_or_else(|| fail("--registry needs a folder")),
                )
            }
            s if s.starts_with("--") => fail(&format!(
                "unknown option {s}: qlm info CKPT [--json] [--registry DIR] [--memory [--prompt TEXT] [--max-tokens N]]"
            )),
            _ => files.push(a),
        }
    }
    let [path] = files[..] else {
        fail("qlm info CKPT [--json] [--registry DIR] [--memory [--prompt TEXT] [--max-tokens N]]")
    };
    let ck = Checkpoint::open(path).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    let mut r = qlm_block::introspect::checkpoint_report(&ck)
        .unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    let entries = match &registry {
        Some(dir) => registered(Path::new(dir), &ck.id).unwrap_or_else(|e| fail(&e)),
        None => Vec::new(),
    };
    let names: Vec<&str> = entries.iter().map(|(n, _, _)| n.as_str()).collect();
    r["model"] = json!({
        "name": names.first(),
        "name_source": if names.is_empty() { Value::Null } else { "registry".into() },
        "registered_as": names,
        "build_label": ck.provenance().get("label"),
    });
    if let Some(dir) = &registry {
        r["registry"] = json!({
            "source": "registry",
            "path": dir,
            "entries": entries.iter().map(|(n, f, e)| json!({"name": n, "file": f, "entry": e})).collect::<Vec<_>>(),
        });
    }
    if prompt.is_some() && !memory {
        fail("--prompt measures a request: give it with --memory");
    }
    if memory {
        r["memory"] = measure(path, prompt.as_deref(), max_tokens)
            .unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    }
    if json {
        println!("{r}");
        return;
    }
    match (registry.is_some(), names.is_empty()) {
        (true, false) => println!("model      {}  (registry)", names.join(", ")),
        (true, true) => println!(
            "model      not registered in {}",
            registry.as_deref().unwrap_or("")
        ),
        (false, _) => println!("model      (no registry given: --registry DIR or QLM_REGISTRY)"),
    }
    println!(
        "checkpoint {}  build label {}",
        r["checkpoint_id"], r["label"]
    );
    println!(
        "stored     {} in {} arrays ({} numbers)",
        mb(&r["bytes"]),
        r["arrays"],
        r["numbers"]
    );
    for (d, v) in r["by_dtype"].as_object().into_iter().flatten() {
        println!("  {d:<6} {:>10} in {} arrays", mb(&v["bytes"]), v["arrays"]);
    }
    println!("read by (each array counted under the first part that reads it)");
    for c in r["components"].as_array().into_iter().flatten() {
        let shared = c["shared_from_others"].as_u64().unwrap_or(0);
        let also = if shared > 0 {
            format!("  (+{shared} shared)")
        } else {
            String::new()
        };
        println!(
            "  {:<24} {:>10} in {} arrays{also}",
            c["name"].as_str().unwrap_or(""),
            mb(&c["bytes"]),
            c["arrays"]
        );
    }
    let n = &r["loaded_not_used"];
    println!(
        "used       {} by inference; loaded and not used {} in {} arrays",
        mb(&r["used_bytes"]),
        mb(&n["bytes"]),
        n["arrays"]
    );
    for a in n["list"].as_array().into_iter().flatten() {
        println!(
            "  {:<24} {:>10} replaced by {}",
            a["name"].as_str().unwrap_or(""),
            mb(&a["bytes"]),
            a["replaced_by"].as_str().unwrap_or("-")
        );
    }
    if let Some(m) = r.get("memory") {
        println!("memory     heap bytes requested (the heap meter), loading as qlm run loads");
        for s in m["stages"].as_array().into_iter().flatten() {
            println!(
                "  {:<32} live {:>10}  (+{:>9})  peak within {:>10}",
                s["stage"].as_str().unwrap_or(""),
                mb(&s["live_after"]),
                mb(&s["added"]),
                mb(&s["peak_within"])
            );
        }
        println!(
            "  loaded: live {}, load peak {}",
            mb(&m["loaded_live"]),
            mb(&m["load_peak"])
        );
        if let Some(q) = m.get("request") {
            println!(
                "  one request ({} prompt ids, {} ids): peak {} above the loaded model",
                q["prompt_ids"],
                q["ids"],
                mb(&q["peak_above_loaded"])
            );
        }
    }
    let u = &r["unread"];
    println!("unread     {} in {} arrays", mb(&u["bytes"]), u["arrays"]);
    for a in u["list"].as_array().into_iter().flatten() {
        println!(
            "  {:<24} {:>10} {}",
            a["name"].as_str().unwrap_or(""),
            mb(&a["bytes"]),
            a["shape"]
        );
    }
}

/// Loads the checkpoint as `qlm run` does, with the heap meter read between its stages; then, given a prompt,
/// answers one request as `qlm run` would.
fn measure(path: &str, prompt: Option<&str>, max_tokens: usize) -> Result<Value, String> {
    let base = crate::meter::live();
    let mut stages: Vec<Value> = Vec::new();
    let mut last = base;
    crate::meter::start_peak();
    let mut load_peak = 0usize;
    let (loaded, _) = crate::run::load_staged(path, crate::run::SESSION_TOKENS, &mut |stage| {
        let (now, peak) = (crate::meter::live(), crate::meter::peak());
        load_peak = load_peak.max(peak);
        stages.push(
            json!({"stage": stage, "live_after": now.saturating_sub(base),
            "added": now as i64 - last as i64, "peak_within": peak.saturating_sub(base)}),
        );
        last = now;
        crate::meter::start_peak();
    })?;
    let loaded_live = crate::meter::live();
    let mut out = json!({
        "source": "runtime",
        "meter": "heap bytes requested and live (counting global allocator of qlm)",
        "baseline": base,
        "stages": stages,
        "loaded_live": loaded_live.saturating_sub(base),
        "load_peak": load_peak.saturating_sub(base),
        "machine": {"os": std::env::consts::OS, "arch": std::env::consts::ARCH},
    });
    if let Some(p) = prompt {
        crate::meter::start_peak();
        let req = json!({"prompt": p, "max_tokens": max_tokens}).to_string();
        let a = loaded.answer(&req, false)?;
        let peak = crate::meter::peak();
        out["request"] = json!({
            "prompt_ids": a["prompt_ids"].as_array().map_or(0, |v| v.len()),
            "ids": a["ids"].as_array().map_or(0, |v| v.len()),
            "peak_above_loaded": peak.saturating_sub(loaded_live),
        });
    }
    drop(loaded);
    Ok(out)
}
