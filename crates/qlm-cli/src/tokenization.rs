//! Synthetic examples only. The supplied destination must be new for every demo.
use super::{interrupt, need, parse, BTreeMap, Result};
use qlm_api::{
    foundation2::Model,
    tokenization::{inspect, invent},
};
use serde_json::{json, Value};
use std::{io::Read, path::Path};

pub const HELP: &str =
    "qlm tokenization demo NEW_DB --stories N --text TEXT --word WORD [--withdraw SPAN]
qlm tokenization inspect DB --pin PIN --text TEXT --word WORD
Add --view text for a readable tour. The default view is JSON.
Foundation 2 lexical candidate. Demo cycles ten synthetic examples, 1 to 100000 stories.
Inspect reads a saved revision. Text up to 512 UTF-8 bytes. One invented form up to 96 bytes.
Use --input - instead of text, word and withdrawal flags for a UTF-8 JSON object on stdin.
Withdrawal and restoration run on a new demo only. Ctrl-C stops the job.";

pub fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let mode = args.next().unwrap_or_default();
    if matches!(mode.as_str(), "" | "help" | "--help") {
        println!("{HELP}");
        return Ok(());
    }
    let path = args.next().ok_or("missing database path")?;
    let path = Path::new(&path);
    let mut opts = BTreeMap::new();
    while let Some(k) = args.next() {
        if opts
            .insert(k, args.next().ok_or("missing flag value")?)
            .is_some()
        {
            return Err("duplicate flag".into());
        }
    }
    if let Some(input) = opts.remove("--input") {
        if input != "-" {
            return Err("expected --input -".into());
        }
        let mut data = Vec::new();
        std::io::stdin()
            .take(8193)
            .read_to_end(&mut data)
            .map_err(|e| e.to_string())?;
        if data.len() > 8192 {
            return Err("demo input exceeds 8 KiB".into());
        }
        let fields: BTreeMap<String, String> =
            serde_json::from_slice(&data).map_err(|e| e.to_string())?;
        for (k, v) in fields {
            if !matches!(k.as_str(), "text" | "word" | "withdraw")
                || opts.insert(format!("--{k}"), v).is_some()
            {
                return Err("unexpected or repeated input".into());
            }
        }
    }
    let view = opts.remove("--view").unwrap_or_else(|| "json".into());
    if !matches!(view.as_str(), "text" | "json") {
        return Err(HELP.into());
    }
    let text = need(&mut opts, "--text")?;
    let word = need(&mut opts, "--word")?;
    if text.len() > 512
        || word.is_empty()
        || word.len() > 96
        || word.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err("invalid demo text or word, see qlm tokenization --help".into());
    }
    let stop = &interrupt::requested;
    let mut key = None;
    let pin = match mode.as_str() {
        "demo" => {
            let n: usize = parse(need(&mut opts, "--stories")?)?;
            key = opts.remove("--withdraw");
            if !(1..=qlm_api::foundation2::MAX_STORIES).contains(&n)
                || !opts.is_empty()
                || key.as_ref().is_some_and(|s| s.is_empty() || s.len() > 16)
            {
                return Err(HELP.into());
            }
            let docs: Vec<_> = include_str!("../../../examples/data/vocabulary.txt")
                .lines()
                .cycle()
                .take(n)
                .map(String::from)
                .collect();
            Model::fit(path, &docs, stop)?
        }
        "inspect" => need(&mut opts, "--pin")?,
        _ => return Err(HELP.into()),
    };
    if !opts.is_empty() {
        return Err("unexpected flag".into());
    }
    let m = Model::open(path, &pin, stop)?;
    let mut result = inspect(&m, &text, stop)?;
    result["invention"] = invent(&m, &word, stop)?;
    if let Some(key) = key {
        if m.evidence(key.as_bytes()).is_some_and(|e| e.checks <= 64) {
            result["audit"] = json!(m.audit(key.as_bytes(), 64, stop)?);
        }
        result["intervention"] = intervention(path, &m, &key)?;
    }
    if view == "text" {
        return show(&result);
    }
    println!(
        "{}",
        json!({"schema":"qlm.tokenization.v1","result":result})
    );
    Ok(())
}

fn intervention(path: &Path, m: &Model, key: &str) -> Result<Value> {
    let stop = &interrupt::requested;
    let before = m.predict(key.as_bytes())?;
    if !m.evidence(key.as_bytes()).is_some_and(|e| e.enabled) {
        return Ok(json!({"key":key,"status":"unavailable"}));
    }
    let off = Model::set_span(path, m.pin(), key.as_bytes(), false, stop)?;
    let mid = Model::open(path, &off, stop)?.predict(key.as_bytes())?;
    let on = Model::set_span(path, &off, key.as_bytes(), true, stop)?;
    let restored = Model::open(path, &on, stop)?.predict(key.as_bytes())?;
    if before != restored {
        return Err("restoration mismatch".into());
    }
    Ok(
        json!({"key":key,"status":"restored","withdrawn_pin":off,"restored_pin":on,
        "before":before.as_slice(),"withdrawn":mid.as_slice(),"restored":restored.as_slice()}),
    )
}

fn show(r: &Value) -> Result<()> {
    let text = r["text"].as_str().ok_or("missing probe")?;
    println!("Foundation 2 · {} stories · {}", r["stories"], r["pin"]);
    println!(
        "Observation {:?}\n{} bytes · {:.4} bits including stop",
        text,
        text.len(),
        r["score"]["bits"].as_f64().ok_or("missing score")?
    );
    println!("UTF-8 {:02x?}", text.as_bytes());
    println!("Occurrences  [start, end)  identity");
    for w in r["words"].as_array().ok_or("missing words")? {
        let i = w["start"].as_u64().ok_or("missing start")? as usize;
        let j = w["end"].as_u64().ok_or("missing end")? as usize;
        println!(
            "  [{i}, {j})  {}  {:?}",
            &w["identity"].as_str().ok_or("missing identity")?[..12],
            &text[i..j]
        );
    }
    println!("Retained matches · first 20, all available in JSON");
    for s in r["spans"]
        .as_array()
        .ok_or("missing spans")?
        .iter()
        .filter(|s| s["evidence"]["enabled"] == true)
        .take(20)
    {
        let e = &s["evidence"];
        println!(
            "  [{}, {})  {}  {} fit, {} check, {:+.4} bits",
            s["start"],
            s["end"],
            s["form"],
            e["train"],
            e["checks"],
            e["gain"].as_f64().ok_or("missing gain")?
        );
    }
    for p in r["proposals"].as_array().ok_or("missing proposals")? {
        println!(
            "  Proposed {}  {:.6}  {}",
            p["form"],
            p["probability"].as_f64().ok_or("missing mass")?,
            p["sources"]
        );
    }
    if let Some(x) = r.get("intervention") {
        println!("Withdrawal for {} → {}", x["key"], x["status"]);
        if x["status"] == "restored" {
            println!(
                "  Prediction changed: {} · all 257 probabilities restored",
                x["before"] != x["withdrawn"]
            );
            println!("  Restored revision {}", x["restored_pin"]);
        }
    }
    let a = &r["invention"];
    println!(
        "Invent {} · proposed {} · generated first {}",
        a["word"], a["proposed"], a["generated"]
    );
    println!(
        "  {} → {} ({})",
        a["generation_prefix"], a["generation"]["text"], a["generation"]["stop"]
    );
    Ok(())
}
