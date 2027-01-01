//! Synthetic examples only. The supplied destination must be new for every demo.
use super::{interrupt, need, parse, BTreeMap, Result};
use qlm_api::{
    lexical::Model,
    tokenization::{inspect, invent},
};
use serde_json::{json, Value};
use std::{io::Read, path::Path};

pub const HELP: &str =
    "qlm tokenization demo NEW_DB --stories N --text TEXT --word WORD [--withdraw SPAN]
qlm tokenization inspect DB --pin PIN --text TEXT --word WORD
qlm tokenization verify DB --pin PIN
qlm tokenization sources DB --pin PIN [--withdraw NAME] [--restore NAME]
Add --view text for a readable tour. The default view is JSON.
qlm-lexical candidate. Demo cycles ten synthetic examples, 1 to 100000 stories.
Inspect reads a saved revision. Text up to 512 UTF-8 bytes. One invented form up to 96 bytes.
Use --input - instead of text, word and withdrawal flags for a UTF-8 JSON object on stdin.
Span withdrawal and restoration run on a new demo only. Ctrl-C stops the job.
Verify refits the saved stories and fails unless the stored evidence equals the refit.
Sources lists the word and prompt sources. A change needs the current revision and prints the new one.";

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
    let stop = &interrupt::requested;
    if matches!(mode.as_str(), "verify" | "sources") {
        let pin = need(&mut opts, "--pin")?;
        // Replayed is said only when the replay ran on this pin in this call.
        let mut result = json!({"evidence":"stated"});
        if mode == "verify" {
            Model::verify(path, &pin, stop)?;
            result["evidence"] = json!("replayed");
        }
        let off = opts.remove("--withdraw");
        let on = opts.remove("--restore");
        if !opts.is_empty() || (mode == "verify" && (off.is_some() || on.is_some())) {
            return Err(HELP.into());
        }
        let changes: Vec<(&str, bool)> = off
            .iter()
            .map(|n| (n.as_str(), false))
            .chain(on.iter().map(|n| (n.as_str(), true)))
            .collect();
        let head = if changes.is_empty() {
            pin.clone()
        } else {
            result["parent"] = json!(pin);
            Model::set_sources(path, &pin, &changes, stop)?
        };
        let m = Model::open(path, &head, stop)?;
        result["pin"] = json!(m.pin());
        result["stories"] = json!(m.stories().len());
        result["sources"] = json!(m.sources());
        if view == "text" {
            println!("qlm-lexical · {} stories · {}", result["stories"], m.pin());
            show_evidence(&result);
            show_sources(&result)?;
        } else {
            println!(
                "{}",
                json!({"schema":"qlm.tokenization.v1","result":result})
            );
        }
        return Ok(());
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
    let mut key = None;
    let pin = match mode.as_str() {
        "demo" => {
            let n: usize = parse(need(&mut opts, "--stories")?)?;
            key = opts.remove("--withdraw");
            if !(1..=qlm_api::lexical::MAX_STORIES).contains(&n)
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
            let mut audit = json!(m.audit(key.as_bytes(), 64, stop)?);
            name_contexts(&mut audit, &m.stories())?;
            result["audit"] = audit;
        }
        result["intervention"] = m.probe_span(path, &key, stop)?;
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

/// Each check gains the text it sits in: from the start of the word where the
/// match begins to the end of the word holding the predicted byte. ASCII
/// whitespace bounds it, so the slice never splits a UTF-8 scalar.
fn name_contexts(audit: &mut Value, stories: &[&str]) -> Result<()> {
    for w in audit["witnesses"].as_array_mut().ok_or("missing checks")? {
        let at = |k: &str| w["occurrence"][k].as_u64().map(|n| n as usize);
        let (story, start, end) = (at("story"), at("start"), at("end"));
        let text = story.and_then(|i| stories.get(i)).ok_or("missing story")?;
        let (start, end) = (start.ok_or("missing start")?, end.ok_or("missing end")?);
        let bytes = text.as_bytes();
        if start > end || end > bytes.len() {
            return Err("check outside its story".into());
        }
        let space = |b: &u8| b.is_ascii_whitespace();
        let from = bytes[..start].iter().rposition(space).map_or(0, |i| i + 1);
        let to = bytes[end..]
            .iter()
            .position(space)
            .map_or(bytes.len(), |i| end + i);
        w["context"] = json!(&text[from..to]);
    }
    Ok(())
}

fn show_checks(key: &Value, audit: &Value) -> Result<()> {
    let m = &audit["matched"];
    println!(
        "Checks behind {key} · {} better, {} worse · net {:+.4} bits over the shorter suffixes that passed",
        m["improved"],
        m["degraded"],
        m["net"].as_f64().ok_or("missing net gain")?
    );
    for w in audit["witnesses"].as_array().ok_or("missing checks")? {
        let (prior, with) = (
            w["prior"].as_f64().ok_or("missing prior")?,
            w["candidate"].as_f64().ok_or("missing candidate")?,
        );
        let next = match w["next"].as_u64().ok_or("missing next byte")? {
            256 => "stop".to_string(),
            b @ 33..=126 => format!("{:?}", (b as u8 as char).to_string()),
            b => format!("byte {b:02x}"),
        };
        println!(
            "  story {:<6} {:<16} next {next:<6} {:>5.1}% → {:>5.1}%  {}",
            w["occurrence"]["story"].as_u64().ok_or("missing story")? + 1,
            w["context"].to_string(),
            100.0 * prior,
            100.0 * with,
            match with.partial_cmp(&prior) {
                Some(std::cmp::Ordering::Greater) => "better",
                Some(std::cmp::Ordering::Less) => "worse",
                _ => "same",
            }
        );
    }
    Ok(())
}

fn show_evidence(r: &Value) {
    if r["evidence"] == "replayed" {
        println!("Evidence replayed · stored evidence equals a refit of the saved stories");
    } else {
        println!("Evidence as stated · not replayed, run qlm tokenization verify to check it");
    }
}

fn show_sources(r: &Value) -> Result<()> {
    println!("Word and prompt sources · stated gain in the word estimate alone");
    for s in r["sources"].as_array().ok_or("missing sources")? {
        println!(
            "  {:<10} {}  {} stories, {} checks, {:+.4} bits",
            s["name"].as_str().ok_or("missing name")?,
            if s["contributes"] == true {
                "permitted"
            } else {
                "withdrawn"
            },
            s["stories"],
            s["checks"],
            s["gain"].as_f64().ok_or("missing gain")?
        );
    }
    Ok(())
}

fn show(r: &Value) -> Result<()> {
    let text = r["text"].as_str().ok_or("missing probe")?;
    println!("qlm-lexical · {} stories · {}", r["stories"], r["pin"]);
    println!(
        "Observation {:?}\n{} bytes · {:.4} bits including stop",
        text,
        text.len(),
        r["score"]["bits"].as_f64().ok_or("missing score")?
    );
    show_evidence(r);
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
    println!("Contributing matches · first 20, all available in JSON");
    for s in r["spans"]
        .as_array()
        .ok_or("missing spans")?
        .iter()
        .filter(|s| s["evidence"]["contributes"] == true)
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
        if let Some(audit) = r.get("audit") {
            show_checks(&x["key"], audit)?;
        }
    }
    show_sources(r)?;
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
