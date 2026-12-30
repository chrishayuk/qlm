//! Acquire an occurrence read from UTF-8 documents, one per line.
use qlm_api::acquisition::{acquire, Limits};
use qlm_api::engine_digest;
use qlm_api::saved::{name_of, EntryPoint, Maker};
use std::{
    fs,
    io::{BufWriter, Read, Write},
    path::Path,
};
pub fn main(args: &[String]) {
    if let Err(e) = run(args) {
        super::fail(&e)
    }
}
fn run(args: &[String]) -> Result<(), String> {
    let [input, output, ledger, created, docs, tokens, paths, trials, rules, positions, symbols, bytes] =
        args
    else {
        return Err("qlm acquire CORPUS OUT LEDGER CREATED MAX_DOCS MAX_TOKENS MAX_PATHS MAX_TRIALS MAX_RULES MAX_POSITIONS MAX_SYMBOLS MAX_BYTES".into());
    };
    let limit = |s: &String| {
        s.parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| format!("invalid limit {s}"))
    };
    let limits = Limits {
        documents: limit(docs)?,
        tokens: limit(tokens)?,
        paths: limit(paths)?,
        trials: limit(trials)?,
        rules: limit(rules)?,
        positions: limit(positions)?,
        symbols: limit(symbols)?,
    };
    let max = limit(bytes)?;
    let io = |e: std::io::Error| e.to_string();
    let mut raw = String::new();
    fs::File::open(input)
        .map_err(io)?
        .take((max as u64).saturating_add(1))
        .read_to_string(&mut raw)
        .map_err(io)?;
    if raw.len() > max {
        return Err("input byte budget".into());
    }
    let mut out = BufWriter::new(fs::File::create_new(ledger).map_err(io)?);
    let model = acquire(&raw, limits, &|| false, &mut |trial| {
        serde_json::to_writer(&mut out, trial).is_ok() && writeln!(out).is_ok()
    })
    .map_err(|e| format!("{e:?}"))?;
    out.flush().map_err(io)?;
    let id = model
        .save(
            Path::new(output),
            Maker {
                by: EntryPoint::AcquireCommand,
                engine: engine_digest()?,
                created,
            },
        )
        .map_err(|e| format!("{e:?}"))?;
    println!(
        "{}",
        serde_json::json!({"checkpoint_id":name_of(&id),"trials":model.trials,"winner":model.winner,"stop":model.stop})
    );
    Ok(())
}
