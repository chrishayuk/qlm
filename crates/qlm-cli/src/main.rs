//! Thin offline CLI. No alternative dispatch to a component learner.
mod interrupt;
mod rpc;
#[cfg(feature = "foundation2")]
mod tokenization;
use qlm_api::{budgets, locator, Result, Runner};
use serde_json::json;
use std::{
    collections::BTreeMap,
    env,
    fs::File,
    io::{Read, Write},
};
const HELP: &str = r#"qlm — Foundation local runtime
qlm --version
qlm catalogue
qlm fit PATH --input FILE
qlm append PATH@PIN --input FILE
qlm authority PATH@PIN --enabled true|false
qlm info PATH[@PIN]
qlm run|generate PATH[@PIN] --prompt TEXT --steps N [--seed N] [--offset N] [--limit N]
qlm chat PATH[@PIN] --prompt TEXT --steps N [--seed N] [--history JSON_ARRAY_FILE]
qlm evaluate PATH[@PIN] --input FILE [--suite foundation.next.v1]
qlm evaluate PATH[@PIN] --suite EMBEDDED_ID [--case-id ID]
qlm evaluate PATH[@PIN] --suite PREFIX_ID --input PINNED_JSONL [--case-id ID]
qlm rpc PATH[@PIN]
qlm serve PATH[@PIN] --port PORT
qlm call PATH[@PIN] --method METHOD --params JSON_FILE
Required for every model command:
  --max-stories N --max-tokens N --max-steps N --max-evidence N
Use UTF-8 stories, one per line, or --format nul for multi-line stories.
For a single operation use --capture JSON [--trace NEW_FILE].
OFF, SUMMARY, PROFILE, TRACE and RESEARCH capture the same execution.
RPC and HTTP accept per-request capture. Only explicit local commands publish.
Generate continues the raw prompt. Chat saves a literal transcript turn without instruction tuning.
A seed requests sampling. Omit it for greedy generation. Use steps 0 to predict."#;
fn file(path: String) -> Result<String> {
    let mut text = String::new();
    File::open(path)
        .map_err(|e| e.to_string())?
        .take(32 * 1024 * 1024 + 1)
        .read_to_string(&mut text)
        .map_err(|e| e.to_string())?;
    if text.len() > 32 * 1024 * 1024 {
        return Err("file exceeds 32 MiB".into());
    }
    Ok(text)
}
fn parse<T: std::str::FromStr>(s: String) -> Result<T> {
    s.parse().map_err(|_| "invalid argument".to_string())
}
fn need(o: &mut BTreeMap<String, String>, k: &str) -> Result<String> {
    o.remove(k).ok_or_else(|| format!("missing {k}"))
}
fn run() -> Result<()> {
    let mut args = env::args().skip(1);
    let cmd = args.next().unwrap_or_default();
    if cmd == "--version" && args.len() == 0 {
        println!("qlm {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if cmd.is_empty() || cmd == "--help" || cmd == "help" {
        println!("{HELP}");
        #[cfg(feature = "foundation2")]
        println!("\n{}", tokenization::HELP);
        return Ok(());
    }
    #[cfg(feature = "foundation2")]
    if cmd == "tokenization" {
        interrupt::watch();
        return tokenization::run(args);
    }
    if cmd == "catalogue" && args.len() == 0 {
        println!("{}", qlm_api::catalogue()?);
        return Ok(());
    }
    let source = args.next().ok_or("missing model path")?;
    let mut opts = BTreeMap::new();
    while let Some(k) = args.next() {
        if opts
            .insert(k, args.next().ok_or("missing value")?)
            .is_some()
        {
            return Err("duplicate flag".into());
        }
    }
    let mut l = json!({});
    for key in ["max-tokens", "max-stories", "max-steps", "max-evidence"] {
        l[key.replace('-', "_")] = json!(parse::<usize>(need(&mut opts, &format!("--{key}"))?)?);
    }
    let limits = budgets(l)?;
    let mut method = format!("model.{cmd}");
    let mut params = json!({});
    let mut port = None;
    match cmd.as_str() {
        "evaluate"
            if !opts.contains_key("--input")
                || opts.get("--suite").is_some_and(|s| s != qlm_api::SUITE) =>
        {
            if let Some(path) = opts.remove("--input") {
                params["fixture"] = json!(file(path)?);
            }
            params["suite"] = json!(need(&mut opts, "--suite")?);
            if let Some(id) = opts.remove("--case-id") {
                params["case_id"] = json!(id);
            }
        }
        "fit" | "append" | "evaluate" => {
            let data = file(need(&mut opts, "--input")?)?;
            let docs: Vec<_> = match opts.remove("--format").as_deref() {
                Some("nul") => data.split('\0').collect(),
                None | Some("lines") => data.lines().collect(),
                _ => return Err("expected lines or nul".into()),
            };
            params["stories"] = json!(docs);
            if cmd == "evaluate" {
                if let Some(s) = opts.remove("--suite") {
                    params["suite"] = json!(s)
                }
            }
        }
        "authority" => params["enabled"] = json!(parse::<bool>(need(&mut opts, "--enabled")?)?),
        "run" | "generate" => {
            method = "model.run".into();
            let prompt = need(&mut opts, "--prompt")?;
            let steps: usize = parse(need(&mut opts, "--steps")?)?;
            let seed = opts.remove("--seed").map(parse::<u64>).transpose()?;
            let offset = opts
                .remove("--offset")
                .map(parse::<usize>)
                .transpose()?
                .unwrap_or(0);
            let limit = opts
                .remove("--limit")
                .map(parse::<usize>)
                .transpose()?
                .unwrap_or(limits.max_evidence);
            params = json!({"prompt":prompt,"steps":steps,"seed":seed,"evidence_offset":offset,"evidence_limit":limit});
        }
        "chat" => {
            method = "experiment.turn".into();
            let history: serde_json::Value = opts
                .remove("--history")
                .map(file)
                .transpose()?
                .map(parse)
                .transpose()?
                .unwrap_or_else(|| json!([]));
            let prompt = need(&mut opts, "--prompt")?;
            let steps: usize = parse(need(&mut opts, "--steps")?)?;
            let seed = opts.remove("--seed").map(parse::<u64>).transpose()?;
            params = json!({"prompt":prompt,"history":history,"max_tokens":steps,"seed":seed,"limit":limits.max_evidence});
        }
        "info" | "rpc" => {}
        "serve" => port = Some(parse::<u16>(need(&mut opts, "--port")?)?),
        "call" => {
            method = need(&mut opts, "--method")?;
            params = parse(file(need(&mut opts, "--params")?)?)?;
            if !params.is_object() {
                return Err("params must be an object".into());
            }
        }
        _ => return Err("unsupported command, see qlm --help".into()),
    }
    let mut trace = None;
    if cmd != "rpc" && cmd != "serve" {
        if let Some(c) = opts.remove("--capture") {
            params["capture"] = parse(c)?
        }
        if let Some(path) = opts.remove("--trace") {
            if params.get("capture").is_none() || params["capture"]["level"] == "OFF" {
                return Err("--trace needs enabled capture".into());
            }
            if cmd == "fit" && path == source {
                return Err("separate trace file required".into());
            }
            trace = Some(path);
        }
    }
    if !opts.is_empty() {
        return Err(format!("unsupported flags {:?}", opts.keys()));
    }
    if port.is_none() {
        interrupt::watch();
    }
    let stop = interrupt::requested;
    let reply = if cmd == "fit" {
        let (path, pin) = locator(&source)?;
        if pin.is_some() {
            return Err("new model requires plain path".into());
        }
        Runner::train(path, limits, params, &stop)?.1
    } else {
        let mut r = Runner::open(&source, limits)?;
        if let Some(port) = port {
            return qlm_server::serve(r, port);
        }
        if cmd == "rpc" {
            return rpc::serve(r);
        }
        if cmd == "append" || cmd == "authority" {
            r.publish(&method, params, &stop)?
        } else {
            r.execute(&method, params, &stop)?
        }
    };
    if let Some(path) = trace {
        let write = || -> std::io::Result<()> {
            let mut options = File::options();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            let mut out = options.open(path)?;
            writeln!(out, "{}", reply["telemetry"])?;
            out.sync_all()
        };
        if let Err(e) = write() {
            eprintln!("capture write failed after command completed: {e}");
            println!("{reply}");
            return Err("result retained on stdout, do not repeat publication".into());
        }
    }
    println!("{reply}");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(2)
    }
}
