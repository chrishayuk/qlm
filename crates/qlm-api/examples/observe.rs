//! Bounded benchmark against user-supplied UTF-8, NUL-separated training stories.
use qlm_api::*;
use serde_json::{json, Value};
use std::{fs, io::Write, path::Path, time::Instant};
fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().collect();
    let l = Limits {
        max_tokens: 3000000,
        max_stories: 10000,
        max_steps: 32,
        max_evidence: 32,
    };
    let stop = || false;
    if a.len() != 5 {
        return Err(
            "usage: observe train CORPUS DB STORIES or observe LEVEL DB OUTPUT ITERATIONS".into(),
        );
    }
    let n: usize = a[4].parse().map_err(|_| "invalid count")?;
    if a[1] == "train" {
        let data = fs::read_to_string(&a[2]).map_err(|e| e.to_string())?;
        let docs: Vec<_> = data.split('\0').take(n).collect();
        if docs.len() != n {
            return Err("short input".into());
        }
        let (_, v) = Runner::train(Path::new(&a[3]), l, json!({"stories":docs}), &stop)?;
        println!("{}", v["result"]["pin"]);
        return Ok(());
    }
    if !(1..=4096).contains(&n) {
        return Err("benchmark iterations outside 1..4096".into());
    }
    let open = Instant::now();
    let mut runner = Runner::open(&a[2], l)?;
    let open_ns = open.elapsed().as_nanos();
    let mut log = fs::File::create_new(&a[3]).map_err(|e| e.to_string())?;
    let mut timings = Vec::new();
    let mut bytes = 0;
    let mut events = 0;
    let mut persist = 0;
    let mut outcomes = Vec::new();
    let mut first = 0;
    for i in 0..n + 8 {
        let mut params = json!({"prompt":(["Once upon a time there was a little","When she was finished, she felt proud","a little girl a little","She had"][i%4]),"steps":0,"seed":7,"evidence_offset":0,"evidence_limit":32});
        if a[1] != "NONE" {
            params["capture"] = json!({"level":a[1],"experiment":"prepared","request":i.to_string(),"max_events":128,"max_bytes":1048576,"every":1});
        }
        let start = Instant::now();
        let mut response = runner.execute("model.run", params, &stop)?;
        let elapsed = start.elapsed().as_nanos();
        if i == 0 {
            first = elapsed
        }
        if i < 8 {
            continue;
        }
        timings.push(elapsed);
        outcomes.push(sha256(response["result"].to_string().as_bytes()));
        if let Some(t) = response.get_mut("telemetry") {
            if t["truncated"] != false {
                return Err("unexpected truncation".into());
            }
            events += t["events"].as_array().map(Vec::len).unwrap_or(0);
            let t0 = Instant::now();
            let line = t.to_string();
            bytes += line.len() + 1;
            writeln!(log, "{line}").map_err(|e| e.to_string())?;
            persist += t0.elapsed().as_nanos();
        }
    }
    if bytes > 0 {
        let t0 = Instant::now();
        log.sync_all().map_err(|e| e.to_string())?;
        persist += t0.elapsed().as_nanos()
    }
    timings.sort();
    let pct = |x: usize| timings[(n * x).div_ceil(100) - 1];
    let report: Value = json!({"pin":runner.pin(),"level":a[1],"n":n,"open_ns":open_ns,"cold_ns":first,"warm_ns":timings.iter().sum::<u128>(),"p50_ns":pct(50),"p95_ns":pct(95),"p99_ns":pct(99),"events":events,"bytes":bytes,"write_ns":persist,"result_digest":sha256(outcomes.join("").as_bytes())});
    println!("{report}");
    Ok(())
}
