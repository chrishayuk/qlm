//! Same-handle paired costs. Alternate order, compare every public result.
use qlm_api::{Limits, Result, Runner};
use serde_json::json;
use std::time::Instant;
fn main() -> Result<()> {
    let path = std::env::args().nth(1).ok_or("expected model path")?;
    let mut runner = Runner::open(
        &path,
        Limits {
            max_stories: 10000,
            max_tokens: 3000000,
            max_steps: 32,
            max_evidence: 32,
        },
    )?;
    let mut ratios = [(); 5].map(|_| Vec::new());
    let levels = ["OFF", "SUMMARY", "PROFILE", "TRACE", "RESEARCH"];
    for i in 0..260 {
        let prompt = [
            "Once upon a time there was a little",
            "When she was finished, she felt proud",
            "a little girl a little",
            "She had",
        ][i % 4];
        let run = |r: &mut Runner, cap: bool, level: &str| -> Result<_> {
            let mut p =
                json!({"prompt":prompt,"steps":0,"seed":7,"evidence_offset":0,"evidence_limit":32});
            if cap {
                p["capture"] = json!({"level":level,"experiment":"cost","request":i.to_string(),"max_events":128,"max_bytes":1048576,"every":1})
            }
            let start = Instant::now();
            let v = r.execute("model.run", p, &|| false)?;
            Ok((start.elapsed().as_nanos() as f64, v))
        };
        for j in 0..5 {
            let k = (i + j) % 5;
            let enabled = (i / 4 + j) % 2 == 0;
            let (x, a) = run(&mut runner, enabled, levels[k])?;
            let (y, b) = run(&mut runner, !enabled, levels[k])?;
            if a["result"] != b["result"] {
                return Err("instrumentation changed result".into());
            }
            if i >= 4 {
                ratios[k].push(if enabled { x / y } else { y / x })
            }
        }
    }
    for (level, r) in levels.iter().zip(&mut ratios) {
        r.sort_by(f64::total_cmp);
        println!(
            "{}",
            json!({"level":level,"pin":runner.pin(),"pairs":r.len(),"p25":r[63],"median":(r[127]+r[128])*0.5,"p75":r[191]})
        )
    }
    Ok(())
}
