//! Exchange a default Foundation repository with a real intervention history.
//! No arguments beyond DB writes a new fixture. DB and four pins only replay.
use qlm_api::{sha256, Limits, Request, Runner};
use serde_json::json;
use std::{
    path::Path,
    time::{Duration, Instant},
};

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let db = args.next().ok_or("missing DB")?;
    let mut pins: Vec<_> = args.collect();
    let limits = Limits {
        max_stories: 120,
        max_tokens: 10000,
        max_steps: 8,
        max_evidence: 32,
    };
    let start = Instant::now();
    let stop = || start.elapsed() > Duration::from_secs(60);
    if pins.is_empty() {
        let stories: Vec<_> = include_str!("../../../examples/data/lesson.txt")
            .lines()
            .collect();
        let (mut runner, _) = Runner::train(
            Path::new(&db),
            limits.clone(),
            json!({"stories":stories}),
            &stop,
        )?;
        pins.push(runner.pin());
        for enabled in [false, true] {
            runner.publish("model.authority", json!({"enabled":enabled}), &stop)?;
            pins.push(runner.pin());
        }
        let extra: Vec<_> = include_str!("../../../examples/data/append.txt")
            .lines()
            .collect();
        runner.publish("model.append", json!({"stories":extra}), &stop)?;
        pins.push(runner.pin());
    }
    if pins.len() != 4
        || pins.iter().enumerate().any(|(i, p)| pins[..i].contains(p))
        || Runner::open(&db, limits.clone())?.pin() != pins[3]
    {
        return Err("expected distinct fit, withdrawal, restoration and append pins".into());
    }
    let mut digests = vec![];
    let mut probabilities = vec![];
    for (i, pin) in pins.iter().enumerate() {
        let mut runner = Runner::open(&format!("{db}@{pin}"), limits.clone())?;
        if runner.pin() != *pin || runner.info()["enabled"] != (i != 1) {
            return Err("wrong revision or authority".into());
        }
        let mut results = vec![];
        let mut rows = vec![];
        for prompt in [
            "Jo has a",
            "Ada has",
            "The kite is",
            "Ben likes the",
            "Eve has a green",
        ] {
            for seed in [None, Some(7)] {
                let mut r = runner.predict(
                    &Request {
                        prompt: prompt.into(),
                        steps: 6,
                        seed,
                        evidence_offset: 0,
                        evidence_limit: 32,
                    },
                    &stop,
                )?;
                if r.pin != *pin {
                    return Err("wrong prediction revision".into());
                }
                r.pin.clear();
                for mass in &r.mass {
                    rows.extend(mass.to_le_bytes());
                }
                results.push(r);
            }
        }
        probabilities.push(sha256(&rows));
        digests.push(sha256(
            &serde_json::to_vec(&results).map_err(|e| e.to_string())?,
        ));
    }
    if probabilities[0] == probabilities[1] || digests[0] != digests[2] {
        return Err("expected a predictive intervention and exact restoration".into());
    }
    println!("{}", pins.join(" "));
    println!("{}", digests.join(" "));
    Ok(())
}
