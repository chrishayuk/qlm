//! `qlm-synth REQUEST.json`: acquires a program from the examples in a request (see
//! `qlm_synth::json`) and prints the result as JSON on stdout. `-` reads the request from stdin.
//! `qlm-synth merge FILE...`: merges libraries of acquired programs (`qlm_synth::json::merge`).

use qlm_synth::enumerate;
use qlm_synth::json::{parse_request, report_json, result_json, term_result_json};
use qlm_synth::refine::acquire;
use qlm_synth::space::Space;
use qlm_synth::stages;
use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(("merge", files)) = args.split_first().map(|(a, b)| (a.as_str(), b)) {
        return merge_files(files);
    }
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: qlm-synth REQUEST.json   (or - for stdin)");
        std::process::exit(2)
    });
    let mut text = String::new();
    let read = if path == "-" {
        std::io::stdin().read_to_string(&mut text).map(|_| ())
    } else {
        std::fs::read_to_string(&path).map(|t| text = t)
    };
    let fail = |msg: String| -> ! {
        eprintln!("qlm-synth: {msg}");
        std::process::exit(1)
    };
    read.unwrap_or_else(|e| fail(e.to_string()));
    let value = serde_json::from_str(&text).unwrap_or_else(|e| fail(e.to_string()));
    let req = parse_request(&value).unwrap_or_else(|e| fail(e));
    if let Some((plan, mut meter)) = req.stages {
        let cancel = timer(req.time_limit);
        let start = Instant::now();
        let r = stages::acquire(
            &req.task,
            &req.operations,
            &req.initial,
            &req.pool,
            plan,
            &mut meter,
            Some(&cancel),
        )
        .unwrap_or_else(|e| fail(format!("{e:?}")));
        let result = report_json(&r, &meter, start.elapsed().as_secs_f64());
        println!("{}", result.unwrap_or_else(|e| fail(e)));
        return;
    }
    if let Some((plan, mut meter)) = req.terms {
        let cancel = timer(req.time_limit);
        let start = Instant::now();
        let a = enumerate::acquire(
            &req.task,
            &req.operations,
            &req.initial,
            &req.pool,
            plan,
            &mut meter,
            Some(&cancel),
        )
        .unwrap_or_else(|e| fail(format!("{e:?}")));
        let result = term_result_json(&a, &meter, start.elapsed().as_secs_f64());
        println!("{}", result.unwrap_or_else(|e| fail(e)));
        return;
    }
    let (library, operations) = (&req.library, &req.operations);
    let space = Space::build_within(&req.task, library, operations, req.offer, &req.windows)
        .unwrap_or_else(|e| fail(format!("{e:?}")));
    let cancel = timer(req.time_limit);
    let start = Instant::now();
    let a = acquire(
        &req.task,
        &space,
        &req.initial,
        &req.pool,
        req.plan,
        Some(&cancel),
    )
    .unwrap_or_else(|e| fail(format!("{e:?}")));
    let result = result_json(&req.task, &space, &a, start.elapsed().as_secs_f64());
    println!("{}", result.unwrap_or_else(|e| fail(e)));
}

/// A flag set after `limit` (never, if there is none).
fn timer(limit: Option<Duration>) -> Arc<AtomicBool> {
    let cancel = Arc::new(AtomicBool::new(false));
    if let Some(limit) = limit {
        let flag = Arc::clone(&cancel);
        std::thread::spawn(move || {
            std::thread::sleep(limit);
            flag.store(true, Ordering::Relaxed);
        });
    }
    cancel
}

fn merge_files(files: &[String]) {
    let result = files
        .iter()
        .map(|f| {
            let text = std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?;
            serde_json::from_str(&text).map_err(|e| format!("{f}: {e}"))
        })
        .collect::<Result<Vec<_>, String>>()
        .and_then(|d| qlm_synth::json::merge(&d));
    match result {
        Ok(v) => println!("{v}"),
        Err(e) => {
            eprintln!("qlm-synth: {e}");
            std::process::exit(1)
        }
    }
}
