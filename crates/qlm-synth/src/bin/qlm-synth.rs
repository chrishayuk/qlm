//! `qlm-synth REQUEST.json`: acquires a program from the examples in a request (see
//! `qlm_synth::json`) and prints the result as JSON on stdout. `-` reads the request from stdin.

use qlm_synth::json::{parse_request, result_json};
use qlm_synth::refine::acquire;
use qlm_synth::space::Space;
use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn main() {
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
    let space = Space::with_operations(&req.task, &req.operations)
        .map(|mut s| {
            s.blocks = qlm_synth::library::blocks(&req.library, &req.task.frame);
            s
        })
        .unwrap_or_else(|e| fail(format!("{e:?}")));
    let cancel = Arc::new(AtomicBool::new(false));
    if let Some(secs) = req.time_limit_secs {
        let flag = Arc::clone(&cancel);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs_f64(secs));
            flag.store(true, Ordering::Relaxed);
        });
    }
    let start = Instant::now();
    let a = acquire(
        &req.task,
        &space,
        &req.initial,
        &req.pool,
        req.plan,
        Some(&cancel),
    );
    println!(
        "{}",
        result_json(&req.task, &a, start.elapsed().as_secs_f64())
    );
}
