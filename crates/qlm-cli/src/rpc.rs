//! Single executor and bounded input. The reader stays live while Foundation works.
use qlm_api::{Result, Runner};
use serde_json::{json, Value};
use std::{
    io::{self, BufRead, Read},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Mutex,
    },
};
fn error(id: &Value, code: i32, message: &str) {
    println!(
        "{}",
        json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}})
    )
}
pub fn serve(mut r: Runner) -> Result<()> {
    let (tx, rx) = mpsc::sync_channel::<Value>(1);
    let active = Arc::new(Mutex::new(None::<Value>));
    let cancelled = Arc::new(AtomicBool::new(false));
    let id = active.clone();
    let flag = cancelled.clone();
    let worker = std::thread::spawn(move || {
        for v in rx {
            let key = &v["id"];
            let stop = || flag.load(Ordering::Acquire) || super::interrupt::requested();
            let method = v["method"].as_str().unwrap_or("");
            let reply = r.execute(
                method,
                v.get("params").cloned().unwrap_or_else(|| json!({})),
                &stop,
            );
            let mut guard = id.lock().unwrap();
            if stop() {
                error(key, -32800, "cancelled")
            } else {
                match reply {
                    Ok(res) => println!("{}", json!({"jsonrpc":"2.0","id":key,"result":res})),
                    Err(e) => error(
                        key,
                        if e == "unknown method" {
                            -32601
                        } else {
                            -32602
                        },
                        &e,
                    ),
                }
            }
            *guard = None;
        }
    });
    let mut input = io::stdin().lock();
    loop {
        let mut line = Vec::new();
        let len = input
            .by_ref()
            .take(16777217)
            .read_until(b'\n', &mut line)
            .map_err(|e| e.to_string())?;
        if len == 0 {
            break;
        }
        if len > 16777216 {
            error(&Value::Null, -32600, "frame too large");
            break;
        }
        let Ok(req) = serde_json::from_slice::<Value>(&line) else {
            error(&Value::Null, -32700, "invalid JSON");
            continue;
        };
        let mut state = active.lock().unwrap();
        if req["jsonrpc"] == "2.0" && req["method"] == "$/cancelRequest" {
            if state.as_ref() == Some(&req["params"]["id"]) {
                cancelled.store(true, Ordering::Release)
            }
            continue;
        }
        let id = &req["id"];
        if req["jsonrpc"] != "2.0"
            || !req["method"].is_string()
            || !(id.is_i64() || id.as_str().is_some_and(|s| s.len() <= 128))
        {
            error(&Value::Null, -32600, "invalid request");
            continue;
        }
        if state.is_some() {
            error(id, -32001, "one outstanding request per connection");
            continue;
        }
        cancelled.store(false, Ordering::Release);
        *state = Some(id.clone());
        tx.send(req).map_err(|_| "executor closed")?;
    }
    drop(tx);
    worker.join().map_err(|_| "executor failed".to_owned())
}
