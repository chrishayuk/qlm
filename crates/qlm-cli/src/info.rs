//! `qlm info CKPT [--json]`: what a checkpoint stores and which part of the engine reads each array
//! (INTROSPECT-001, the checkpoint source). The checkpoint is opened and verified, then loaded as a composed
//! session loads it, and each loader records the arrays it reads; an array no part reads is listed as unread.
//! `--json` prints the whole report (schema `qlm.introspect/1`); without it, a summary.

use crate::fail;
use qlm_format::Checkpoint;

fn mb(b: &serde_json::Value) -> String {
    format!("{:.1} MB", b.as_f64().unwrap_or(0.0) / 1e6)
}

pub fn main(args: &[String]) {
    let json = args.iter().any(|a| a == "--json");
    let files: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let [path] = files[..] else {
        fail("qlm info CKPT [--json]")
    };
    let ck = Checkpoint::open(path).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    let r = qlm_block::introspect::checkpoint_report(&ck)
        .unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    if json {
        println!("{r}");
        return;
    }
    println!("checkpoint {}  label {}", r["checkpoint_id"], r["label"]);
    println!(
        "stored     {} in {} arrays ({} numbers)",
        mb(&r["bytes"]),
        r["arrays"],
        r["numbers"]
    );
    for (d, v) in r["by_dtype"].as_object().into_iter().flatten() {
        println!("  {d:<6} {:>10} in {} arrays", mb(&v["bytes"]), v["arrays"]);
    }
    println!("read by (each array counted under the first part that reads it)");
    for c in r["components"].as_array().into_iter().flatten() {
        let shared = c["shared_from_others"].as_u64().unwrap_or(0);
        let also = if shared > 0 {
            format!("  (+{shared} shared)")
        } else {
            String::new()
        };
        println!(
            "  {:<24} {:>10} in {} arrays{also}",
            c["name"].as_str().unwrap_or(""),
            mb(&c["bytes"]),
            c["arrays"]
        );
    }
    let n = &r["loaded_not_used"];
    println!(
        "used       {} by inference; loaded and not used {} in {} arrays",
        mb(&r["used_bytes"]),
        mb(&n["bytes"]),
        n["arrays"]
    );
    for a in n["list"].as_array().into_iter().flatten() {
        println!(
            "  {:<24} {:>10} replaced by {}",
            a["name"].as_str().unwrap_or(""),
            mb(&a["bytes"]),
            a["replaced_by"].as_str().unwrap_or("-")
        );
    }
    let u = &r["unread"];
    println!("unread     {} in {} arrays", mb(&u["bytes"]), u["arrays"]);
    for a in u["list"].as_array().into_iter().flatten() {
        println!(
            "  {:<24} {:>10} {}",
            a["name"].as_str().unwrap_or(""),
            mb(&a["bytes"]),
            a["shape"]
        );
    }
}
